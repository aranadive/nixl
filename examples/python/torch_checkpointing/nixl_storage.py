# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""torch_checkpointing (DCP v2) ``Storage`` whose data path is NIXL.

Bytes move between registered host memory and NIXL FILE or OBJ segments.
Namespace operations (``mkdir``, ``rename``, ``ls``, ...) are delegated to a
conventional ``Storage``: the local filesystem for file plugins, an
``FsspecStorage`` for object stores. See README.md for the design.
"""

from __future__ import annotations

import bisect
import io
import itertools
import logging
import mmap
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch_checkpointing.storage.base_storage import ReadArgs, Storage, StorageConfig
from torch_checkpointing.storage.filesystem import LocalFileSystemStorageConfig
from typing_extensions import Buffer, override

logger = logging.getLogger(__name__)

# Which plugins address storage as files (ranged reads and writes at any
# offset) and which as objects (whole-object writes, ranged reads).
FILE_PLUGINS = frozenset({"POSIX", "GDS", "GDS_MT", "HF3FS"})
OBJECT_PLUGINS = frozenset({"OBJ", "AZURE_BLOB"})


@dataclass
class NixlStorageConfig(StorageConfig):
    """Configuration for :class:`NixlStorage`.

    Args:
        backend: NIXL plugin name, one of ``FILE_PLUGINS`` or ``OBJECT_PLUGINS``.
        backend_params: init parameters for ``create_backend`` (for example
            ``{"bucket": ..., "endpoint_override": ...}`` for ``OBJ``).
        namespace: the ``Storage`` that handles directories, listing and the
            commit rename. Defaults to the local filesystem for file plugins;
            object plugins must be given one (typically ``FsspecStorageConfig``).
        staging_bytes: size of the registered buffer that collects writes
            which cannot go directly from tensor memory.
        direct_min_bytes: writes and reads at least this large go straight
            between the caller's memory and storage; smaller ones are staged.
        max_inflight: outstanding direct writes per stream before the oldest
            is waited for.
    """

    backend: str = "POSIX"
    backend_params: dict[str, str] = field(default_factory=dict)
    namespace: StorageConfig | None = None
    staging_bytes: int = 64 << 20
    direct_min_bytes: int = 1 << 20
    max_inflight: int = 8

    def create_storage(self) -> "NixlStorage":
        return NixlStorage(self)


# --------------------------------------------------------------------------
# NIXL transport: one agent per (process, backend), shared by all streams.
# --------------------------------------------------------------------------


def _addr(buf: Buffer) -> int:
    """Address of a buffer-protocol object's bytes, read-only views included."""
    return np.frombuffer(buf, dtype=np.uint8).ctypes.data


class _Transport:
    """Thin blocking wrapper over a ``nixl_agent`` restricted to one backend."""

    _agents: dict[tuple[int, str], Any] = {}
    _lock = threading.Lock()

    def __init__(self, backend: str, params: dict[str, str]):
        from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t

        self.backend = backend
        params = dict(params)
        if backend == "POSIX" and not any(k.startswith("use_") for k in params):
            # Linux AIO (the plugin default) runs buffered-file I/O
            # synchronously in io_submit, serializing concurrent streams.
            params["use_posix_aio"] = "true"
        key = (os.getpid(), backend)
        with _Transport._lock:
            # The first config to create a backend in this process wins.
            agent = _Transport._agents.get(key)
            if agent is None:
                # Streams run from the writer's and loader's thread pools.
                agent = nixl_agent(
                    f"torch-ckpt-{backend}-{os.getpid()}",
                    nixl_agent_config(
                        backends=[],
                        sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_RW,
                    ),
                )
                if backend not in agent.get_plugin_list():
                    raise RuntimeError(f"NIXL plugin {backend} is not available")
                agent.create_backend(backend, dict(params))
                _Transport._agents[key] = agent
        self._agent = agent

    def register(self, descs: list[tuple[int, int, int, str]], mem: str):
        return self._agent.register_memory(descs, mem, backends=[self.backend])

    def deregister(self, reg) -> None:
        self._agent.deregister_memory(reg, backends=[self.backend])

    def post(
        self,
        op: str,
        local: list[tuple[int, int, int]],
        remote: list[tuple[int, int, int]],
        mem: str,
    ):
        """Post ``op`` between DRAM ``local`` and ``mem`` ``remote`` descriptors."""
        agent = self._agent
        handle = agent.initialize_xfer(
            op,
            agent.get_xfer_descs(local, "DRAM"),
            agent.get_xfer_descs(remote, mem),
            agent.name,  # storage backends are loopback
            backends=[self.backend],
        )
        try:
            state = agent.transfer(handle)
        except Exception:
            handle.release()
            raise
        return handle, state

    def wait(self, posted) -> None:
        handle, state = posted
        agent = self._agent
        try:
            spins = 0
            while state == "PROC":
                state = agent.check_xfer_state(handle)
                spins += 1
                if spins > 1000:
                    time.sleep(0)
        except Exception as e:  # plugins raise rather than report ERR
            raise OSError(f"NIXL {self.backend} transfer failed: {e}") from e
        finally:
            handle.release()
        if state != "DONE":
            raise OSError(f"NIXL {self.backend} transfer ended in state {state}")

    def run(self, op, local, remote, mem) -> None:
        self.wait(self.post(op, local, remote, mem))


class _Segment:
    """A file or object registered with NIXL for the lifetime of one stream."""

    _ids = itertools.count(1)

    def __init__(self, storage: "NixlStorage", path: Path, write: bool):
        self._t = storage._transport
        self.mem = storage._mem
        self.fd: int | None = None
        if self.mem == "FILE":
            flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC if write else os.O_RDONLY
            self.fd = os.open(path, flags, 0o644)
            self.dev, meta = self.fd, ""
        else:
            # Object plugins look up the key by a per-object unique devId.
            self.dev, meta = next(_Segment._ids), storage._object_key(path)
        # Length 0 registers an unbounded range: any offset is covered.
        self._reg = self._t.register([(0, 0, self.dev, meta)], self.mem)
        if self._reg is None:
            self.close()
            raise OSError(f"NIXL could not register {path}")

    def descs(self, offset: int, length: int) -> list[tuple[int, int, int]]:
        return [(offset, length, self.dev)]

    def close(self) -> None:
        if getattr(self, "_reg", None) is not None:
            self._t.deregister(self._reg)
            self._reg = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class _Pinned:
    """A registered anonymous mapping (page aligned, which cuFile likes)."""

    def __init__(self, transport: _Transport, size: int):
        self.map = mmap.mmap(-1, size)
        self.addr = _addr(self.map)
        self.size = size
        self._t = transport
        self._reg = transport.register([(self.addr, size, 0, "")], "DRAM")

    def close(self) -> None:
        if self._reg is not None:
            self._t.deregister(self._reg)
            self._reg = None
            self.map.close()


# --------------------------------------------------------------------------
# Streams
# --------------------------------------------------------------------------


def _collect_storages(
    obj: Any, out: dict[int, torch.UntypedStorage], min_bytes: int
) -> None:
    """Distinct CPU storages at least ``min_bytes`` long reachable from ``obj``."""
    if isinstance(obj, torch.Tensor):
        try:
            if obj.device.type == "cpu" and obj.layout == torch.strided:
                st = obj.untyped_storage()
                if st.nbytes() >= min_bytes:
                    out.setdefault(st.data_ptr(), st)
        except Exception:  # tensor subclasses without a plain storage
            pass
    elif isinstance(obj, dict):
        for v in obj.values():
            _collect_storages(v, out, min_bytes)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _collect_storages(v, out, min_bytes)


class _WriteStream(io.RawIOBase):
    """Writable stream positioned at a file offset.

    Writes that fall inside a pre-registered region go straight from that
    memory to storage; everything else is staged in one registered buffer.
    Object plugins take no partial writes, so for them the whole file is
    assembled in memory and written once on ``close``.
    """

    def __init__(
        self,
        storage: "NixlStorage",
        path: Path,
        regions: list[tuple[int, int]] | None = None,
    ):
        # ``regions`` are (address, length) ranges the caller keeps alive and
        # unchanged until this stream is closed (the Storage contract).
        super().__init__()
        self._t = storage._transport
        self._cfg = storage._config
        self._seg = _Segment(storage, path, write=True)
        self._pos = 0
        self._starts: list[int] = []
        self._ends: list[int] = []
        self._region_reg = None
        self._stage: _Pinned | None = None
        self._stage_len = 0
        self._stage_off = 0
        self._inflight: list[Any] = []
        self._blob = io.BytesIO() if storage._mem == "OBJ" else None
        self.direct_bytes = 0
        self.staged_bytes = 0
        if regions and self._blob is None:
            regions = sorted(regions)
            try:
                self._region_reg = self._t.register(
                    [(a, n, 0, "") for a, n in regions], "DRAM"
                )
                self._starts = [a for a, _ in regions]
                self._ends = [a + n for a, n in regions]
            except Exception:
                logger.warning(
                    "NIXL registration of tensor memory failed; staging all writes",
                    exc_info=True,
                )

    # -- io.RawIOBase ------------------------------------------------------
    def writable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new = offset
        elif whence == io.SEEK_CUR:
            new = self._pos + offset
        else:
            raise io.UnsupportedOperation("seek from end of a write stream")
        if new < 0:
            raise ValueError("negative seek position")
        self._flush_stage()
        self._pos = new
        return new

    @override
    def write(self, b: Buffer, /) -> int:
        mv = memoryview(b)
        n = mv.nbytes
        if n == 0:
            return 0
        if self._blob is not None:
            self._blob.seek(self._pos)
            self._blob.write(mv)
        else:
            addr = _addr(mv)
            if n >= self._cfg.direct_min_bytes and self._covered(addr, n):
                self._flush_stage()
                self._post_direct(addr, n)
            else:
                self._stage_write(mv)
        self._pos += n
        return n

    def close(self) -> None:
        if self.closed:
            return
        try:
            self._flush_stage()
            while self._inflight:
                self._t.wait(self._inflight.pop(0))
            if self._blob is not None:
                self._put_blob()
        finally:
            try:
                if self._stage is not None:
                    self._stage.close()
                if self._region_reg is not None:
                    self._t.deregister(self._region_reg)
            finally:
                self._seg.close()
                super().close()

    # -- internals ---------------------------------------------------------
    def _covered(self, addr: int, n: int) -> bool:
        i = bisect.bisect_right(self._starts, addr) - 1
        return i >= 0 and addr + n <= self._ends[i]

    def _post_direct(self, addr: int, n: int) -> None:
        self._inflight.append(
            self._t.post("WRITE", [(addr, n, 0)], self._seg.descs(self._pos, n), "FILE")
        )
        self.direct_bytes += n
        if len(self._inflight) > self._cfg.max_inflight:
            self._t.wait(self._inflight.pop(0))

    def _stage_write(self, mv: memoryview) -> None:
        if self._stage is None:
            self._stage = _Pinned(self._t, self._cfg.staging_bytes)
        src = mv.cast("B") if mv.ndim != 1 or mv.format != "B" else mv
        done, n = 0, src.nbytes
        while done < n:
            if self._stage_len == 0:
                self._stage_off = self._pos + done
            room = self._stage.size - self._stage_len
            take = min(room, n - done)
            self._stage.map[self._stage_len : self._stage_len + take] = src[
                done : done + take
            ]
            self._stage_len += take
            done += take
            if self._stage_len == self._stage.size:
                self._flush_stage()
        self.staged_bytes += n

    def _flush_stage(self) -> None:
        if self._stage_len:
            assert self._stage is not None
            n, self._stage_len = self._stage_len, 0
            self._t.run(
                "WRITE",
                [(self._stage.addr, n, 0)],
                self._seg.descs(self._stage_off, n),
                "FILE",
            )

    def _put_blob(self) -> None:
        assert self._blob is not None
        buf = self._blob.getbuffer()
        n = buf.nbytes
        if n == 0:
            return
        addr = _addr(buf)
        reg = self._t.register([(addr, n, 0, "")], "DRAM")
        try:
            self._t.run("WRITE", [(addr, n, 0)], self._seg.descs(0, n), "OBJ")
        finally:
            self._t.deregister(reg)
            buf.release()
        self.staged_bytes += n


class _ReadStream(io.RawIOBase):
    """Seekable stream; ``readinto`` DMAs into the caller's buffer."""

    def __init__(self, storage: "NixlStorage", path: Path, size: int):
        super().__init__()
        self._t = storage._transport
        self._cfg = storage._config
        self._mem = storage._mem
        self._seg = _Segment(storage, path, write=False)
        self._size = size
        self._pos = 0
        self._scratch: _Pinned | None = None

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self._pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self._pos, io.SEEK_END: self._size}[whence]
        new = base + offset
        if new < 0:
            raise ValueError("negative seek position")
        self._pos = new
        return new

    @override
    def readinto(self, b: Buffer, /) -> int:
        dst = memoryview(b)
        if dst.ndim != 1 or dst.format != "B":
            dst = dst.cast("B")
        # Clamp: plugins disagree on reads past EOF (POSIX raises, GDS batch
        # reports success), so never ask for bytes that do not exist.
        n = min(dst.nbytes, self._size - self._pos)
        if n <= 0:
            return 0
        if n >= self._cfg.direct_min_bytes:
            addr = _addr(dst)
            reg = self._t.register([(addr, n, 0, "")], "DRAM")
            try:
                self._t.run(
                    "READ", [(addr, n, 0)], self._seg.descs(self._pos, n), self._mem
                )
            finally:
                self._t.deregister(reg)
        else:
            if self._scratch is None:
                self._scratch = _Pinned(self._t, self._cfg.direct_min_bytes)
            self._t.run(
                "READ",
                [(self._scratch.addr, n, 0)],
                self._seg.descs(self._pos, n),
                self._mem,
            )
            dst[:n] = self._scratch.map[:n]
        self._pos += n
        return n

    def readall(self) -> bytes:
        out = bytearray(max(0, self._size - self._pos))
        view, done = memoryview(out), 0
        while done < len(out):
            got = self.readinto(view[done:])
            if not got:
                break
            done += got
        return bytes(out[:done])

    def close(self) -> None:
        if self.closed:
            return
        try:
            if self._scratch is not None:
                self._scratch.close()
        finally:
            self._seg.close()
            super().close()


# --------------------------------------------------------------------------
# Storage
# --------------------------------------------------------------------------


class NixlStorage(Storage):
    """``Storage`` with a NIXL data path and a delegated namespace."""

    def __init__(self, config: NixlStorageConfig):
        if config.backend in FILE_PLUGINS:
            self._mem = "FILE"
        elif config.backend in OBJECT_PLUGINS:
            self._mem = "OBJ"
        else:
            raise ValueError(
                f"NIXL backend {config.backend!r} is not a supported storage plugin "
                f"(file: {sorted(FILE_PLUGINS)}, object: {sorted(OBJECT_PLUGINS)})"
            )
        if config.namespace is None:
            if self._mem == "OBJ":
                raise ValueError(
                    "object-store backends need a namespace StorageConfig "
                    "(for example FsspecStorageConfig)"
                )
            config.namespace = LocalFileSystemStorageConfig(use_direct_io=False)
        self._config = config
        self._ns = config.namespace.create_storage()
        self._transport = _Transport(config.backend, config.backend_params)
        prefix = config.backend_params.get("bucket") or config.backend_params.get(
            "container_name"
        )
        self._key_prefix = f"{prefix.strip('/')}/" if prefix else ""

    def _object_key(self, path: Path) -> str:
        key = str(path).lstrip("/")
        if self._key_prefix and key.startswith(self._key_prefix):
            key = key[len(self._key_prefix) :]
        return key

    # -- data path -----------------------------------------------------------
    @override
    def stream_read(
        self, path: Path, read_args: ReadArgs | None = None
    ) -> io.RawIOBase:
        size = (
            read_args.known_size_bytes
            if read_args and read_args.known_size_bytes is not None
            else None
        )
        if size is None:
            size = self.getsize(path)
        return _ReadStream(self, path, size)

    @override
    def stream_write(self, path: Path) -> io.IOBase:
        return _WriteStream(self, path)

    @override
    def get_write_stream(self, path: Path, data: object) -> io.IOBase:
        storages: dict[int, torch.UntypedStorage] = {}
        _collect_storages(data, storages, self._config.direct_min_bytes)
        regions = [(st.data_ptr(), st.nbytes()) for st in storages.values()]
        return _WriteStream(self, path, regions)

    @override
    def write(self, path: Path, data: Buffer) -> None:
        mv = memoryview(data)
        regions = (
            [(_addr(mv), mv.nbytes)]
            if mv.nbytes >= self._config.direct_min_bytes
            else None
        )
        with _WriteStream(self, path, regions) as f:
            f.write(mv)

    # -- namespace, delegated ---------------------------------------------------
    @override
    def delete(self, path: Path) -> None:
        self._ns.delete(path)

    @override
    def mkdir(self, path: Path, recursive: bool = True) -> None:
        self._ns.mkdir(path, recursive)

    @override
    def rmdir(self, path: Path) -> None:
        self._ns.rmdir(path)

    @override
    def rename(
        self,
        src_path: Path,
        dst_path: Path,
        is_directory: bool = False,
        background_cleanup: bool = False,
    ) -> None:
        self._ns.rename(src_path, dst_path, is_directory, background_cleanup)

    @override
    def ls(self, path: Path) -> list[str]:
        return self._ns.ls(path)

    @override
    def exists(self, path: Path) -> bool:
        return self._ns.exists(path)

    @override
    def getsize(self, path: Path) -> int:
        return self._ns.getsize(path)

    @override
    def isdir(self, path: Path) -> bool:
        return self._ns.isdir(path)

    @override
    def remap_path(self, path: Path) -> str:
        return self._ns.remap_path(path)
