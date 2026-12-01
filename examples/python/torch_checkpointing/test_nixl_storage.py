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

"""Tests for the NIXL torch_checkpointing storage backend.

File plugins run real NIXL transfers; set ``NIXL_DCP_TEST_DIR`` to put the
files on a GDS-capable filesystem (defaults to pytest's tmp_path).
"""

import ctypes
import io
import os
import time
from pathlib import Path

import nixl_storage
import pytest
import torch
from nixl_storage import NixlStorage, NixlStorageConfig
from torch_checkpointing.checkpoint_manager import CheckpointManager
from torch_checkpointing.config import AsyncCheckpointSaverConfig
from torch_checkpointing.staging import CheckpointStagerConfig
from torch_checkpointing.storage.base_storage import ReadArgs, Storage
from torch_checkpointing.storage.torch_serialization import (
    load_torch_serialized_from_storage,
)

FILE_BACKENDS = os.environ.get("NIXL_DCP_BACKENDS", "POSIX,GDS,GDS_MT").split(",")
MiB = 1 << 20


@pytest.fixture
def workdir(tmp_path: Path) -> Path:
    base = os.environ.get("NIXL_DCP_TEST_DIR")
    if not base:
        return tmp_path
    d = Path(base) / f"{os.getpid()}-{time.time_ns()}"
    d.mkdir(parents=True)
    return d


@pytest.fixture(params=FILE_BACKENDS)
def backend(request) -> str:
    try:
        nixl_storage._Transport(request.param, {})
    except Exception as e:  # plugin missing or its library cannot initialize
        pytest.skip(f"{request.param}: {e}")
    return request.param


@pytest.fixture
def storage(backend: str) -> NixlStorage:
    return NixlStorageConfig(backend=backend).create_storage()


def _rand(n: int) -> bytes:
    return torch.randint(0, 256, (n,), dtype=torch.uint8).numpy().tobytes()


# --------------------------------------------------------------------------
# Storage contract on file plugins
# --------------------------------------------------------------------------


@pytest.mark.parametrize("size", [0, 10, MiB + 13, 70 * MiB + 1])
def test_write_then_read(storage: NixlStorage, workdir: Path, size: int) -> None:
    path = workdir / "blob.bin"
    data = _rand(size)
    storage.write(path, data)
    assert storage.exists(path) and storage.getsize(path) == size
    assert storage.read(path) == data
    storage.delete(path)
    assert not storage.exists(path)


def test_stream_write_mixes_staged_and_direct(
    storage: NixlStorage, workdir: Path
) -> None:
    path = workdir / "stream.bin"
    small = [_rand(n) for n in (1, 777, 4096, 65536)]
    big = _rand(3 * MiB + 5)
    with storage.stream_write(path) as f:
        for s in small:
            f.write(s)
        f.write(big)
        for s in small:
            f.write(s)
    expected = b"".join(small) + big + b"".join(small)
    assert path.read_bytes() == expected

    with storage.stream_read(path, ReadArgs(pre_read_full_file=False)) as f:
        assert f.seekable()
        off = len(small[0]) + 5
        assert f.seek(off) == off
        buf = bytearray(100)  # scratch path
        assert f.readinto(buf) == 100 and bytes(buf) == expected[off : off + 100]
        buf = bytearray(2 * MiB)  # direct path, from an odd offset
        pos = f.tell()
        assert (
            f.readinto(buf) == len(buf) and bytes(buf) == expected[pos : pos + len(buf)]
        )
        assert f.read() == expected[pos + len(buf) :]  # readall
        assert f.readinto(bytearray(10)) == 0  # at EOF
        assert f.seek(-7, io.SEEK_END) == len(expected) - 7
        assert f.read() == expected[-7:]
        # A request running past EOF is clamped, never an error.
        assert f.seek(len(expected) - 3) == len(expected) - 3
        buf = bytearray(4096)
        assert f.readinto(buf) == 3 and bytes(buf[:3]) == expected[-3:]


def test_rename_contract_is_delegated(storage: NixlStorage, workdir: Path) -> None:
    storage.mkdir(workdir / "dir")
    storage.write(workdir / "f", b"x")
    with pytest.raises(OSError):
        storage.rename(workdir / "f", workdir / "dir")
    storage.rename(workdir / "f", workdir / "g")
    assert storage.ls(workdir) == ["dir", "g"] or sorted(storage.ls(workdir)) == [
        "dir",
        "g",
    ]


def test_missing_file_raises_file_not_found(
    storage: NixlStorage, workdir: Path
) -> None:
    with pytest.raises(FileNotFoundError):
        storage.read(workdir / "nope")
    with pytest.raises(FileNotFoundError):
        storage.write(workdir / "no-such-dir" / "f", b"x")


# --------------------------------------------------------------------------
# Zero-copy write hook and the framework's parallel read fill
# --------------------------------------------------------------------------


def test_get_write_stream_dmas_tensor_memory_directly(
    storage: NixlStorage, workdir: Path
) -> None:
    state = {
        "weight": torch.randn(4 * MiB // 4),  # 4 MiB, direct
        "bias": torch.randn(16),  # tiny, staged with the headers
        "nested": [torch.arange(2 * MiB // 8, dtype=torch.int64)],  # 2 MiB, direct
        "step": 7,
    }
    path = workdir / "state.pt"
    with storage.get_write_stream(path, state) as f:
        torch.save(state, f)
    assert f.direct_bytes == 6 * MiB
    assert 0 < f.staged_bytes < 64 * 1024

    loaded = torch.load(path, weights_only=False)
    assert torch.equal(loaded["weight"], state["weight"])
    assert torch.equal(loaded["bias"], state["bias"])
    assert torch.equal(loaded["nested"][0], state["nested"][0])
    assert loaded["step"] == 7


def test_parallel_full_file_fill(
    storage: NixlStorage, workdir: Path, monkeypatch
) -> None:
    state = {f"t{i}": torch.randn(8 * MiB // 4) for i in range(9)}  # 72 MiB
    path = workdir / "big.pt"
    with storage.get_write_stream(path, state) as f:
        torch.save(state, f)
    # 8 MiB ranges -> 9+ ranges across 8 workers, each a direct readinto.
    monkeypatch.setenv("TORCH_CKPT_PARALLEL_FILL_CHUNK_MB", "8")
    loaded = load_torch_serialized_from_storage(path, storage)
    for k, v in state.items():
        assert torch.equal(loaded[k], v)


# --------------------------------------------------------------------------
# CheckpointManager round trips
# --------------------------------------------------------------------------


def _payload() -> dict:
    p = {"model": torch.randn(3 * MiB // 4), "small": torch.arange(4), "step": 10}
    if torch.cuda.is_available():
        p["gpu"] = torch.randn(MiB // 4, device="cuda")
    return p


def _targets(p: dict) -> dict:
    return {
        k: (torch.zeros_like(v) if isinstance(v, torch.Tensor) else 0)
        for k, v in p.items()
    }


def _check(loaded: dict, p: dict) -> None:
    for k, v in p.items():
        if isinstance(v, torch.Tensor):
            assert torch.equal(loaded[k].cpu(), v.cpu()), k
        else:
            assert loaded[k] == v, k


def test_manager_sync_round_trip(backend: str, workdir: Path) -> None:
    config = CheckpointManager.Config.with_sync_save()
    config.storage_config = NixlStorageConfig(backend=backend)
    manager = config.build()
    p = _payload()
    try:
        assert manager.save(str(workdir / "sync"), p) is None
        _check(manager.load(str(workdir / "sync"), into=_targets(p)), p)
    finally:
        manager.close()


def test_manager_async_round_trip(backend: str, workdir: Path) -> None:
    # The storage config is pickled into the spawned writer subprocess, which
    # builds its own NIXL agent from it.
    config = CheckpointManager.Config(
        save=AsyncCheckpointSaverConfig(
            staging_config=CheckpointStagerConfig(
                use_pinned_memory=torch.cuda.is_available(),
                use_non_blocking_copy=torch.cuda.is_available(),
            )
        )
    )
    config.save.wait_timeout_secs = 120
    config.storage_config = NixlStorageConfig(backend=backend)
    manager = config.build()
    p = _payload()
    try:
        future = manager.save(str(workdir / "async"), p)
        assert future is not None
        future.result(timeout=120)
        _check(manager.load(str(workdir / "async"), into=_targets(p)), p)
    finally:
        manager.close()


# --------------------------------------------------------------------------
# Object plugins: whole-object PUT, ranged GET (stubbed transport)
# --------------------------------------------------------------------------


class _FakeObjectTransport:
    """Enforces the OBJ/AZURE_BLOB plugin contract on a dict of objects."""

    objects: dict[str, bytes] = {}

    def __init__(self, backend: str, params: dict[str, str]):
        self.backend = backend
        self.keys: dict[int, str] = {}
        self.puts = 0

    def register(self, descs, mem):
        if mem == "OBJ":
            for _, _, dev, key in descs:
                self.keys[dev] = key
        return ("reg", mem)

    def deregister(self, reg):
        pass

    def post(self, op, local, remote, mem):
        assert mem == "OBJ"
        (addr, n, _), (off, rn, dev) = local[0], remote[0]
        assert n == rn
        key = self.keys[dev]
        if op == "WRITE":
            assert off == 0, "object plugins reject writes at a nonzero offset"
            self.objects[key] = ctypes.string_at(addr, n)
            self.puts += 1
        else:
            data = self.objects[key][off : off + n]
            assert len(data) == n
            ctypes.memmove(addr, data, n)
        return ("h", "DONE")

    def wait(self, posted):
        pass

    def run(self, op, local, remote, mem):
        self.post(op, local, remote, mem)


class _DictNamespace(Storage):
    """Just enough namespace for the data-path test."""

    def __init__(self, objects, prefix):
        self._o, self._p = objects, prefix

    def _k(self, path):
        return str(path)[len(self._p) :]

    def exists(self, path):
        return self._k(path) in self._o

    def getsize(self, path):
        return len(self._o[self._k(path)])

    def stream_read(self, path, read_args=None):
        raise NotImplementedError

    def stream_write(self, path):
        raise NotImplementedError

    write = delete = mkdir = rmdir = rename = ls = isdir = remap_path = stream_write


class _NsConfig:
    def __init__(self, objects, prefix):
        self.objects, self.prefix = objects, prefix

    def create_storage(self):
        return _DictNamespace(self.objects, self.prefix)


def test_object_backend_whole_put_and_ranged_get(monkeypatch) -> None:
    monkeypatch.setattr(nixl_storage, "_Transport", _FakeObjectTransport)
    _FakeObjectTransport.objects = {}
    storage = NixlStorageConfig(
        backend="OBJ",
        backend_params={"bucket": "ckpts"},
        namespace=_NsConfig(_FakeObjectTransport.objects, "ckpts/"),
    ).create_storage()
    t = storage._transport

    # Keys are paths under the bucket; a serialized file is one PUT.
    state = {"w": torch.randn(2 * MiB // 4), "step": 3}
    with storage.get_write_stream(Path("ckpts/run/model.pt"), state) as f:
        torch.save(state, f)
    assert t.puts == 1 and set(_FakeObjectTransport.objects) == {"run/model.pt"}
    assert f.direct_bytes == 0  # no partial writes to objects

    loaded = torch.load(
        io.BytesIO(storage.read(Path("ckpts/run/model.pt"))), weights_only=False
    )
    assert torch.equal(loaded["w"], state["w"]) and loaded["step"] == 3

    # Ranged reads at odd offsets, both scratch and direct sizes.
    data = _rand(3 * MiB)
    storage.write(Path("ckpts/raw"), data)
    with storage.stream_read(Path("ckpts/raw")) as f:
        f.seek(12345)
        buf = bytearray(100)
        assert f.readinto(buf) == 100 and bytes(buf) == data[12345:12445]
        buf = bytearray(2 * MiB)
        assert (
            f.readinto(buf) == len(buf) and bytes(buf) == data[12445 : 12445 + 2 * MiB]
        )


def test_object_backend_requires_namespace() -> None:
    with pytest.raises(ValueError):
        NixlStorageConfig(backend="OBJ").create_storage()


def test_unknown_backend_rejected() -> None:
    with pytest.raises(ValueError):
        NixlStorageConfig(backend="INFINIA").create_storage()
