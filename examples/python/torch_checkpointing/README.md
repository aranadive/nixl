# NIXL storage backend for torch_checkpointing (DCP v2)

Design note and prototype for [NIX-2444](https://linear.app/nvidia/issue/NIX-2444).
`nixl_storage.py` is a `torch_checkpointing.storage.Storage` implementation whose
data path is NIXL; `test_nixl_storage.py` exercises it against the POSIX, GDS and
GDS_MT plugins and the object-store code path.

## What DCP v2 gives a storage backend

[torch_checkpointing](https://github.com/meta-pytorch/torch_checkpointing) talks
to storage through one small ABC (`storage/base_storage.py`). The calls that carry
bytes:

| Call | Who calls it | What arrives |
|---|---|---|
| `get_write_stream(path, data)` → `IOBase` | `CheckpointWriter._write_key` for `TorchSerialization` | `torch.save(data, stream)` follows. torch's zip writer calls `stream.write(memoryview)` once per tensor storage, with the view pointing **directly at the storage's memory** (no copy on torch's side), plus small writes for zip headers and the pickle. `data` is the staged state dict, so the backend may inspect it and retain buffer owners. |
| `stream_write(path)` / `write(path, bytes)` | JSON, raw, safetensors, metadata | opaque bytes |
| `stream_read(path, ReadArgs)` → `RawIOBase` | full-file loads and resharding | `seek` + `readinto(memoryview)` into caller memory. The default full-file load (`load_torch_serialized_from_storage`) allocates one anonymous mmap and fills it with **8 workers × 64 MiB ranged `readinto`s**, then hands the mmap to `torch.load`. Resharding does offset reads of individual tensor slices through a reusable chunk buffer. |
| `mkdir/rmdir/rename/ls/exists/isdir/delete/getsize/remap_path` | commit protocol | namespace operations; `rename` is the commit primitive and has an exact contract |

Two facts shape the design:

1. **The framework already presents zero-copy seams on both sides.** On write, the
   memoryview handed to `write()` *is* the tensor memory. On read, `readinto()`
   receives the final destination buffer, and the framework already parallelises
   64 MiB ranges. A backend that DMAs to/from the caller's buffer gets zero-copy
   without any new framework hook. (`Storage.mmap_fill` exists but
   `CheckpointManager` never wires it; only the lower-level `CheckpointReader`
   does. It is not needed.)
2. **Only the data path belongs to NIXL.** NIXL moves bytes between registered
   memory and FILE/OBJ segments and can `queryMem` for existence. It has no
   namespace API (`ls`, `rename`, `mkdir`). Those stay with a conventional
   namespace layer.

## Design

```
NixlStorageConfig(backend="GDS", backend_params={...}, namespace=<StorageConfig>|None)
   │ create_storage()  (runs in the async write subprocess too; config is pickled)
   ▼
NixlStorage(Storage)
   ├── data path ─────────── NIXL agent (one per process, thread-safe RW sync)
   │     stream_write / get_write_stream  → _WriteStream
   │     stream_read / read               → _ReadStream
   │     write(path, bytes)               → _WriteStream
   └── namespace ─────────── delegated Storage
         file plugins:   LocalFileSystemStorage (default)
         object plugins: FsspecStorage(protocol="s3"|"gs"|"abfs", ...) supplied by the user
```

### Segment kinds

A plugin is either a **file** plugin or an **object** plugin. That one bit decides
how a path becomes a NIXL segment and whether partial writes exist:

| | file: `POSIX`, `GDS`, `GDS_MT`, `HF3FS` | object: `OBJ` (S3, S3-CRT, S3-over-RDMA), `AZURE_BLOB` |
|---|---|---|
| segment | `os.open(path)`; register `(0, 0, fd)` once (len 0 = unbounded) | register `(0, 0, unique_id, key)`; bucket/container is a backend param |
| write | ranged `WRITE` at any offset, unaligned ok | **whole-object PUT only** (offset ≠ 0 rejected; descriptors never merge) |
| read | ranged `READ` | ranged `READ` (HTTP Range) |
| size/exists | namespace (`stat`) | namespace (NIXL `queryMem` reports existence only, no size) |

`INFINIA` and `DOCA_MEMOS` ignore offsets in both directions (whole-value KV) and
are rejected in v1; supporting them needs whole-object reads too, which is a
different read stream. GCS has no NIXL plugin; it is reachable through `OBJ`
with `endpoint_override=https://storage.googleapis.com` (S3-interoperability,
HMAC keys) with a `gs`/`s3fs` fsspec namespace. S3 over RDMA is `OBJ` with
`accelerated=true` (cuObject, CUDA ≥ 13.1); it keeps the same semantics and
additionally accepts VRAM buffers.

### Write stream

`_WriteStream` is a `RawIOBase` positioned at a file offset.

* **Direct path.** `get_write_stream(path, data)` walks `data`, collects the
  distinct CPU tensor storages, and registers them with NIXL in one call. When
  `torch.save` later calls `write(view)` with a view that lies inside a registered
  storage, the stream posts a `WRITE` from that address to the current offset
  and moves on. No copy. Up to `max_inflight` such transfers are outstanding;
  `close()` waits for all. The state dict is retained until `close()` so the
  memory outlives the transfers.
* **Staged path.** Every other write (zip headers, pickle bytes, small tensors,
  anything from a plain `stream_write`) is appended to one registered staging
  buffer (`staging_bytes`, default 64 MiB) that is flushed with a `WRITE` when
  full, before a direct write (to keep file order irrelevant), on `seek`, and on
  `close`.
* **Object plugins** cannot take partial writes, so the stream accumulates the
  whole serialized file in host memory and issues one `WRITE` at `close()`.
  Zero-copy to object stores would need NIXL to assemble one object from several
  descriptors (multipart), which no object plugin does today; the CRT and RDMA
  engines do multipart internally from one contiguous buffer. This is the one
  place where the object path costs a full extra copy, and it is inherent to the
  plugins, not the adapter.

### Read stream

`_ReadStream` clamps every request to the known size (`ReadArgs.known_size_bytes`
or a stat), because plugins disagree about short reads: POSIX and GDS_MT raise,
GDS batch mode reports `DONE`. Then:

* requests ≥ `direct_min` (1 MiB) register the caller's buffer, `READ` into it,
  and deregister — zero-copy; this is the path the parallel full-file fill and
  resharding chunk reads take;
* smaller requests (zip directory, pickle, safetensors header) go through a
  small registered scratch buffer and one `memcpy`.

`ReadArgs.direct_io` and `pre_read_full_file` are accepted and ignored; the
stream is already unbuffered and copies at most once.

### POSIX queue choice

The POSIX plugin's default queue is Linux AIO, which runs buffered-file
reads synchronously inside `io_submit`, so the loader's 8 workers serialize.
Unless `backend_params` select a queue, `NixlStorage` sets `use_posix_aio=true`
(a thread pool), which measured 1.7× faster loads and 1.5× faster saves here.
`use_uring` is faster still where the kernel allows it; this host has
`kernel.io_uring_disabled=2`, and containers usually block it too.

### Concurrency and process model

`CheckpointWriter` writes files from a thread pool and the loader fills ranges
from a thread pool, so the agent is created with `NIXL_THREAD_SYNC_RW` and shared
by all streams in the process. The async saver pickles the `StorageConfig` into a
spawned subprocess and calls `create_storage()` there, so the agent is created
lazily, per process, never pickled. GDS batch mode shares one request pool
(`batch_pool_size × batch_limit` chunks of `max_request_size`) across concurrent
transfers; the defaults cover 8 writers × 64 MiB comfortably.

## Measured

Sync save and load of a 1 GiB state dict (16 × 64 MiB tensors) through
`CheckpointManager` on this host (L40S, local ext4, warm page cache, cuFile in
compat mode — so this measures the adapter's overheads, not storage hardware):

| storage | save GiB/s | load GiB/s |
|---|---|---|
| `LocalFileSystemStorage` (buffered) | 1.92 | 5.50 |
| `LocalFileSystemStorage` (O_DIRECT) | 1.06 | 5.72 |
| NIXL `POSIX`, Linux AIO queue | 1.98 | 2.03 |
| NIXL `POSIX`, POSIX AIO queue (default here) | 2.95 | 3.37 |
| NIXL `GDS` | 2.52 | 3.24 |
| NIXL `GDS_MT` | 2.28 | 3.43 |
| NIXL `GDS`, `max_inflight=0` | 1.85 | 3.07 |

Writes are at parity or better; the direct path's outstanding transfers are
worth their few lines (last row). Loads trail the built-in backend's parallel
`read()` from page cache; on storage that is not already in memory the DMA
path is where NIXL plugins earn their keep, and that is what the follow-up
prototype (NIX-2452) should measure.

## What a tensor-level hook for GPU-direct writes would need

The stream hook cannot write GPU tensors directly: `torch.save` copies any
non-CPU storage to CPU (`storage.cpu()`) before calling `write()`. The async path
stages to pinned host memory anyway, so GPU→file only matters for the sync path
or for a stager-less design. The pieces required:

1. `torch.save` under `torch.serialization.skip_data()`: storages are not copied;
   for each record torch writes the zip local header and then calls
   `stream.seek(nbytes, SEEK_CUR)`, which tells the stream each record's
   `(offset, nbytes)`.
2. The record name (`data/<key>`) is in the local header the stream just saw;
   mapping `<key>` to a tensor needs the pickler's storage numbering, which
   `torch.save` does not expose. The clean fix is in torch_checkpointing: pass the
   `key → storage` map to `get_write_stream` (it already receives `data`).
3. With that map, the stream registers VRAM storages with GDS (or `OBJ`
   `accelerated=true`) and issues `WRITE`s to the recorded offsets.
4. True GDS (not compat mode) wants O_DIRECT files and 4 KiB-aligned offsets:
   open the file with path-mode `rw,direct,create:` and set
   `torch.utils.serialization.config.save.storage_alignment = 4096`.
5. Object stores need the whole object in one descriptor; GPU-direct there also
   needs either multipart support in NIXL or a two-pass save (size first, then
   data). Loading GPU-direct is a `LoadPlanExecutor`, not a `Storage`, concern.

## Other extension points checked for zero-copy

* **Stager.** `DefaultStager` already produces pinned, shared-memory host tensors;
  NIXL registers those as-is (verified for POSIX and GDS). A NIXL stager would
  only matter for GPU-direct, which is the hook above.
* **Serialization formats.** The writer dispatches four built-in formats; a custom
  format cannot be added today. Safetensors and raw arrive as one `bytes`
  object and go through the staged path.

## Usage

```python
from torch_checkpointing import CheckpointManager
from nixl_storage import NixlStorageConfig

# local / parallel filesystem through GDS (or "POSIX", "GDS_MT", "HF3FS")
cfg = CheckpointManager.Config.with_sync_save()
cfg.storage_config = NixlStorageConfig(backend="GDS")

# S3 (or S3 over RDMA with accelerated="true"); namespace through fsspec/s3fs
from torch_checkpointing.storage.fsspec_storage import FsspecStorageConfig
cfg.storage_config = NixlStorageConfig(
    backend="OBJ",
    backend_params={"bucket": "ckpts", "endpoint_override": "https://s3.example", "scheme": "https"},
    namespace=FsspecStorageConfig(protocol="s3", storage_options={"endpoint_url": "https://s3.example"}),
)
manager = cfg.build()
manager.save("ckpts/run-1/step-100", state)      # object keys are paths under the bucket
```

## Tests

```bash
cd examples/python/torch_checkpointing
NIXL_DCP_TEST_DIR=/tmp/nixl-dcp pytest -q test_nixl_storage.py
```

The file tests run for each of POSIX, GDS and GDS_MT that the installed NIXL
exposes (GDS runs in cuFile compat mode on hosts without GDS-capable storage).
The object-store tests use a stub transport, because they check the whole-object
write and ranged-read contract, not a bucket.
