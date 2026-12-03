"""Bounded, export-only reads of Zarr v2 and v3 source tiles.

Small Zarr v2 slice reads decode an entire source chunk. MesoSPIM's source
chunks can be hundreds of MiB. Use partial Blosc decompression for local v2
tiles and cache Z slabs inside logical chunks for Zarr-Python 3 (including shards).
Other stores and codecs continue to use the normal Zarr reader.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future
from itertools import product
import mmap
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np


class BloscSlabReader:
    def __init__(self, slab_depth: int, cache_bytes: int):
        self.slab_depth = slab_depth
        self.cache_bytes = cache_bytes
        self._lock = Lock()
        self._cache: OrderedDict[tuple, np.ndarray] = OrderedDict()
        self._pending: dict[tuple, Future] = {}
        self._size = 0
        self.hits = 0
        self.loads = 0
        try:
            from numcodecs import Blosc
            from numcodecs.blosc import cbuffer_sizes, decompress_partial
            from zarr.storage import DirectoryStore
        except ImportError:
            self._available = False
        else:
            self._available = True
            self._blosc = Blosc
            self._directory_store = DirectoryStore
            self._cbuffer_sizes = cbuffer_sizes
            self._decompress_partial = decompress_partial

    def supports(self, source: Any) -> bool:
        return (self._available and getattr(source, "ndim", 0) == 3
                and isinstance(source.store, self._directory_store)
                and source.chunk_store is source.store
                and isinstance(source.compressor, self._blosc)
                and not source.filters and source.order == "C"
                and source.fill_value == 0 and source.dtype == np.dtype("<u2")
                and source.dtype.isnative and source._dimension_separator in ("/", "."))

    @staticmethod
    def supports_chunks(source: Any) -> bool:
        """Zarr 3 can decode part of a logical chunk inside a larger shard."""
        metadata = getattr(source, "metadata", None)
        return (getattr(metadata, "zarr_format", None) in (2, 3)
                and getattr(source, "ndim", 0) == 3
                and source.dtype == np.dtype("uint16")
                and len(source.chunks) == 3)

    def _load(self, source: Any, indices: tuple[int, int, int], slab_z: int) -> np.ndarray:
        if not self.supports(source):
            # source.blocks selects a whole shard in Zarr 3. Request a Z slab
            # inside the logical chunk, not the entire (possibly huge) chunk.
            starts = tuple(i * chunk for i, chunk in zip(indices, source.chunks))
            selection = (slice(starts[0] + slab_z,
                               min(starts[0] + slab_z + self.slab_depth,
                                   starts[0] + source.chunks[0], source.shape[0])),
                         slice(starts[1], min(starts[1] + source.chunks[1], source.shape[1])),
                         slice(starts[2], min(starts[2] + source.chunks[2], source.shape[2])))
            return np.asarray(source[selection])
        chunks = source.chunks
        valid = tuple(min(chunks[d], source.shape[d] - indices[d] * chunks[d]) for d in range(3))
        path = Path(source.store.path) / source._chunk_key(indices)
        if not path.exists():
            return np.zeros((min(self.slab_depth, valid[0] - slab_z), *valid[1:]), dtype=source.dtype)
        with path.open("rb") as file:
            with mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as compressed:
                nbytes, _, _ = self._cbuffer_sizes(compressed)
                if nbytes == np.prod(chunks) * source.dtype.itemsize:
                    shape = chunks
                elif nbytes == np.prod(valid) * source.dtype.itemsize:
                    shape = valid
                else:
                    raise ValueError(f"Unexpected Blosc chunk size at {path}: {nbytes}")
                depth = min(self.slab_depth, shape[0] - slab_z)
                plane = shape[1] * shape[2]
                decoded = self._decompress_partial(compressed, slab_z * plane, depth * plane)
        return np.frombuffer(decoded, dtype=source.dtype).reshape((depth, *shape[1:]))

    def _slab(self, source: Any, indices: tuple[int, int, int], slab_z: int) -> np.ndarray:
        key = (id(source), *indices, slab_z)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                self.hits += 1
                return self._cache[key]
            future = self._pending.get(key)
            if future is None:
                future = Future()
                self._pending[key] = future
                owner = True
            else:
                self.hits += 1
                owner = False
        if not owner:
            return future.result()
        try:
            slab = self._load(source, indices, slab_z)
        except BaseException as exc:
            with self._lock:
                del self._pending[key]
                future.set_exception(exc)
            raise
        with self._lock:
            self.loads += 1
            if slab.nbytes <= self.cache_bytes:
                while self._size + slab.nbytes > self.cache_bytes:
                    _, evicted = self._cache.popitem(last=False)
                    self._size -= evicted.nbytes
                self._cache[key] = slab
                self._size += slab.nbytes
            del self._pending[key]
            future.set_result(slab)
        return slab

    def read(self, source: Any, selection: tuple[slice, ...]) -> np.ndarray:
        if not self.supports(source) and not self.supports_chunks(source):
            return np.asarray(source[selection])
        starts = tuple(s.start for s in selection)
        ends = tuple(s.stop for s in selection)
        result = np.empty(tuple(b - a for a, b in zip(starts, ends)), dtype=source.dtype)
        cz, cy, cx = source.chunks
        for iz, iy, ix in product(*(range(a // c, (b - 1) // c + 1)
                                     for a, b, c in zip(starts, ends, source.chunks))):
            z0, y0, x0 = iz * cz, iy * cy, ix * cx
            za, ya, xa = (max(starts[d], origin) for d, origin in enumerate((z0, y0, x0)))
            zb, yb, xb = (min(ends[d], origin + source.chunks[d])
                          for d, origin in enumerate((z0, y0, x0)))
            z = za
            while z < zb:
                slab_z = ((z - z0) // self.slab_depth) * self.slab_depth
                stop = min(zb, z0 + slab_z + self.slab_depth)
                slab = self._slab(source, (iz, iy, ix), slab_z)
                result[z - starts[0]:stop - starts[0], ya - starts[1]:yb - starts[1],
                       xa - starts[2]:xb - starts[2]] = slab[
                    z - z0 - slab_z:stop - z0 - slab_z, ya - y0:yb - y0, xa - x0:xb - x0]
                z = stop
        return result

    def stats(self) -> tuple[int, int, float]:
        with self._lock:
            return self.loads, self.hits, self._size / 1024**3
