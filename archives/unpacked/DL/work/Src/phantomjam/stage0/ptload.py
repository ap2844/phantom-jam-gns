"""Torch-free reader for torch zip checkpoints (.pt, serialization format >= 1.6).

A checkpoint is a zip archive holding `<root>/data.pkl` and raw storage blobs at `<root>/data/<key>`.
`data.pkl` is a pickle that references torch only through:
  torch._utils._rebuild_tensor_v2   -> rebuilt here as a numpy array (as_strided over the storage)
  torch.<Dtype>Storage              -> a dtype tag (storage bytes come from the zip via persistent_load)
  collections.OrderedDict
plus numpy objects (the checkpoint also stores numpy arrays / scalars) and `_codecs.encode`
(numpy's pickling of byte data). Anything else raises: nothing is guessed.
"""
from __future__ import annotations

import collections
import io
import pickle
import zipfile
from pathlib import Path

import numpy as np

_STORAGE_DTYPES = {
    "FloatStorage": np.dtype("<f4"), "DoubleStorage": np.dtype("<f8"), "HalfStorage": np.dtype("<f2"),
    "LongStorage": np.dtype("<i8"), "IntStorage": np.dtype("<i4"), "ShortStorage": np.dtype("<i2"),
    "CharStorage": np.dtype("<i1"), "ByteStorage": np.dtype("<u1"), "BoolStorage": np.dtype("?"),
}
_NUMPY_ROOTS = ("numpy",)


class _StorageType:
    def __init__(self, name):
        self.name = name
        self.dtype = _STORAGE_DTYPES[name]


class _Storage:
    def __init__(self, array):
        self.array = array


def _rebuild_tensor_v2(storage, storage_offset, size, stride, requires_grad, backward_hooks,
                       metadata=None):
    if not isinstance(storage, _Storage):
        raise pickle.UnpicklingError(f"unexpected storage object {type(storage)}")
    size, stride = tuple(int(s) for s in size), tuple(int(s) for s in stride)
    if len(size) == 0:
        return np.array(storage.array[int(storage_offset)])
    base = storage.array[int(storage_offset):]
    item = base.dtype.itemsize
    view = np.lib.stride_tricks.as_strided(base, shape=size,
                                           strides=tuple(s * item for s in stride))
    return np.array(view, copy=True)  # detach from the zip buffer


class _OrderedDict(collections.OrderedDict):
    """OrderedDict that may carry attributes (torch stores `_metadata` that way)."""


class _Unpickler(pickle.Unpickler):
    def __init__(self, fh, zf, root):
        super().__init__(fh)
        self._zf, self._root = zf, root
        self._cache = {}

    def find_class(self, module, name):
        if module == "torch._utils" and name == "_rebuild_tensor_v2":
            return _rebuild_tensor_v2
        if module == "torch" and name in _STORAGE_DTYPES:
            return _StorageType(name)
        if module == "collections" and name == "OrderedDict":
            return _OrderedDict
        if module == "_codecs" and name == "encode":
            import codecs
            return codecs.encode
        if module.split(".")[0] in _NUMPY_ROOTS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refusing unknown global {module}.{name}")

    def persistent_load(self, pid):
        if not (isinstance(pid, tuple) and pid and pid[0] == "storage"):
            raise pickle.UnpicklingError(f"unknown persistent id {pid!r}")
        _, stype, key, location, numel = pid
        if not isinstance(stype, _StorageType):
            raise pickle.UnpicklingError(f"unknown storage type {stype!r}")
        if key not in self._cache:
            raw = self._zf.read(f"{self._root}/data/{key}")
            arr = np.frombuffer(raw, dtype=stype.dtype)
            if arr.size != int(numel):
                raise pickle.UnpicklingError(f"storage {key}: {arr.size} elements, expected {numel}")
            self._cache[key] = _Storage(arr)
        return self._cache[key]


def load_pt(path) -> dict:
    """Load a torch zip checkpoint into plain python / numpy objects. Never imports torch."""
    path = Path(path)
    with zipfile.ZipFile(path) as zf:
        pkls = [n for n in zf.namelist() if n.endswith("/data.pkl") or n == "data.pkl"]
        if len(pkls) != 1:
            raise ValueError(f"{path}: expected exactly one data.pkl, found {pkls}")
        root = pkls[0].rsplit("/data.pkl", 1)[0] if "/" in pkls[0] else ""
        if "byteorder" in [n.rsplit("/", 1)[-1] for n in zf.namelist()]:
            bo = zf.read(f"{root}/byteorder").decode().strip()
            if bo != "little":
                raise ValueError(f"{path}: unsupported byteorder {bo}")
        up = _Unpickler(io.BytesIO(zf.read(pkls[0])), zf, root)
        return up.load()
