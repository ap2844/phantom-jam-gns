"""ptload: synthetic torch-format zip archives (no torch import anywhere)."""
import collections
import io
import pickle
import sys
import types
import zipfile

import numpy as np
import pytest

from phantomjam.stage0.ptload import load_pt


class _FakeStorage:
    def __init__(self, arr):
        self.arr = arr


def _make_pt(path, obj_builder, extra_global=None):
    """Write a torch-style zip: <root>/data.pkl + <root>/data/<key>, using fake `torch` modules only while pickling."""
    saved = {k: sys.modules.get(k) for k in ("torch", "torch._utils")}
    torch_m, utils_m = types.ModuleType("torch"), types.ModuleType("torch._utils")

    class FloatStorage:  # pickled by reference as torch.FloatStorage
        pass

    FloatStorage.__module__, FloatStorage.__qualname__ = "torch", "FloatStorage"
    torch_m.FloatStorage = FloatStorage

    def _rebuild_tensor_v2(*a):  # pickled by reference as torch._utils._rebuild_tensor_v2
        raise RuntimeError

    _rebuild_tensor_v2.__module__, _rebuild_tensor_v2.__qualname__ = "torch._utils", "_rebuild_tensor_v2"
    utils_m._rebuild_tensor_v2 = _rebuild_tensor_v2
    sys.modules["torch"], sys.modules["torch._utils"] = torch_m, utils_m
    blobs = {}

    class Tensor:
        def __init__(self, storage_arr, offset, size, stride):
            self.s, self.o, self.size, self.stride = storage_arr, offset, size, stride

        def __reduce__(self):
            return (_rebuild_tensor_v2, (_FakeStorage(self.s), self.o, self.size, self.stride, False,
                                         collections.OrderedDict()))

    class P(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, _FakeStorage):
                key = str(len(blobs))
                blobs[key] = np.ascontiguousarray(obj.arr, dtype="<f4").tobytes()
                return ("storage", FloatStorage, key, "cpu", obj.arr.size)
            return None

    try:
        buf = io.BytesIO()
        P(buf, protocol=2).dump(obj_builder(Tensor, extra_global))
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("m/data.pkl", buf.getvalue())
        z.writestr("m/byteorder", "little")
        for k, b in blobs.items():
            z.writestr(f"m/data/{k}", b)


def test_roundtrip_strides_scalars_numpy(tmp_path):
    base = np.arange(12, dtype=np.float32)

    def build(Tensor, _):
        sd = collections.OrderedDict()
        sd["a"] = Tensor(base, 0, (3, 4), (4, 1))
        sd["a_t"] = Tensor(base, 0, (4, 3), (1, 4))          # transposed view of the same storage
        sd["off"] = Tensor(base, 2, (2, 2), (4, 1))           # storage offset
        sd["scalar"] = Tensor(np.array([7.5], np.float32), 0, (), ())
        return {"model_state_dict": sd, "arr": np.array([1.0, 2.0], np.float32), "seed": 3,
                "np_scalar": np.float64(0.25), "history": [{"epoch": 1, "v": 0.5}]}

    p = tmp_path / "m.pt"
    _make_pt(p, build)
    assert "torch" not in sys.modules
    d = load_pt(p)
    sd = d["model_state_dict"]
    np.testing.assert_array_equal(sd["a"], base.reshape(3, 4))
    np.testing.assert_array_equal(sd["a_t"], base.reshape(3, 4).T)
    np.testing.assert_array_equal(sd["off"], np.array([[2, 3], [6, 7]], np.float32))
    assert float(sd["scalar"]) == 7.5 and sd["scalar"].shape == ()
    assert d["seed"] == 3 and d["history"][0]["epoch"] == 1
    np.testing.assert_array_equal(d["arr"], [1.0, 2.0])
    assert float(d["np_scalar"]) == 0.25


def test_unknown_global_is_refused(tmp_path):
    class Evil:
        def __reduce__(self):
            return (eval, ("1+1",))

    p = tmp_path / "evil.pt"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("m/data.pkl", pickle.dumps({"x": Evil()}, protocol=2))
        z.writestr("m/byteorder", "little")
    with pytest.raises(pickle.UnpicklingError, match="refusing unknown global"):
        load_pt(p)


def test_storage_size_mismatch_raises(tmp_path):
    def build(Tensor, _):
        return {"w": Tensor(np.arange(4, dtype=np.float32), 0, (4,), (1,))}

    p = tmp_path / "m.pt"
    _make_pt(p, build)
    # corrupt the blob: 3 elements instead of 4
    with zipfile.ZipFile(p) as z:
        items = {n: z.read(n) for n in z.namelist()}
    items["m/data/0"] = items["m/data/0"][:12]
    with zipfile.ZipFile(p, "w") as z:
        for n, b in items.items():
            z.writestr(n, b)
    with pytest.raises(pickle.UnpicklingError, match="expected 4"):
        load_pt(p)


def test_big_endian_rejected(tmp_path):
    p = tmp_path / "be.pt"
    with zipfile.ZipFile(p, "w") as z:
        z.writestr("m/data.pkl", pickle.dumps({}, protocol=2))
        z.writestr("m/byteorder", "big")
    with pytest.raises(ValueError, match="byteorder"):
        load_pt(p)
