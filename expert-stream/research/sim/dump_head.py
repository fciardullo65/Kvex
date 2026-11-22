# Dump the full 184 head config and state_dict layout.
import sys
import types

import numpy
import numpy.core.multiarray

_core = types.ModuleType("numpy._core")
_core.multiarray = numpy.core.multiarray
sys.modules["numpy._core"] = _core
sys.modules["numpy._core.multiarray"] = numpy.core.multiarray

import torch  # noqa: E402

pt = (r"D:\AI\llama.cpp\expert-stream\research\data\traces"
      r"\compact\heads\184_5tap_head_2M.pt")
d = torch.load(pt, map_location="cpu")
print("cfg:", d["cfg"])
for k in ("mean", "std", "stats_mean", "stats_std"):
    v = d[k]
    print(k, v.shape, v.dtype, "first:", v.ravel()[:4])
sd = d["state_dict"]
print("state_dict keys (%d):" % len(sd))
for k, v in sd.items():
    print("  ", k, tuple(v.shape), v.dtype)
