# torch.load of the 184 head with a numpy 2 -> numpy 1 shim
# (the .pt was pickled under numpy 2.x which uses numpy._core).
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
print("type:", type(d))
if isinstance(d, torch.nn.Module):
    print(d)
    for n, p in d.named_parameters():
        print("  param", n, tuple(p.shape), p.dtype)
    for n, b in d.named_buffers():
        print("  buffer", n, tuple(b.shape), b.dtype)
elif isinstance(d, dict):
    for k in list(d.keys()):
        v = d[k]
        if torch.is_tensor(v):
            print("  tensor", k, tuple(v.shape), v.dtype)
        elif isinstance(v, dict):
            print("  dict", k, list(v.keys())[:24])
        else:
            print("  entry", k, type(v))
else:
    print("value:", d)
