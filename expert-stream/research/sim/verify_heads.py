# Verify the downloaded M4 measurement inputs (taps, stats, 184 head)
# and dump the head structure.
import hashlib
import json
import os

import numpy as np

base = r"D:\AI\llama.cpp\expert-stream\research\data\traces\compact"
man = json.load(open(os.path.join(base, "batch-002b", "manifest.json"),
                     "r", encoding="utf-8"))


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


for name in ("taps.npy", "stats.npy"):
    p = os.path.join(base, "batch-002b", name)
    if not os.path.exists(p):
        print(name, "MISSING")
        continue
    a = man["arrays"].get(name)
    got = sha256(p)
    exp = a["sha256"] if a else "?"
    ok = "SHA-MATCH" if got == exp else "SHA-MISMATCH exp " + exp[:16] + " got " + got[:16]
    print(name, os.path.getsize(p), "bytes", ok)
    if a:
        print("  manifest:", a["dtype"], a["shape"], a["bytes"])

pt = os.path.join(base, "heads", "184_5tap_head_2M.pt")
print("184_5tap_head_2M.pt", os.path.getsize(pt), "bytes")
print("  sha256[:16]", sha256(pt)[:16], "(README: e9475fbbc2c0b7a5)")

taps = np.load(os.path.join(base, "batch-002b", "taps.npy"), mmap_mode="r")
print("taps", taps.shape, taps.dtype)
stats = np.load(os.path.join(base, "batch-002b", "stats.npy"), mmap_mode="r")
print("stats", stats.shape, stats.dtype)

import torch

try:
    d = torch.load(pt, map_location="cpu")
    print("torch.load OK; type:", type(d))
    if isinstance(d, torch.nn.Module):
        print(d)
        for n, p_ in d.named_parameters():
            print("  param", n, tuple(p_.shape), p_.dtype)
        for n, b_ in d.named_buffers():
            print("  buffer", n, tuple(b_.shape), b_.dtype)
    elif isinstance(d, dict):
        for k in list(d.keys()):
            v = d[k]
            if torch.is_tensor(v):
                print("  tensor", k, tuple(v.shape), v.dtype)
            else:
                print("  entry", k, type(v))
    else:
        print("value:", d)
except Exception as e:
    print("torch.load FAILED:", type(e).__name__, e)
