# Minimal GGUF reader: dump metadata + tensor table (name, type, dims, offset, size)
# Usage: py -3 gguf_map.py <gguf_file> [more files...]
import struct, sys, json, os

GGML_TYPE_NAMES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "IQ2_XXS", 16: "IQ2_XS", 17: "IQ3_XXS", 18: "IQ1_S",
    19: "IQ4_NL", 20: "IQ3_S", 21: "IQ2_S", 22: "IQ2_M", 23: "IQ4_XS",
    24: "IQ3_M", 25: "IQ1_M", 26: "BF16", 27: "Q4_0_SUPER",
    28: "I8", 29: "I16", 30: "I32", 31: "I64", 32: "U8", 33: "U16",
    34: "U32", 35: "U64", 36: "Q6_K",
}

def align(off, a=4):
    return (off + a - 1) & ~(a - 1)

def read_str(f):
    n = struct.unpack("<I", f.read(4))[0]
    s = f.read(n).decode("utf-8")
    f.seek(align(f.tell()) - f.tell(), 1)
    return s

def read_kv(f):
    k = read_str(f)
    vtype = struct.unpack("<I", f.read(4))[0]
    if vtype == 0:  # uint8
        v = struct.unpack("<Q", f.read(8))[0]; return k, "u64", v
    if vtype == 1:
        v = struct.unpack("<q", f.read(8))[0]; return k, "i64", v
    if vtype == 2:
        v = struct.unpack("<f", f.read(4))[0]; return k, "f32", v
    if vtype == 3:
        v = bool(struct.unpack("<I", f.read(4))[0]); return k, "bool", v
    if vtype == 4:
        v = read_str(f); return k, "str", v
    if 5 <= vtype <= 11:  # arrays
        t = {5:("<B","u8"),6:("<h","i16"),7:("<i","i32"),8:("<I","u32"),
             9:("<q","i64"),10:("<Q","u64"),11:("<f","f32")}[vtype]
        n = struct.unpack("<Q", f.read(8))[0]
        fmt, nm = t
        v = list(struct.unpack("<%d%s" % (n, fmt[0]), f.read(n*struct.calcsize(fmt))))
        if nm == "f32":
            v = [round(x, 6) for x in v]
        return k, "arr_"+nm, v
    raise ValueError("bad kv type %d for %s" % (vtype, k))

def analyze(path):
    out = {"file": path, "size_gb": round(os.path.getsize(path)/1e9, 3)}
    with open(path, "rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", path
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        out.update(version=ver, n_tensors=n_tensors, n_kv=n_kv)
        names = [read_str(f) for _ in range(n_tensors)]
        data_off = f.tell()
        kv = {}
        for _ in range(n_kv):
            k, t, v = read_kv(f)
            kv[k] = (t, v)
        meta = {}
        for k in sorted(kv):
            t, v = kv[k]
            if t in ("arr_u8", "arr_u16", "arr_u32", "arr_i16", "arr_i32", "arr_i64", "arr_u64", "arr_f32"):
                if isinstance(v, list) and len(v) > 24:
                    v = "<arr len=%d>" % len(v)
            meta[k] = v
        out["meta"] = meta
        tensors = []
        off = align(data_off, 32)
        for i, name in enumerate(names):
            dims = struct.unpack("<4Q", f.read(32))
            typ = struct.unpack("<I", f.read(4))[0]
            off = align(f.tell(), 32)
            # estimate size from dims+type for later
            tensors.append((name, dims, GGML_TYPE_NAMES.get(typ, str(typ)), off))
        # sizes: use next tensor offset; last one = file size - data region
        fsize = os.path.getsize(path)
        sizes = []
        for i in range(len(tensors)):
            if i + 1 < len(tensors):
                sizes.append(tensors[i+1][3] - tensors[i][3])
            else:
                sizes.append(fsize - tensors[i][3])
        out["tensors"] = [
            {"name": n, "dims": list(d), "type": t, "offset": o, "size": s,
             "size_mb": round(s/1e6, 2)}
            for (n, d, t, o), s in zip(tensors, sizes)
        ]
        out["total_data_mb"] = round(sum(sizes)/1e6, 1)
    return out

if __name__ == "__main__":
    for p in sys.argv[1:]:
        a = analyze(p)
        print(json.dumps(a, indent=1)[:200000])
