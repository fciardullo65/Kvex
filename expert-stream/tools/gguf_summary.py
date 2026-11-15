# Summarize GGUF shards using the repo's authoritative gguf-py reader.
# Usage: py -3 gguf_summary.py <gguf files...>
import sys, re, json
from collections import defaultdict
sys.path.insert(0, r"D:\AI\llama.cpp\gguf-py")
from gguf import GGUFReader

def main(files):
    for p in files:
        r = GGUFReader(p, 'r')
        tensors = r.tensors
        # metadata as plain dict
        meta = {}
        for k, field in r.fields.items():
            if k.startswith("GGUF."):
                continue
            try:
                meta[k] = field.contents()
            except Exception:
                meta[k] = "<err>"
        # full tensor table dump
        tlist = []
        for t in tensors:
            tlist.append({
                "name": t.name,
                "type": str(t.tensor_type),
                "dims": [int(d) for d in t.shape],
                "n_bytes": int(t.n_bytes),
                "offset": int(t.data_offset),
            })
        tlist.sort(key=lambda x: x["offset"])
        dump = p + ".json"
        with open(dump, "w") as f:
            json.dump({"file": p, "meta": meta, "tensors": tlist}, f)

        print("=" * 100)
        print(p)
        print("tensors=%d  total_data=%.2f GB" % (len(tlist), sum(t["n_bytes"] for t in tlist)/1e9))
        print("- metadata -")
        for k in sorted(meta):
            if k == "tokenizer.chat_template":
                continue
            v = meta[k]
            if isinstance(v, str) and len(v) > 120:
                v = v[:120] + "..."
            if isinstance(v, list):
                v = v if len(v) <= 12 else v[:12] + ["..."]
            print("  %-48s = %s" % (k, v))
        print("- tensor patterns (expert id collapsed to *) -")
        pat = defaultdict(lambda: [0, 0])
        for t in tlist:
            key = re.sub(r"\.\d+\.(gate|up|down|gate_up)$", ".*IDX.\\1", t["name"])
            pat[key][0] += 1
            pat[key][1] += t["n_bytes"]
        for k in sorted(pat, key=lambda x: -pat[x][1]):
            n, s = pat[k]
            print("  %-70s n=%-6d total=%9.1f MB  avg=%8.3f MB" % (k, n, s/1e6, s/1e6/n))
        print("- first 40 tensors (by offset) -")
        for t in tlist[:40]:
            print("  off=%-12d %-66s %-8s %s %.2f MB" % (t["offset"], t["name"], t["type"], t["dims"], t["n_bytes"]/1e6))
        print("  ... full dump: %s" % dump)

if __name__ == "__main__":
    main(sys.argv[1:])
