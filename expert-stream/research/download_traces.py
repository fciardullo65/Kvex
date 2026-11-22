# Selective download of the compact trace batch for the offline simulator.
# Only the files the cache simulator needs (routed experts + gates + request/
# session structure), not taps.npy (2.1 GB) or the labels.
# Emits research/data/traces/compact/batch-002b/*.npy
from huggingface_hub import snapshot_download

REPO = "aswinkumar99/qwen3.8-flash-next-expert-traces"
PART = "batch-002b"
FILES = [
    "experts.npy",       # int16 [n, 48, 10] routed top-10 per decode row
    "gates.npy",         # float16 [n, 48, 10] renormalized router weights
    "token_id.npy",      # int32 [n]
    "req_index.npy",     # int32 [n]
    "req_id_raw.npy",    # int32 [n]
    "req_pos.npy",       # int32 [n]
    "session_index.npy", # int32 [n]
    "sessions.json",
    "manifest.json",
    "holdout_rows.npy",
]

dst = r"D:\AI\llama.cpp\expert-stream\research\data\traces"
path = snapshot_download(
    repo_id=REPO,
    repo_type="dataset",
    allow_patterns=["compact/{}/{}".format(PART, f) for f in FILES],
    local_dir=dst,
)
print("downloaded to", path)
