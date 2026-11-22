# Download the inputs for the M4 strong-predictor measurement:
# - batch-002b taps (the 184 head's input features) + per-layer router stats
# - the 184 5-tap 2.03M head (cov@10 59.2/62.9, the author's deployment row head)
# Emits research/data/traces/compact/batch-002b/{taps,stats}.npy
# and research/data/traces/compact/heads/184_5tap_head_2M.{pt,json}
from huggingface_hub import snapshot_download

REPO = "aswinkumar99/qwen3.8-flash-next-expert-traces"
FILES = [
    "compact/batch-002b/taps.npy",   # f16 [83784, 5, 2560], layers 0,12,24,36,47
    "compact/batch-002b/stats.npy",  # f16 [83784, 5, 48] router stats per layer
    "compact/heads/184_5tap_head_2M.pt",
    "compact/heads/184_5tap_head_2M.json",
]

dst = r"D:\AI\llama.cpp\expert-stream\research\data\traces"
path = snapshot_download(
    repo_id=REPO,
    repo_type="dataset",
    allow_patterns=FILES,
    local_dir=dst,
)
print("downloaded to", path)
