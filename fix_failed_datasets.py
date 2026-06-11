"""
Fix downloads for rvl_cdip, docvqa, textvqa that failed due to stale dataset IDs.
Run on login node (internet required).
"""
import os
from datasets import load_dataset

DATA_DIR = os.path.join(os.path.dirname(__file__), "datasets", "data")

FIXES = [
    {
        "name": "rvl_cdip",
        "candidates": ["aharley/rvl_cdip"],
        "kwargs": {},
    },
    {
        "name": "docvqa",
        "candidates": [
            "HuggingFace/docvqa",
            "lmms-lab/DocVQA",
            "Graphcore/docvqa-vlm-benchmarks",
        ],
        "kwargs": {},
    },
    {
        "name": "textvqa",
        "candidates": [
            "lmms-lab/textvqa",
            "facebook/textvqa",
        ],
        "kwargs": {},
    },
]


def try_download(name, candidates, kwargs):
    save_path = os.path.join(DATA_DIR, name)
    if os.path.exists(save_path):
        print(f"  [SKIP] {name} already exists")
        return True

    for hf_id in candidates:
        print(f"  Trying {hf_id} ...")
        try:
            ds = load_dataset(hf_id, **kwargs)
            ds.save_to_disk(save_path)
            print(f"  ✅ {name} saved (from {hf_id})")
            return True
        except Exception as e:
            print(f"  ✗ {hf_id} failed: {e}")

    print(f"  ❌ All candidates failed for {name}")
    return False


for fix in FIXES:
    print(f"\n→ [{fix['name'].upper()}]")
    try_download(fix["name"], fix["candidates"], fix["kwargs"])

print("\nDone. Check above for remaining failures.")
