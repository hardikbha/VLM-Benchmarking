"""
Fix RVL-CDIP and DocVQA downloads.
- RVL-CDIP: legacy script issue, try Parquet-based community mirrors
- DocVQA: needs config name 'DocVQA'
"""
import os
from datasets import load_dataset

DATA_DIR = os.path.join(os.path.dirname(__file__), "datasets", "data")


def try_load(name, candidates):
    save_path = os.path.join(DATA_DIR, name)
    if os.path.exists(save_path):
        print(f"  [SKIP] {name} already exists")
        return True
    for (hf_id, kwargs) in candidates:
        print(f"  Trying load_dataset({hf_id!r}, {kwargs}) ...")
        try:
            ds = load_dataset(hf_id, **kwargs)
            ds.save_to_disk(save_path)
            print(f"  ✅ {name} saved from {hf_id}")
            return True
        except Exception as e:
            print(f"  ✗ failed: {e}")
    print(f"  ❌ All candidates failed for {name}")
    return False


print("→ [DOCVQA]")
try_load("docvqa", [
    ("lmms-lab/DocVQA",      {"name": "DocVQA"}),
    ("vidore/docvqa_test_subsampled", {}),
])

print("\n→ [RVL_CDIP]")
try_load("rvl_cdip", [
    ("JUNJIE99/rvl_cdip",       {}),
    ("Kameshr/rvl_cdip",        {}),
    ("clip-benchmark/rvl_cdip", {}),
])

print("\nDone.")
