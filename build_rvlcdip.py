"""
Build rvl_cdip Arrow dataset from cached tarball using chunked streaming.
Avoids OOM by writing shards incrementally rather than accumulating in RAM.
"""
import os
import tarfile
from pathlib import Path
from datasets import Dataset, DatasetDict, Features, ClassLabel, Image as HFImage

DATA_DIR = Path(__file__).parent / "datasets" / "data"
WORK_DIR = DATA_DIR / "_rvlcdip_work"
SAVE_PATH = DATA_DIR / "rvl_cdip"
TARBALL = WORK_DIR / "data" / "rvl-cdip.tar.gz"

CLASSES = [
    "letter", "form", "email", "handwritten", "advertisement",
    "scientific report", "scientific publication", "specification",
    "file folder", "news article", "budget", "invoice",
    "presentation", "questionnaire", "resume", "memo",
]

FEATURES = Features({
    "image": HFImage(),
    "label": ClassLabel(names=CLASSES),
})

CHUNK_SIZE = 5000  # images per shard (keeps peak RAM low)

if SAVE_PATH.exists():
    print(f"[SKIP] rvl_cdip already exists at {SAVE_PATH}")
    exit(0)

if not TARBALL.exists():
    print(f"[ERROR] Tarball not found: {TARBALL}")
    exit(1)

# ── Load label files ────────────────────────────────────────────────────────
print("Loading label files...")
label_data = {}
for split in ("train", "val", "test"):
    local = WORK_DIR / f"{split}.txt"
    entries = []
    with open(local) as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) == 2:
                path, cls_id = parts
                entries.append((path, CLASSES[int(cls_id)]))
    label_data[split] = entries
    print(f"  {split}: {len(entries)} examples")

# Build reverse lookup: tarball-relative-path → (split, label)
path_to_split_label: dict[str, tuple[str, str]] = {}
for split_name, entries in label_data.items():
    for path, label in entries:
        path_to_split_label[path] = (split_name, label)

total_expected = sum(len(e) for e in label_data.values())
print(f"Total expected: {total_expected}")

# ── Streaming chunked extraction ─────────────────────────────────────────────
# We accumulate CHUNK_SIZE images at a time, then write a shard to disk.
# At the end we concatenate all shards into one DatasetDict.

shard_dir = WORK_DIR / "shards"
shard_dir.mkdir(parents=True, exist_ok=True)

accum: dict[str, dict] = {s: {"image": [], "label": []} for s in label_data}
found_count = 0
shard_idx = 0

def flush_shards(accum, shard_idx):
    """Write accumulated chunks to disk and reset buffers."""
    for split_name, data in accum.items():
        if not data["image"]:
            continue
        shard_path = shard_dir / f"{split_name}_shard_{shard_idx:05d}"
        ds = Dataset.from_dict(data, features=FEATURES)
        ds.save_to_disk(str(shard_path))
        print(f"  [shard] wrote {split_name}_shard_{shard_idx:05d} ({len(data['image'])} examples)")
        data["image"].clear()
        data["label"].clear()
    return shard_idx + 1

print("Streaming through tarball (chunked)...")
with tarfile.open(str(TARBALL), "r:gz") as tar:
    for member in tar:
        raw = member.name.lstrip("./")
        # Tarball paths: "images/imagesX/.../file.tif"
        # Label paths:           "imagesX/.../file.tif"
        rel_path = raw[len("images/"):] if raw.startswith("images/") else raw

        if rel_path not in path_to_split_label or not member.isfile():
            continue

        f = tar.extractfile(member)
        if not f:
            continue

        split_name, label = path_to_split_label[rel_path]
        accum[split_name]["image"].append({"bytes": f.read(), "path": rel_path})
        accum[split_name]["label"].append(label)
        found_count += 1

        if found_count % CHUNK_SIZE == 0:
            print(f"  Progress: {found_count}/{total_expected}")
            shard_idx = flush_shards(accum, shard_idx)

        if found_count >= total_expected:
            break

# Flush remaining
if any(len(v["image"]) > 0 for v in accum.values()):
    shard_idx = flush_shards(accum, shard_idx)

print(f"Extraction complete: {found_count}/{total_expected} images in {shard_idx} shard batches")

# ── Concatenate shards ────────────────────────────────────────────────────────
from datasets import concatenate_datasets, load_from_disk

print("Concatenating shards into final DatasetDict...")
splits = {}
for split_name in label_data:
    shard_paths = sorted(shard_dir.glob(f"{split_name}_shard_*"))
    if not shard_paths:
        print(f"  [WARN] No shards for {split_name}")
        continue
    ds_list = [load_from_disk(str(p)) for p in shard_paths]
    splits[split_name] = concatenate_datasets(ds_list)
    print(f"  {split_name}: {len(splits[split_name])} examples")

dd = DatasetDict(splits)
print(f"Saving to {SAVE_PATH} ...")
dd.save_to_disk(str(SAVE_PATH))
print("rvl_cdip saved successfully!")

# Cleanup shards
import shutil
shutil.rmtree(str(shard_dir))
print("Shard temp dir cleaned up.")
