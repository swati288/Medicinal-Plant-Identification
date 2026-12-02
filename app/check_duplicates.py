from pathlib import Path
from collections import defaultdict
import hashlib

ROOT = Path(__file__).resolve().parent.parent
DATASET = ROOT / "dataset"

extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

hash_groups = defaultdict(list)

for path in DATASET.rglob("*"):
    if path.is_file() and path.suffix.lower() in extensions:
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hash_groups[digest].append(path)
        except Exception as e:
            print("Error:", path, e)

duplicates = {
    digest: paths
    for digest, paths in hash_groups.items()
    if len(paths) > 1
}

print("\nTotal unique image hashes:", len(hash_groups))
print("Duplicate groups:", len(duplicates))

for paths in duplicates.values():
    print("\nDuplicate images:")
    for path in paths:
        print(" ", path.relative_to(ROOT))
