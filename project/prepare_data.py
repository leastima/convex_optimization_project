"""Build only the BSD validation/test HDF5 files using upstream's conversion."""
from pathlib import Path
import hashlib
import json

import cv2
import h5py
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "official/training/data"
OUT = DATA / "preprocessed/BSD"
OUT.mkdir(parents=True, exist_ok=True)
manifest = {}
for source, target, expected in [("Set68", "test.h5", 68), ("Set12", "validation.h5", 12)]:
    paths = sorted((DATA / "images/BSD" / source).glob("*.png"))
    assert len(paths) == expected, (source, len(paths))
    entries = []
    with h5py.File(OUT / target, "w") as handle:
        for i, path in enumerate(paths):
            # Exactly the first BGR channel and float32 normalization used upstream.
            image = cv2.imread(str(path))
            array = np.float32(np.expand_dims(image[:, :, 0], 0) / 255.0)
            handle.create_dataset(str(i), data=array)
            entries.append({"key": str(i), "image": path.name,
                            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                            "shape": list(array.shape)})
    manifest[target] = entries
    print(f"{target}: {len(paths)} images", flush=True)
(ROOT / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
