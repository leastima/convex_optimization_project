"""Generate the paper's complete BSD training patches in a dense float32 file.

Patch values and order match upstream preprocessing.py with patch_size=40,
stride=10, aug_times=1, and scales [1, .9, .8, .7]. Dense storage avoids
238,400 individual HDF5 objects and upstream's intermediate float64 storage.
The original loader casts those float64 values back to float32 for training.
"""
from contextlib import redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "official"))
from training.data.preprocessing import Im2Patch


def main():
    directory = ROOT / "training_data"
    directory.mkdir(exist_ok=True)
    path = directory / "bsd400_patches_40_stride10.npy"
    manifest_path = directory / "manifest.json"
    if path.exists() and manifest_path.exists():
        data = np.load(path, mmap_mode="r")
        assert data.shape == (238400, 1, 40, 40) and data.dtype == np.float32
        print("Complete existing patch file found", flush=True)
        return
    files = sorted((ROOT / "official/training/data/images/BSD/train").glob("*.png"))
    assert len(files) == 400
    scales = [1, .9, .8, .7]
    images = []
    count = 0
    for p in files:
        image = cv2.imread(str(p))
        h, w = image.shape[:2]
        n = sum(((int(h*s)-40)//10+1)*((int(w*s)-40)//10+1) for s in scales)
        images.append({"image": p.name, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                       "start": count, "stop": count+n})
        count += n
    assert count == 238400
    partial = path.with_suffix(".partial.npy")
    target = np.lib.format.open_memmap(partial, mode="w+", dtype=np.float32, shape=(count, 1, 40, 40))
    cursor, checked = 0, 0
    for image_index, p in enumerate(files):
        raw = cv2.imread(str(p))
        h, w = raw.shape[:2]
        for scale in scales:
            resized = cv2.resize(raw, (int(w*scale), int(h*scale)), interpolation=cv2.INTER_CUBIC)
            normalized = np.float32(np.expand_dims(resized[:, :, 0].copy(), 0) / 255.)
            patches = np.lib.stride_tricks.sliding_window_view(normalized[0], (40, 40))[::10, ::10]
            patches = patches.reshape(-1, 1, 40, 40)
            if image_index in [0, 99, 199, 299, 399]:
                with redirect_stdout(io.StringIO()):
                    reference = Im2Patch(normalized, win=40, stride=10)
                reference = reference.transpose(3, 0, 1, 2).astype(np.float32)
                assert np.array_equal(patches, reference)
                checked += len(patches)
            target[cursor:cursor+len(patches)] = patches
            cursor += len(patches)
        if (image_index + 1) % 50 == 0:
            print(f"{image_index+1}/400 source images; {cursor} patches", flush=True)
    assert cursor == count
    target.flush()
    del target
    partial.replace(path)
    manifest = {"shape": [count, 1, 40, 40], "dtype": "float32", "scales": scales,
                "stride": 10, "augmentations_per_patch": 1, "source_images": images,
                "patches_bitwise_checked_against_upstream": checked,
                "note": "Same float32 tensors as upstream loader; dense storage layout only."}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Done: {path}; {path.stat().st_size/1e9:.3f} GB", flush=True)


if __name__ == "__main__":
    main()
