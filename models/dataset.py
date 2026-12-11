import os
import glob
import random
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path

# Automatically points to .../Guardians-of-the-galaxy/output_cubes
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CUBES_DIR = PROJECT_ROOT / "output_cubes"

class BitemporalCubeDataset(Dataset):
    """
    Loads co-registered (8, 256, 256) T1/T2 satellite cubes and masks from output_cubes/.
    Slices the first 7 channels [R, G, B, NIR, NDVI, SAR_VV_Z, SAR_VH_Z] to prevent
    target leakage from synthetic Channel 7 (VIIRS_FRP).
    """

    def __init__(self, root_dir: str, aoi_names: list[str], augment: bool = False):
        self.augment = augment
        self.samples = []

        for aoi in aoi_names:
            aoi_dir = os.path.join(root_dir, aoi)
            t1_files = sorted(glob.glob(os.path.join(aoi_dir, "patch_*_T1.npy")))
            for t1_path in t1_files:
                base = t1_path[:-7]  # strips "_T1.npy"
                t2_path = f"{base}_T2.npy"
                poly_path = f"{base}_poly.npy"
                target_path = f"{base}_target.npy"

                if all(os.path.exists(p) for p in [t2_path, poly_path, target_path]):
                    self.samples.append({
                        "aoi": aoi,
                        "patch_id": os.path.basename(base),
                        "t1": t1_path,
                        "t2": t2_path,
                        "poly": poly_path,
                        "target": target_path,
                    })

        if not self.samples:
            raise RuntimeError(f"No valid patch sets found in {root_dir} for AOIs: {aoi_names}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        item = self.samples[idx]

        # Keep channels 0..6 only (drop synthetic Channel 7)
        t1 = np.nan_to_num(np.load(item["t1"])[:7], nan=0.0, posinf=0.0, neginf=0.0)
        t2 = np.nan_to_num(np.load(item["t2"])[:7], nan=0.0, posinf=0.0, neginf=0.0)
        poly = np.load(item["poly"]).astype(np.float32)
        target = np.load(item["target"]).astype(np.float32)

        # Synchronized spatial augmentations for training
        if self.augment:
            k = random.randint(0, 3)
            if k > 0:
                t1 = np.rot90(t1, k, axes=(1, 2)).copy()
                t2 = np.rot90(t2, k, axes=(1, 2)).copy()
                poly = np.rot90(poly, k, axes=(0, 1)).copy()
                target = np.rot90(target, k, axes=(0, 1)).copy()

            if random.random() > 0.5:
                t1 = np.flip(t1, axis=2).copy()
                t2 = np.flip(t2, axis=2).copy()
                poly = np.flip(poly, axis=1).copy()
                target = np.flip(target, axis=1).copy()

            if random.random() > 0.5:
                t1 = np.flip(t1, axis=1).copy()
                t2 = np.flip(t2, axis=1).copy()
                poly = np.flip(poly, axis=0).copy()
                target = np.flip(target, axis=0).copy()

        return {
            "t1": torch.from_numpy(t1).float(),               # (7, 256, 256)
            "t2": torch.from_numpy(t2).float(),               # (7, 256, 256)
            "poly": torch.from_numpy(poly).unsqueeze(0),      # (1, 256, 256)
            "target": torch.from_numpy(target).unsqueeze(0),  # (1, 256, 256)
            "aoi": item["aoi"],
            "patch_id": item["patch_id"],
        }


if __name__ == "__main__":
    # Quick sanity check
    ds = BitemporalCubeDataset(str(DEFAULT_CUBES_DIR), ["pogonovo_base", "millerovo_airbase", "kostiantynivka_front"])
    sample = ds[0]
    print(f"Total patches loaded: {len(ds)}")
    print(f"T1 shape: {sample['t1'].shape} | Target positive pixels: {sample['target'].sum().item():.0f}")