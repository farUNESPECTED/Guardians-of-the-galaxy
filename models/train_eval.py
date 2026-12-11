import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from dataset import BitemporalCubeDataset, DEFAULT_CUBES_DIR
from arch import FCSiamDiff, FCSiamConc, SiameseMobileNetV2

ALL_AOIS = ["pogonovo_base", "millerovo_airbase", "kostiantynivka_front"]
RESULTS_DIR = Path(__file__).resolve().parent.parent / "model_results"


class BCEDiceLoss(nn.Module):
    def __init__(self, pos_weight: float = 8.0):
        super().__init__()
        self.pos_weight = pos_weight

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weight = torch.tensor([self.pos_weight], device=logits.device)
        bce = nn.functional.binary_cross_entropy_with_logits(logits, targets, pos_weight=weight)

        probs = torch.sigmoid(logits)
        smooth = 1.0
        intersection = (probs * targets).sum(dim=(1, 2, 3))
        union = probs.sum(dim=(1, 2, 3)) + targets.sum(dim=(1, 2, 3))
        dice = 1.0 - ((2.0 * intersection + smooth) / (union + smooth)).mean()
        return 0.5 * bce + 0.5 * dice


def compute_metrics(preds_bin: np.ndarray, targets: np.ndarray, polys: np.ndarray) -> dict:
    """
    Computes F1, Precision, Recall inside the AOI polygon, plus False Alarm Rate (FAR)
    outside the polygon compared against raw unmasked SAR Z-score thresholding (|ΔZ_VV| > 2.0).
    """
    inside = polys > 0.5
    outside = ~inside

    tp = np.sum((preds_bin == 1) & (targets == 1) & inside)
    fp = np.sum((preds_bin == 1) & (targets == 0) & inside)
    fn = np.sum((preds_bin == 0) & (targets == 1) & inside)

    precision = float(tp / (tp + fp + 1e-6))
    recall = float(tp / (tp + fn + 1e-6))
    f1 = float(2 * precision * recall / (precision + recall + 1e-6))

    # False alarm rate outside facility perimeter
    far_outside = float(np.sum((preds_bin == 1) & outside) / (np.sum(outside) + 1e-6))

    return {
        "F1_inside_AOI": round(f1, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "FAR_outside_AOI_pct": round(far_outside * 100.0, 4),
        "TP_pixels": int(tp),
        "FP_pixels": int(fp),
        "FN_pixels": int(fn),
    }


def run_fold(model_name: str, test_aoi: str, epochs: int = 35, batch_size: int = 4, lr: float = 1e-3):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_aois = [a for a in ALL_AOIS if a != test_aoi]

    train_ds = BitemporalCubeDataset(str(DEFAULT_CUBES_DIR), train_aois, augment=True)
    test_ds = BitemporalCubeDataset(str(DEFAULT_CUBES_DIR), [test_aoi], augment=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    if model_name == "FCSiamDiff":
        model = FCSiamDiff(in_channels=7)
    elif model_name == "FCSiamConc":
        model = FCSiamConc(in_channels=7)
    elif model_name == "SiameseMobileNetV2":
        model = SiameseMobileNetV2(in_channels=7, pretrained=True)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")
    model.to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = BCEDiceLoss(pos_weight=10.0)

    best_f1 = -1.0
    best_metrics = {}
    best_preds = []

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            t1 = batch["t1"].to(device)
            t2 = batch["t2"].to(device)
            target = batch["target"].to(device)

            optimizer.zero_grad()
            logits = model(t1, t2)
            loss = criterion(logits, target)
            loss.backward()
            optimizer.step()

        # Evaluate on held-out AOI
        model.eval()
        all_probs, all_targets, all_polys, all_raw_sar = [], [], [], []
        with torch.no_grad():
            for batch in test_loader:
                t1 = batch["t1"].to(device)
                t2 = batch["t2"].to(device)
                probs = torch.sigmoid(model(t1, t2)).cpu().numpy()
                all_probs.append(probs)
                all_targets.append(batch["target"].numpy())
                all_polys.append(batch["poly"].numpy())

                # Uncalibrated single-sensor SAR baseline: |Z_vv_t2 - Z_vv_t1| > 2.0
                raw_sar = (torch.abs(t2[:, 5:6] - t1[:, 5:6]) > 2.0).cpu().numpy().astype(np.uint8)
                all_raw_sar.append(raw_sar)

        probs_cat = np.concatenate(all_probs, axis=0)
        targets_cat = np.concatenate(all_targets, axis=0)
        polys_cat = np.concatenate(all_polys, axis=0)
        raw_sar_cat = np.concatenate(all_raw_sar, axis=0)

        preds_bin = (probs_cat > 0.5).astype(np.uint8)
        metrics = compute_metrics(preds_bin, targets_cat, polys_cat)
        raw_metrics = compute_metrics(raw_sar_cat, targets_cat, polys_cat)
        metrics["Raw_SAR_FAR_outside_AOI_pct"] = raw_metrics["FAR_outside_AOI_pct"]

        if metrics["F1_inside_AOI"] >= best_f1:
            best_f1 = metrics["F1_inside_AOI"]
            best_metrics = metrics
            best_preds = list(zip(test_ds.samples, probs_cat, targets_cat, polys_cat))
            fold_dir = RESULTS_DIR / model_name / test_aoi
            fold_dir.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), fold_dir / "best_model.pth")

    # Save visual comparison for the patch with the most activity
    best_patch = max(best_preds, key=lambda x: x[2].sum())
    sample_info, prob_map, target_map, poly_map = best_patch
    t1_arr = np.load(sample_info["t1"])
    t2_arr = np.load(sample_info["t2"])

    def norm_rgb(cube):
        rgb = np.transpose(cube[:3], (1, 2, 0))
        p2, p98 = np.percentile(rgb, [2, 98])
        return np.clip((rgb - p2) / (p98 - p2 + 1e-6), 0, 1)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    axes[0].imshow(norm_rgb(t1_arr)); axes[0].set_title("T1 Optical RGB")
    axes[1].imshow(norm_rgb(t2_arr)); axes[1].set_title("T2 Optical RGB")
    axes[2].imshow(target_map[0], cmap="autumn", vmin=0, vmax=1)
    axes[2].contour(poly_map[0], levels=[0.5], colors="cyan", linestyles="--")
    axes[2].set_title("Calibrated SAR Target")
    axes[3].imshow(prob_map[0], cmap="inferno", vmin=0, vmax=1)
    axes[3].contour(poly_map[0], levels=[0.5], colors="cyan", linestyles="--")
    axes[3].set_title(f"{model_name} Prob (F1={best_metrics['F1_inside_AOI']})")
    for ax in axes:
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / model_name / test_aoi / "best_patch_comparison.png", dpi=200)
    plt.close(fig)

    return best_metrics


def main():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}

    for model_name in ["FCSiamDiff", "FCSiamConc", "SiameseMobileNetV2"]:
        summary[model_name] = {}
        print(f"\n{'='*60}\nRunning 3-Fold Leave-One-AOI-Out CV: {model_name}\n{'='*60}")
        for test_aoi in ALL_AOIS:
            metrics = run_fold(model_name, test_aoi, epochs=35)
            summary[model_name][test_aoi] = metrics
            print(f"  Held-out AOI [{test_aoi}]: {metrics}")

    with open(RESULTS_DIR / "cv_comparison_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved full benchmark table & figures to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()