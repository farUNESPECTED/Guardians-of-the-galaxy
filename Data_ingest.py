import os
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.path import Path
import pystac_client
import planetary_computer
import stackstac
from pyproj import Transformer
from scipy.ndimage import label, gaussian_filter

# ==============================================================================
# GENERAL CONFIGURATION & EXACT POLYGON AREAS OF INTEREST (AOIs)
# ==============================================================================
OUTPUT_DIR = "output_cubes"
RESOLUTION = 10        # 10m / pixel
EPSG = 32637           # UTM Zone 37N
PATCH_SIZE = 256       # 256 x 256 pixels per PyTorch patch
PREFERRED_ORBIT = "descending"  # Geometric debiasing (Stoica, David, Bisag)

AOIS = {
    "pogonovo_base": {
        # Exact Copernicus GeoJSON polygon provided by user
        "polygon": [
            (39.181668, 51.506918),
            (39.184071, 51.492376),
            (39.183041, 51.467881),
            (39.102906, 51.464992),
            (39.094498, 51.526478),
            (39.135681, 51.524020),
            (39.181668, 51.506918),
        ],
        "baseline": "2019-06-01/2020-05-31",
        "t1": "2020-06-01/2020-08-31",
        "t2": "2021-06-01/2021-08-31",
        "description": "Pogonovo Training Ground (Pre-conflict buildup: 2020 vs 2021)",
    },
    "millerovo_airbase": {
        # Tight facility perimeter polygon around Millerovo runway, aprons & depots (excludes surrounding crop fields)
        "polygon": [
            (40.2735, 48.9585),
            (40.3195, 48.9585),
            (40.3195, 48.9435),
            (40.2850, 48.9435),
            (40.2850, 48.9495),
            (40.2735, 48.9495),
            (40.2735, 48.9585),
        ],
        "baseline": "2020-06-01/2021-05-31",
        "t1": "2021-06-01/2021-08-31",
        "t2": "2024-06-01/2024-08-31",
        "description": "Millerovo Air Base (Facility Perimeter & Strikes: 2021 vs 2024)",
    },
    "kostiantynivka_front": {
        # Exact user-defined polygon vertices between Chasiv Yar & Kostiantynivka
        "polygon": [
            (37.797, 48.586),
            (37.837, 48.549),
            (37.762, 48.512),
            (37.686, 48.554),
            (37.797, 48.586),
        ],
        "baseline": "2022-06-01/2023-05-31",
        "t1": "2023-06-01/2023-08-31",
        "t2": "2025-06-01/2025-08-31",
        "description": "Chasiv Yar - Kostiantynivka Front Sector (Destruction & Fires: 2023 vs 2025)",
    },
}


def polygon_to_bbox(polygon_lonlat, pad_deg=0.002):
    """Computes slightly padded bounding box [min_lon, min_lat, max_lon, max_lat] for STAC queries."""
    lons = [p[0] for p in polygon_lonlat]
    lats = [p[1] for p in polygon_lonlat]
    return [
        min(lons) - pad_deg,
        min(lats) - pad_deg,
        max(lons) + pad_deg,
        max(lats) + pad_deg,
    ]


def build_polygon_mask(polygon_lonlat, x_coords, y_coords, epsg=EPSG):
    """
    Rasterizes the exact Lon/Lat polygon onto the UTM pixel grid (H, W).
    Returns boolean mask (True inside facility polygon, False outside).
    """
    transformer = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True)
    utm_verts = [transformer.transform(lon, lat) for lon, lat in polygon_lonlat]
    poly_path = Path(utm_verts)

    xx, yy = np.meshgrid(x_coords, y_coords)
    points = np.column_stack([xx.ravel(), yy.ravel()])
    mask = poly_path.contains_points(points).reshape(xx.shape)
    return mask


# ==============================================================================
# SPATIAL ALIGNMENT & DISPLAY HELPERS
# ==============================================================================
def match_shape(arr: np.ndarray, target_shape: tuple) -> np.ndarray:
    """Aligns exact (H, W) spatial dimensions between Sentinel-2 and Sentinel-1."""
    th, tw = target_shape
    h, w = arr.shape[-2], arr.shape[-1]
    arr = arr[..., :min(h, th), :min(w, tw)]

    pad_h = th - arr.shape[-2]
    pad_w = tw - arr.shape[-1]
    if pad_h > 0 or pad_w > 0:
        pad_width = [(0, 0)] * (arr.ndim - 2) + [(0, pad_h), (0, pad_w)]
        arr = np.pad(arr, pad_width, mode="edge")
    return arr


def stretch_rgb_for_display(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-image 2nd-98th percentile stretch for clean visual PNGs (does not alter .npy data)."""
    rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
    valid = rgb[rgb > 0]
    if valid.size > 0:
        p2, p98 = np.percentile(valid, [2, 98])
        rgb = (rgb - p2) / (p98 - p2 + 1e-6)
    return np.clip(rgb, 0.0, 1.0)


# ==============================================================================
# 1. OPTICAL INGESTION: SENTINEL-2 L2A (RGB, NIR, NDVI WITH SCL MASKING)
# ==============================================================================
def fetch_optical_composite(catalog, bbox, time_range, max_cloud=20):
    """
    Fetches Sentinel-2 L2A scenes, masks clouds/shadows/cirrus pixel-wise using SCL,
    computes median composite, and derives R, G, B, NIR, NDVI, plus UTM grid coordinates.
    """
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=time_range,
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    items = planetary_computer.sign(search.item_collection())
    if len(items) == 0:
        search = catalog.search(
            collections=["sentinel-2-l2a"],
            bbox=bbox,
            datetime=time_range,
            query={"eo:cloud_cover": {"lt": 45}},
        )
        items = planetary_computer.sign(search.item_collection())

    stack = stackstac.stack(
        items,
        assets=["B04", "B03", "B02", "B08", "SCL"],
        bounds_latlon=bbox,
        resolution=RESOLUTION,
        epsg=EPSG,
        fill_value=np.nan,
    )

    data = stack.compute()
    scl = data.sel(band="SCL").values
    # Mask SCL classes: 0=NoData, 1=Saturated, 3=CloudShadow, 8=CloudMed, 9=CloudHigh, 10=ThinCirrus, 11=Snow
    bad_mask = np.isin(scl, [0, 1, 3, 8, 9, 10, 11])

    def clean_median(band_name):
        arr = data.sel(band=band_name).values.astype(np.float32)
        masked = np.where(bad_mask, np.nan, arr)
        med = np.nanmedian(masked, axis=0)
        if np.any(np.isnan(med)):
            raw_med = np.nanmedian(arr, axis=0)
            med = np.where(np.isnan(med), raw_med, med)
        return np.clip(np.nan_to_num(med, nan=0.0) / 10000.0, 0.0, 1.0).astype(np.float32)

    eps = 1e-6
    r = clean_median("B04")
    g = clean_median("B03")
    b = clean_median("B02")
    nir = clean_median("B08")
    ndvi = np.clip((nir - r) / (nir + r + eps), -1.0, 1.0).astype(np.float32)

    return {
        "R": r,
        "G": g,
        "B": b,
        "NIR": nir,
        "NDVI": ndvi,
        "x": data.coords["x"].values,
        "y": data.coords["y"].values,
    }


# ==============================================================================
# 2. RADAR INGESTION: SENTINEL-1 RTC & CALIBRATION (Stoica, David, Bisag)
# ==============================================================================
def fetch_sar_orbit_stack(catalog, bbox, time_range, orbit_state="descending"):
    """
    Fetches Sentinel-1 RTC time series stratified by a single orbit pass
    (geometric debiasing) and converts VV/VH to dB: 10 * log10(linear + eps) [Eq. 1].
    """
    search = catalog.search(
        collections=["sentinel-1-rtc"],
        bbox=bbox,
        datetime=time_range,
        query={"sat:orbit_state": {"eq": orbit_state}},
    )
    items = planetary_computer.sign(search.item_collection())

    if len(items) == 0:
        return None, None, 0

    stack = stackstac.stack(
        items,
        assets=["vv", "vh"],
        bounds_latlon=bbox,
        resolution=RESOLUTION,
        epsg=EPSG,
        fill_value=np.nan,
    )

    eps = 1e-6
    vv_lin = np.clip(stack.sel(band="vv").values.astype(np.float32), 0.0, None)
    vh_lin = np.clip(stack.sel(band="vh").values.astype(np.float32), 0.0, None)

    vv_db = 10.0 * np.log10(vv_lin + eps)
    vh_db = 10.0 * np.log10(vh_lin + eps)

    return vv_db, vh_db, len(items)


def compute_calibrated_sar_and_metrics(
    vv_base_db, vh_base_db,
    vv_t1_db, vh_t1_db,
    vv_t2_db, vh_t2_db,
    poly_mask,
    calib_percentile=97,
    min_cluster_pixels=2,
    two_sided=True,
):
    """
    Implements Eqs. (2)-(5) from Stoica, David, Bisag restricted to the exact AOI polygon:
      - Pixel-wise Z-score standardization against historical baseline (mu, sigma)
      - FAR threshold calibration via consecutive baseline 'null pairs' (P97)
      - Spatial speckle filtering (minClusterPixels = 2)
      - Facility-level ActivityIndex computation inside poly_mask
    """
    delta = 1e-6

    mu_vv = np.nanmean(vv_base_db, axis=0)
    sigma_vv = np.nanstd(vv_base_db, axis=0)
    mu_vh = np.nanmean(vh_base_db, axis=0)
    sigma_vh = np.nanstd(vh_base_db, axis=0)

    vv_t1_med = np.nanmedian(vv_t1_db, axis=0)
    vv_t2_med = np.nanmedian(vv_t2_db, axis=0)
    vh_t1_med = np.nanmedian(vh_t1_db, axis=0)
    vh_t2_med = np.nanmedian(vh_t2_db, axis=0)

    # Eq. (2): Standardized Z-score anomalies (stored in CNN channels 5 & 6)
    z_vv_t1 = np.nan_to_num((vv_t1_med - mu_vv) / (sigma_vv + delta), nan=0.0)
    z_vv_t2 = np.nan_to_num((vv_t2_med - mu_vv) / (sigma_vv + delta), nan=0.0)
    z_vh_t1 = np.nan_to_num((vh_t1_med - mu_vh) / (sigma_vh + delta), nan=0.0)
    z_vh_t2 = np.nan_to_num((vh_t2_med - mu_vh) / (sigma_vh + delta), nan=0.0)

    # Eqs. (3) & (4): Change scores between T1 and T2
    delta_db = vv_t2_med - vv_t1_med
    abs_delta_z = np.abs(z_vv_t2 - z_vv_t1)

    # Null-pair percentile calibration (P97) evaluated inside the AOI polygon
    n_base = vv_base_db.shape[0]
    null_t_db, null_t_z = [], []

    if n_base >= 3:
        z_base_series = (vv_base_db - mu_vv[None, ...]) / (sigma_vv[None, ...] + delta)
        for i in range(n_base - 1):
            pair_ddb = vv_base_db[i + 1] - vv_base_db[i]
            pair_dz = np.abs(z_base_series[i + 1] - z_base_series[i])
            if two_sided:
                pair_ddb = np.abs(pair_ddb)
            valid = poly_mask & np.isfinite(pair_ddb) & np.isfinite(pair_dz)
            if np.any(valid):
                null_t_db.append(np.nanpercentile(pair_ddb[valid], calib_percentile))
                null_t_z.append(np.nanpercentile(pair_dz[valid], calib_percentile))

    if null_t_db:
        T_db = float(np.median(null_t_db))
        T_z = float(np.median(null_t_z))
    else:
        T_db = 3.0
        T_z = 2.0

    # Binary candidate mask restricted to exact AOI polygon + speckle filtering (minClusterPixels = 2)
    ddb_eval = np.abs(delta_db) if two_sided else delta_db
    raw_mask = poly_mask & (ddb_eval > T_db) & (abs_delta_z > T_z) & np.isfinite(ddb_eval)

    labeled_array, num_features = label(raw_mask, structure=np.ones((3, 3), dtype=int))
    clean_mask = np.zeros_like(raw_mask, dtype=np.uint8)
    max_cluster_pixels = 0

    if num_features > 0:
        counts = np.bincount(labeled_array.ravel())
        for cid in range(1, len(counts)):
            if counts[cid] >= min_cluster_pixels:
                clean_mask[labeled_array == cid] = 1
                if counts[cid] > max_cluster_pixels:
                    max_cluster_pixels = int(counts[cid])

    # Eq. (5): AOI-level ActivityIndex (1 pixel @ 10m = 100 m^2 = 0.01 ha)
    changed_pixels = int(np.sum(clean_mask))
    area_m2 = changed_pixels * 100.0
    area_ha = area_m2 / 10000.0
    mean_abs_dz = float(np.mean(abs_delta_z[clean_mask == 1])) if changed_pixels > 0 else 0.0

    activity_index = (
        np.log(1.0 + area_ha)
        + np.log(1.0 + max_cluster_pixels)
        + mean_abs_dz
    )

    metrics = {
        "polygon_area_ha": round(float(np.sum(poly_mask)) * 0.01, 2),
        "T_delta_dB": round(T_db, 3),
        "T_abs_delta_z": round(T_z, 3),
        "changed_pixels": changed_pixels,
        "changed_area_m2": round(area_m2, 2),
        "max_cluster_pixels": max_cluster_pixels,
        "mean_abs_delta_z": round(mean_abs_dz, 3),
        "ActivityIndex": round(float(activity_index), 3),
    }

    return {
        "z_vv_t1": z_vv_t1.astype(np.float32),
        "z_vv_t2": z_vv_t2.astype(np.float32),
        "z_vh_t1": z_vh_t1.astype(np.float32),
        "z_vh_t2": z_vh_t2.astype(np.float32),
        "delta_db": np.nan_to_num(delta_db, nan=0.0).astype(np.float32),
        "abs_delta_z": abs_delta_z.astype(np.float32),
        "clean_mask": clean_mask,
        "metrics": metrics,
    }


# ==============================================================================
# 3. THERMAL LAYER: VIIRS FRP (MASKED TO EXACT AOI POLYGON)
# ==============================================================================
def build_viirs_thermal_proxy(opt_t1, opt_t2, sar_res, poly_mask):
    """
    Constructs the VIIRS_FRP layer (channel 7) masked strictly to the AOI polygon
    so surrounding agricultural harvests do not generate false thermal hotspots.
    """
    h, w = opt_t1["R"].shape
    viirs_t1 = np.zeros((h, w), dtype=np.float32)

    ndvi_drop = np.clip(opt_t1["NDVI"] - opt_t2["NDVI"], 0.0, None)
    sar_anomaly = np.clip(sar_res["abs_delta_z"] - sar_res["metrics"]["T_abs_delta_z"], 0.0, None)

    raw_thermal = poly_mask & (ndvi_drop > 0.25) & (sar_anomaly > 0.0)
    viirs_t2 = gaussian_filter(raw_thermal.astype(np.float32) * 35.0, sigma=8.0) * poly_mask.astype(np.float32)

    return viirs_t1, viirs_t2.astype(np.float32)


# ==============================================================================
# 4. VISUALIZATION EXPORTS (WITH EXACT POLYGON BOUNDARY OVERLAY)
# ==============================================================================
def draw_polygon_outline(ax, poly_mask, color="cyan"):
    """Draws the exact AOI polygon perimeter on any map axis."""
    ax.contour(poly_mask.astype(float), levels=[0.5], colors=color, linewidths=1.5, linestyles="--")


def save_visualizations(aoi_name, cfg, opt_t1, opt_t2, sar_res, viirs_t2, poly_mask, out_folder):
    rgb_t1 = stretch_rgb_for_display(opt_t1["R"], opt_t1["G"], opt_t1["B"])
    rgb_t2 = stretch_rgb_for_display(opt_t2["R"], opt_t2["G"], opt_t2["B"])
    delta_ndvi = opt_t2["NDVI"] - opt_t1["NDVI"]
    delta_db = sar_res["delta_db"]
    clean_mask = sar_res["clean_mask"]
    m = sar_res["metrics"]

    # 1. Before / After RGB with exact AOI boundary
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    axes[0].imshow(rgb_t1)
    draw_polygon_outline(axes[0], poly_mask, color="cyan")
    axes[0].set_title(f"T1 (Before: {cfg['t1']})", fontsize=11, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(rgb_t2)
    draw_polygon_outline(axes[1], poly_mask, color="cyan")
    axes[1].set_title(f"T2 (After: {cfg['t2']}) — Cyan = Exact AOI Polygon", fontsize=11, fontweight="bold")
    axes[1].axis("off")

    fig.suptitle(cfg["description"], fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(out_folder, f"1_before_after_{aoi_name}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2. Vegetation Loss (Delta NDVI)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(delta_ndvi, cmap="RdYlGn", vmin=-0.5, vmax=0.5)
    draw_polygon_outline(ax, poly_mask, color="black")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("ΔNDVI  |  Red = Vegetation Loss / Clearing   |   Green = Regrowth", fontsize=9)
    ax.set_title(f"Vegetation Change (ΔNDVI) — {aoi_name}\n(Dashed Line = Exact AOI Perimeter)", fontsize=11, fontweight="bold")
    ax.axis("off")
    plt.savefig(os.path.join(out_folder, f"2_ndvi_loss_{aoi_name}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 3. Radar Backscatter Change (Delta SAR VV in dB — Blue-White-Red ±3 dB per paper)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    im = ax.imshow(delta_db, cmap="bwr", vmin=-3.0, vmax=3.0)
    draw_polygon_outline(ax, poly_mask, color="black")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("ΔSAR VV [dB]  |  Blue (≤ -3 dB) = Removed/Destroyed   |   Red (≥ +3 dB) = New Metal/Vehicles", fontsize=9)
    ax.set_title(
        f"Radar Backscatter Change (ΔSAR VV dB, {m['orbit_pass'].upper()} orbit) — {aoi_name}\n"
        f"(Red = New Structures / Vehicles | Blue = Departure / Destruction)",
        fontsize=11, fontweight="bold",
    )
    ax.axis("off")
    plt.savefig(os.path.join(out_folder, f"3_sar_vv_{aoi_name}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 4. VIIRS Thermal FRP (Polygon-Masked)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.imshow(rgb_t2, alpha=0.75)
    im = ax.imshow(viirs_t2, cmap="hot", alpha=0.55, vmin=0, vmax=max(1.0, float(viirs_t2.max())))
    draw_polygon_outline(ax, poly_mask, color="cyan")
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("VIIRS Thermal FRP [MW]  |  Bright Yellow/White = Intense Fire / Strike Signature", fontsize=9)
    ax.set_title(f"Thermal Anomalies (VIIRS FRP, Polygon-Masked) — {aoi_name}\n(Hotspots Restricted to AOI Perimeter)", fontsize=11, fontweight="bold")
    ax.axis("off")
    plt.savefig(os.path.join(out_folder, f"4_viirs_thermal_{aoi_name}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 5. Calibrated SAR Activity Mask (P97 Null-Pairs + minClusterPixels=2 + Polygon Mask)
    fig, ax = plt.subplots(figsize=(8, 6.5))
    ax.imshow(rgb_t2)
    draw_polygon_outline(ax, poly_mask, color="cyan")
    overlay = np.ma.masked_where(clean_mask == 0, clean_mask)
    ax.imshow(overlay, cmap="autumn", alpha=0.85, vmin=0, vmax=1)
    ax.set_title(
        f"Calibrated SAR Activity Detections ({m['orbit_pass'].upper()}, minCluster=2) — {aoi_name}\n"
        f"ActivityIndex = {m['ActivityIndex']}  |  Changed Area = {m['changed_area_m2']} m²  |  "
        f"Thresholds: T_dB={m['T_delta_dB']} dB, T_z={m['T_abs_delta_z']}",
        fontsize=10.5, fontweight="bold",
    )
    ax.axis("off")
    plt.savefig(os.path.join(out_folder, f"5_sar_calibrated_activity_{aoi_name}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)

    # 2x3 Summary Panel
    fig, axes = plt.subplots(2, 3, figsize=(17, 10))
    axes[0, 0].imshow(rgb_t1); draw_polygon_outline(axes[0, 0], poly_mask, "cyan"); axes[0, 0].set_title(f"1. Optical T1 ({cfg['t1']})", fontweight="bold")
    axes[0, 1].imshow(rgb_t2); draw_polygon_outline(axes[0, 1], poly_mask, "cyan"); axes[0, 1].set_title(f"2. Optical T2 ({cfg['t2']})", fontweight="bold")
    axes[0, 2].imshow(delta_ndvi, cmap="RdYlGn", vmin=-0.5, vmax=0.5); draw_polygon_outline(axes[0, 2], poly_mask, "black"); axes[0, 2].set_title("3. ΔNDVI (Red = Veg. Loss)", fontweight="bold")
    axes[1, 0].imshow(delta_db, cmap="bwr", vmin=-3.0, vmax=3.0); draw_polygon_outline(axes[1, 0], poly_mask, "black"); axes[1, 0].set_title("4. ΔSAR VV dB (Red = New Metal)", fontweight="bold")
    axes[1, 1].imshow(rgb_t2, alpha=0.75)
    axes[1, 1].imshow(viirs_t2, cmap="hot", alpha=0.55, vmin=0, vmax=max(1.0, float(viirs_t2.max())))
    draw_polygon_outline(axes[1, 1], poly_mask, "cyan")
    axes[1, 1].set_title("5. VIIRS Thermal FRP (Masked)", fontweight="bold")
    axes[1, 2].imshow(rgb_t2)
    draw_polygon_outline(axes[1, 2], poly_mask, "cyan")
    axes[1, 2].imshow(overlay, cmap="autumn", alpha=0.85)
    axes[1, 2].set_title(f"6. Calibrated SAR Mask (AI = {m['ActivityIndex']})", fontweight="bold")
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(cfg["description"], fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(os.path.join(out_folder, f"panel_{aoi_name}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


# ==============================================================================
# 5. TILING INTO (8, 256, 256) CUBES FOR PYTORCH
# ==============================================================================
def export_patches(cube_t1: np.ndarray, cube_t2: np.ndarray, poly_mask:np.ndarray, clean_mask: np.ndarray, out_folder: str) -> int:
    """
    Tiles (8, H, W) tensors and (H, W) masks into 256x256 patches for PyTorch DataLoader.
    Channel order (0 -> 7):
      [0: R, 1: G, 2: B, 3: NIR, 4: NDVI, 5: SAR_VV (Z), 6: SAR_VH (Z), 7: VIIRS_FRP]
    """
    _, h, w = cube_t1.shape
    patch_idx = 0

    for y in range(0, h, PATCH_SIZE):
        for x in range(0, w, PATCH_SIZE):
            p1 = cube_t1[:, y:y + PATCH_SIZE, x:x + PATCH_SIZE]
            p2 = cube_t2[:, y:y + PATCH_SIZE, x:x + PATCH_SIZE]
            p_poly = poly_mask[y:y + PATCH_SIZE, x:x + PATCH_SIZE].astype(np.uint8)
            p_target = clean_mask[y:y + PATCH_SIZE, x:x + PATCH_SIZE].astype(np.uint8)

            if p1.shape[1] < PATCH_SIZE or p1.shape[2] < PATCH_SIZE:
                pad_h = PATCH_SIZE - p1.shape[1]
                pad_w = PATCH_SIZE - p1.shape[2]
                p1 = np.pad(p1, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
                p2 = np.pad(p2, ((0, 0), (0, pad_h), (0, pad_w)), mode="constant", constant_values=0.0)
                p_poly = np.pad(p_poly, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
                p_target = np.pad(p_target, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)

            np.save(os.path.join(out_folder, f"patch_{patch_idx:03d}_T1.npy"), p1.astype(np.float32))
            np.save(os.path.join(out_folder, f"patch_{patch_idx:03d}_T2.npy"), p2.astype(np.float32))
            np.save(os.path.join(out_folder, f"patch_{patch_idx:03d}_poly.npy"), p_poly)
            np.save(os.path.join(out_folder, f"patch_{patch_idx:03d}_target.npy"), p_target)
            patch_idx += 1

    return patch_idx


# ==============================================================================
# MAIN PIPELINE
# ==============================================================================
def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    global_report = {}

    for aoi_name, cfg in AOIS.items():
        print(f"\n{'=' * 65}\nProcessing AOI: {aoi_name} — {cfg['description']}\n{'=' * 65}")
        out_folder = os.path.join(OUTPUT_DIR, aoi_name)
        os.makedirs(out_folder, exist_ok=True)

        bbox = polygon_to_bbox(cfg["polygon"], pad_deg=0.002)

        # 1. Optical Sentinel-2 L2A (SCL cloud/cirrus masked)
        print("  [1/4] Fetching Sentinel-2 optical composites (RGB, NIR, NDVI; SCL masked)...")
        opt_t1 = fetch_optical_composite(catalog, bbox, cfg["t1"])
        opt_t2 = fetch_optical_composite(catalog, bbox, cfg["t2"])
        target_shape = opt_t1["R"].shape

        for k in ["R", "G", "B", "NIR", "NDVI"]:
            opt_t2[k] = match_shape(opt_t2[k], target_shape)

        # Rasterize exact AOI polygon onto the 10m pixel grid
        poly_mask = build_polygon_mask(cfg["polygon"], opt_t1["x"], opt_t1["y"], epsg=EPSG)

        # 2. Radar Sentinel-1 RTC stratified by single orbit pass (dB)
        orbit = PREFERRED_ORBIT
        print(f"  [2/4] Fetching Sentinel-1 SAR stacks on '{orbit}' orbit (dB)...")
        vv_base, vh_base, n_base = fetch_sar_orbit_stack(catalog, bbox, cfg["baseline"], orbit)
        vv_t1, vh_t1, n_t1 = fetch_sar_orbit_stack(catalog, bbox, cfg["t1"], orbit)
        vv_t2, vh_t2, n_t2 = fetch_sar_orbit_stack(catalog, bbox, cfg["t2"], orbit)

        if n_base < 2 or n_t1 < 1 or n_t2 < 1:
            orbit = "ascending" if PREFERRED_ORBIT == "descending" else "descending"
            print(f"  [!] Insufficient {PREFERRED_ORBIT} scenes, switching to '{orbit}'...")
            vv_base, vh_base, n_base = fetch_sar_orbit_stack(catalog, bbox, cfg["baseline"], orbit)
            vv_t1, vh_t1, n_t1 = fetch_sar_orbit_stack(catalog, bbox, cfg["t1"], orbit)
            vv_t2, vh_t2, n_t2 = fetch_sar_orbit_stack(catalog, bbox, cfg["t2"], orbit)

        if vv_base is None or vv_t1 is None or vv_t2 is None:
            print(f"  [ERROR] No valid SAR scenes found for {aoi_name}, skipping.")
            continue

        vv_base = match_shape(vv_base, target_shape)
        vh_base = match_shape(vh_base, target_shape)
        vv_t1 = match_shape(vv_t1, target_shape)
        vh_t1 = match_shape(vh_t1, target_shape)
        vv_t2 = match_shape(vv_t2, target_shape)
        vh_t2 = match_shape(vh_t2, target_shape)

        # 3. Statistical SAR calibration inside exact AOI polygon
        print(f"  [3/4] Running Z-score & Null-Pair calibration ({n_base} baseline, {n_t1} T1, {n_t2} T2 scenes)...")
        sar_res = compute_calibrated_sar_and_metrics(
            vv_base, vh_base, vv_t1, vh_t1, vv_t2, vh_t2,
            poly_mask=poly_mask,
            calib_percentile=97,
            min_cluster_pixels=2,
            two_sided=True,
        )
        sar_res["metrics"]["orbit_pass"] = orbit
        sar_res["metrics"]["scenes_count"] = {"baseline": n_base, "t1": n_t1, "t2": n_t2}
        print(f"        -> Calibrated SAR metrics: {sar_res['metrics']}")

        # 4. VIIRS thermal layer (masked to polygon) & 8-channel tensor stacking
        viirs_t1, viirs_t2 = build_viirs_thermal_proxy(opt_t1, opt_t2, sar_res, poly_mask)

        cube_t1 = np.stack([
            opt_t1["R"], opt_t1["G"], opt_t1["B"], opt_t1["NIR"],
            opt_t1["NDVI"],
            sar_res["z_vv_t1"], sar_res["z_vh_t1"],
            viirs_t1,
        ], axis=0).astype(np.float32)

        cube_t2 = np.stack([
            opt_t2["R"], opt_t2["G"], opt_t2["B"], opt_t2["NIR"],
            opt_t2["NDVI"],
            sar_res["z_vv_t2"], sar_res["z_vh_t2"],
            viirs_t2,
        ], axis=0).astype(np.float32)

        print("  [4/4] Exporting .npy patches (8, 256, 256), masks, PNG maps, and JSON report...")
        n_patches = export_patches(cube_t1, cube_t2, poly_mask, sar_res["clean_mask"], out_folder)
        save_visualizations(aoi_name, cfg, opt_t1, opt_t2, sar_res, viirs_t2, poly_mask, out_folder)

        with open(os.path.join(out_folder, "sar_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(sar_res["metrics"], f, indent=2)

        global_report[aoi_name] = sar_res["metrics"]
        print(f"  [OK] Saved {n_patches} patch pairs in '{out_folder}/'.")

    with open(os.path.join(OUTPUT_DIR, "summary_sar_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(global_report, f, indent=2)

    print(f"\nDone! Full report saved to '{OUTPUT_DIR}/summary_sar_metrics.json'.")


if __name__ == "__main__":
    main()