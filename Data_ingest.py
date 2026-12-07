import os
import urllib.request
import urllib.error
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from shapely.geometry import shape
from pyproj import Transformer
import pystac_client
import planetary_computer
from odc.stac import load

OUT_ROOT = "output_cubes"
FIRMS_MAP_KEY = os.getenv("FIRMS_MAP_KEY", "PASTE_YOUR_FIRMS_MAP_KEY_HERE")

AOIS = {
    "pogonovo_base": {
        "polygon": {
            "type": "Polygon",
            "coordinates": [[[39.181668, 51.506918], [39.184071, 51.492376],
                             [39.183041, 51.467881], [39.102906, 51.464992],
                             [39.094498, 51.526478], [39.135681, 51.52402],
                             [39.181668, 51.506918]]]
        },
        "t1": "2020-07-01/2020-09-15",
        "t2": "2021-07-01/2021-09-15",
    },
    "millerovo_airbase": {
        "polygon": {
            "type": "Polygon",
            "coordinates": [[[40.268405, 48.966186], [40.326404, 48.965848],
                             [40.327949, 48.941486], [40.270378, 48.941994],
                             [40.268405, 48.966186]]]
        },
        "t1": "2021-07-01/2021-09-15",
        "t2": "2024-06-15/2024-08-31",
    },
    "kostiantynivka_front": {
        "polygon": {
            "type": "Polygon",
            "coordinates": [[[37.797324, 48.585903], [37.837477, 48.54885],
                             [37.761632, 48.512225], [37.68613, 48.553625],
                             [37.754081, 48.595673], [37.797324, 48.585903]]]
        },
        "t1": "2023-06-15/2023-08-31",
        "t2": "2025-06-15/2025-08-31",
    }
}


def get_bbox(geojson_poly, buffer_deg=0.005):
    """Uses the exact polygon bounds with a tight ~500m margin."""
    minx, miny, maxx, maxy = shape(geojson_poly).bounds
    return [minx - buffer_deg, miny - buffer_deg, maxx + buffer_deg, maxy + buffer_deg]


def fetch_viirs_raster(bbox, date_range, target_ds, map_key):
    """Fetches NASA FIRMS VIIRS thermal anomalies and rasterizes FRP onto the 10m Sentinel-2 grid."""
    h, w = target_ds["B04"].shape
    thermal_grid = np.zeros((h, w), dtype=np.float32)

    if not map_key or "PASTE_YOUR" in map_key:
        print("  [VIIRS] Skipped (no FIRMS_MAP_KEY provided).")
        return thermal_grid

    start_str, end_str = date_range.split("/")
    cur_date = datetime.strptime(start_str, "%Y-%m-%d")
    end_date = datetime.strptime(end_str, "%Y-%m-%d")
    area_str = f"{bbox[0]:.4f},{bbox[1]:.4f},{bbox[2]:.4f},{bbox[3]:.4f}"

    source = "VIIRS_SNPP_SP" if (datetime.now() - end_date).days > 90 else "VIIRS_SNPP_NRT"

    dfs = []
    while cur_date <= end_date:
        days = min(5, (end_date - cur_date).days + 1)
        date_param = cur_date.strftime("%Y-%m-%d")
        url = f"https://firms.modaps.eosdis.nasa.gov/api/area/csv/{map_key}/{source}/{area_str}/{days}/{date_param}"
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=20) as resp:
                df = pd.read_csv(resp)
                if not df.empty and "latitude" in df.columns:
                    dfs.append(df)
        except urllib.error.HTTPError as e:
            err_msg = e.read().decode("utf-8", errors="ignore").strip()
            print(f"  [VIIRS] HTTP {e.code} on {date_param}: {err_msg}")
        except Exception as e:
            print(f"  [VIIRS] Warning on chunk {date_param}: {e}")
        cur_date += timedelta(days=5)

    if not dfs:
        print(f"  [{date_range}] VIIRS thermal hotspots found: 0")
        return thermal_grid

    all_hotspots = pd.concat(dfs, ignore_index=True)
    print(f"  [{date_range}] VIIRS thermal hotspots found: {len(all_hotspots)}")

    transformer = Transformer.from_crs("EPSG:4326", target_ds.odc.crs, always_xy=True)
    xs, ys = transformer.transform(all_hotspots["longitude"].values, all_hotspots["latitude"].values)
    inv_affine = ~target_ds.odc.affine

    for x, y, frp in zip(xs, ys, all_hotspots["frp"].values):
        col, row = inv_affine * (x, y)
        r, c = int(round(row)), int(round(col))
        if 0 <= r < h and 0 <= c < w:
            val = np.clip(float(frp) / 50.0, 0.1, 1.0)
            r0, r1 = max(0, r - 2), min(h, r + 3)
            c0, c1 = max(0, c - 2), min(w, c + 3)
            thermal_grid[r0:r1, c0:c1] = np.maximum(thermal_grid[r0:r1, c0:c1], val)

    return thermal_grid


def stream_cloud_cube(catalog, bbox, date_range):
    """Streams and co-registers Sentinel-2 (Optical + NDVI + NDBI), Sentinel-1 RTC SAR, and VIIRS at 10m."""
    s2_items = list(catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=bbox,
        datetime=date_range,
        query={"eo:cloud_cover": {"lt": 35}}
    ).items())
    print(f"  [{date_range}] Sentinel-2 scenes found: {len(s2_items)}")

    s2 = load(
        s2_items,
        bands=["B02", "B03", "B04", "B08", "B11"],
        bbox=bbox,
        resolution=10,
        groupby="solar_day",
        chunks={}
    ).median(dim="time").compute()

    nir = s2["B08"].values.astype(np.float32)
    red = s2["B04"].values.astype(np.float32)
    swir = s2["B11"].values.astype(np.float32)

    ndvi = (nir - red) / (nir + red + 1e-6)
    ndbi = (swir - nir) / (swir + nir + 1e-6)

    s1_items = list(catalog.search(
        collections=["sentinel-1-rtc"],
        bbox=bbox,
        datetime=date_range
    ).items())
    print(f"  [{date_range}] Sentinel-1 RTC SAR scenes found: {len(s1_items)}")

    s1 = load(
        s1_items,
        bands=["vv", "vh"],
        like=s2,
        groupby="solar_day",
        chunks={}
    ).median(dim="time").compute()

    viirs = fetch_viirs_raster(bbox, date_range, s2, FIRMS_MAP_KEY)

    rgb_nir = np.stack([
        np.clip(s2["B04"].values / 3000.0, 0, 1),  # Channel 0: Red
        np.clip(s2["B03"].values / 3000.0, 0, 1),  # Channel 1: Green
        np.clip(s2["B02"].values / 3000.0, 0, 1),  # Channel 2: Blue
        np.clip(s2["B08"].values / 3000.0, 0, 1),  # Channel 3: Near-Infrared (NIR)
    ], axis=0).astype(np.float32)

    vv = np.clip(s1["vv"].values / 0.3, 0, 1).astype(np.float32)
    vh = np.clip(s1["vh"].values / 0.1, 0, 1).astype(np.float32)

    # Stack 9 co-registered channels: [R, G, B, NIR, NDVI, NDBI, SAR_VV, SAR_VH, VIIRS_FRP]
    cube = np.concatenate([
        rgb_nir,
        ndvi[None, ...],
        ndbi[None, ...],
        vv[None, ...],
        vh[None, ...],
        viirs[None, ...]
    ], axis=0)
    return np.nan_to_num(cube, nan=0.0)


def slice_into_patches(cube_t1, cube_t2, out_dir, patch_size=256):
    """Slices aligned T1 and T2 tensors into non-overlapping 256x256x9 patches for PyTorch."""
    os.makedirs(out_dir, exist_ok=True)
    _, h, w = cube_t1.shape
    idx = 0
    for y in range(0, h - patch_size + 1, patch_size):
        for x in range(0, w - patch_size + 1, patch_size):
            np.save(os.path.join(out_dir, f"patch_{idx:03d}_T1.npy"), cube_t1[:, y:y + patch_size, x:x + patch_size])
            np.save(os.path.join(out_dir, f"patch_{idx:03d}_T2.npy"), cube_t2[:, y:y + patch_size, x:x + patch_size])
            idx += 1
    return idx


def save_single_map(data, title, cmap, vmin, vmax, filepath):
    """Saves an individual high-resolution diagnostic map with a clean colorbar."""
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(data, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=12)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    plt.savefig(filepath, dpi=180)
    plt.close(fig)


def export_visuals(c1, c2, name, out_dir):
    """Exports Before/After RGB side-by-side + individual standalone sensor change maps."""
    # 1. Grouped Before & After RGB
    fig, ax = plt.subplots(1, 2, figsize=(14, 6))
    ax[0].imshow(np.transpose(c1[:3], (1, 2, 0)))
    ax[0].set_title(f"{name} - T1 (Before)")
    ax[1].imshow(np.transpose(c2[:3], (1, 2, 0)))
    ax[1].set_title(f"{name} - T2 (After)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"1_before_after_{name}.png"), dpi=180)
    plt.close(fig)

    # 2. Standalone ΔNDVI
    save_single_map(
        c2[4] - c1[4],
        f"{name} - ΔNDVI (Red = Vegetation Loss)",
        cmap="RdYlGn", vmin=-0.5, vmax=0.5,
        filepath=os.path.join(out_dir, f"2_ndvi_loss_{name}.png")
    )

    # 3. Standalone ΔSAR VV
    save_single_map(
        c2[6] - c1[6],
        f"{name} - ΔSAR VV (Red = New Metal / Structures)",
        cmap="bwr", vmin=-0.4, vmax=0.4,
        filepath=os.path.join(out_dir, f"3_sar_vv_{name}.png")
    )

    # 4. Standalone ΔNDBI
    save_single_map(
        c2[5] - c1[5],
        f"{name} - ΔNDBI (Red = Built-up / Bare Soil)",
        cmap="coolwarm", vmin=-0.4, vmax=0.4,
        filepath=os.path.join(out_dir, f"4_ndbi_builtup_{name}.png")
    )

    # 5. Standalone VIIRS Thermal FRP
    save_single_map(
        c2[8],
        f"{name} - VIIRS Thermal FRP (T2)",
        cmap="hot", vmin=0, vmax=1,
        filepath=os.path.join(out_dir, f"5_viirs_thermal_{name}.png")
    )


if __name__ == "__main__":
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace,
    )

    for name, cfg in AOIS.items():
        print(f"\nProcessing AOI: {name}...")
        bbox = get_bbox(cfg["polygon"], buffer_deg=0.005)
        c1 = stream_cloud_cube(catalog, bbox, cfg["t1"])
        c2 = stream_cloud_cube(catalog, bbox, cfg["t2"])

        out_dir = os.path.join(OUT_ROOT, name)
        patch_count = slice_into_patches(c1, c2, out_dir=out_dir, patch_size=256)
        export_visuals(c1, c2, name, out_dir)

        print(f"  -> Completed {name}: {patch_count} paired .npy cubes (9x256x256) + 5 standalone PNG maps saved in '{out_dir}/'")