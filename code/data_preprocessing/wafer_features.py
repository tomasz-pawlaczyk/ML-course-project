"""
Extracts 61 numeric features from every cleaned WM-811K wafer map: defect density in 13 regions,
Radon transform profiles and geometry of the largest defect cluster.
The features are added as new columns to both cleaned dataset files.

author: Tomasz Pawlaczyk
"""

import os
import sys
import time
import warnings
from pathlib import Path

# silences joblib's warning about counting CPU cores on Windows
os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy import interpolate
from skimage import measure
from skimage.transform import radon


PROJECT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_DIR / "data" / "WM-811k Wafermap"
LABELED_FILE = DATA_DIR / "LSWMD_labeled.pkl"
PATTERNS_FILE = DATA_DIR / "LSWMD_patterns.pkl"
OUTPUT_DIR = Path(__file__).resolve().parent / "output"

N_RADON_POINTS = 20
N_PROGRESS_STEPS = 50
REQUIRED_COLUMNS = ["origIndex", "lotName", "fold", "failureType", "isPattern", "waferMap"]
CLASSES = ["Center", "Donut", "Edge-Loc", "Edge-Ring", "Loc",
           "Random", "Scratch", "Near-full", "none"]

DENSITY_COLS = (["dens_top", "dens_bottom", "dens_left", "dens_right"]
                + [f"dens_inner_r{r}c{c}" for r in range(1, 4) for c in range(1, 4)])
RADON_COLS = ([f"radon_mean_{i:02d}" for i in range(1, N_RADON_POINTS + 1)]
              + [f"radon_std_{i:02d}" for i in range(1, N_RADON_POINTS + 1)])
GEOM_COLS = ["geom_area", "geom_perimeter", "geom_major_axis",
             "geom_minor_axis", "geom_eccentricity", "geom_solidity"]
EXTRA_COLS = ["extra_centroid_dist", "extra_region_density"]

FEATURES_59 = DENSITY_COLS + RADON_COLS + GEOM_COLS
FEATURES_61 = FEATURES_59 + EXTRA_COLS
FEATURE_GROUPS = {"density": DENSITY_COLS, "radon": RADON_COLS,
                  "geometry": GEOM_COLS, "extra": EXTRA_COLS}
FEATURE_PREFIXES = ("dens_", "radon_", "geom_", "extra_")


# ----------------------------------------------------------------------------- features

def defect_share(region):
    dies = np.count_nonzero(region)
    return np.count_nonzero(region == 2) / dies if dies else 0.0


def density_features(wafer):
    rows, cols = wafer.shape
    # 5x5 grid that scales with the map, so every wafer gets the same 13 regions
    r = np.linspace(0, rows, 6).round().astype(int)
    c = np.linspace(0, cols, 6).round().astype(int)

    outer = [wafer[:r[1], :], wafer[r[4]:, :], wafer[:, :c[1]], wafer[:, c[4]:]]
    inner = [wafer[r[i]:r[i + 1], c[j]:c[j + 1]] for i in range(1, 4) for j in range(1, 4)]
    return [defect_share(region) for region in outer + inner]


def resample(profile, n_points=N_RADON_POINTS):
    spline = interpolate.interp1d(np.arange(profile.size), profile, kind="cubic")
    return spline(np.linspace(0, profile.size - 1, n_points))


def radon_features(wafer):
    defects = (wafer == 2).astype(np.float64)
    size = max(wafer.shape)
    angles = np.linspace(0.0, 180.0, size, endpoint=False)
    sinogram = radon(defects, theta=angles, circle=False)

    # radon pads the map up to its diagonal, so keep only the rays that can cross the wafer
    center, half = sinogram.shape[0] // 2, int(np.ceil(size / 2))
    sinogram = sinogram[max(center - half, 0):center + half + 1]

    # line sums grow with the wafer size, dividing by the longer side keeps them comparable
    mean_profile = resample(sinogram.mean(axis=1)) / size
    std_profile = resample(sinogram.std(axis=1)) / size
    # cubic interpolation can dip slightly below zero next to a sharp drop
    return list(np.clip(mean_profile, 0, None)) + list(np.clip(std_profile, 0, None))


def geometry_features(wafer):
    rows, cols = wafer.shape
    labels = measure.label(wafer == 2, connectivity=1)
    n_regions = labels.max()
    if n_regions == 0:
        return [0.0] * (len(GEOM_COLS) + len(EXTRA_COLS))

    largest = max(measure.regionprops(labels), key=lambda region: region.area)
    diagonal = np.hypot(rows, cols)
    try:
        solidity = largest.solidity
    except Exception:  # convex hull can't be built for a few dies lying on one line
        solidity = 1.0

    cy, cx = largest.centroid
    centroid_dist = np.hypot(cy - (rows - 1) / 2, cx - (cols - 1) / 2) / (diagonal / 2)
    region_density = n_regions / np.count_nonzero(wafer)

    return [largest.area / (rows * cols),
            largest.perimeter / diagonal,
            largest.axis_major_length / diagonal,
            largest.axis_minor_length / diagonal,
            largest.eccentricity,
            solidity,
            centroid_dist,
            region_density]


def extract_features(wafer):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = density_features(wafer) + radon_features(wafer) + geometry_features(wafer)
    return np.asarray(values, dtype=np.float32)


# ----------------------------------------------------------------------------- pipeline

def load_and_check():
    print("Checking input files")
    for path in (LABELED_FILE, PATTERNS_FILE):
        if not path.exists():
            sys.exit(f"  [missing] {path}")
        print(f"  [found]   {path.name}")

    print("Loading data (this takes a moment)...")
    labeled = pd.read_pickle(LABELED_FILE)
    n_patterns = len(pd.read_pickle(PATTERNS_FILE))

    missing = [col for col in REQUIRED_COLUMNS if col not in labeled.columns]
    if missing:
        sys.exit(f"  [error] missing columns: {missing}")
    print(f"  [ok] required columns present: {', '.join(REQUIRED_COLUMNS)}")

    if int(labeled["isPattern"].sum()) != n_patterns:
        sys.exit("  [error] the two files are out of sync, rerun the cleaning step first")
    print(f"  [ok] {len(labeled):,} labeled wafers, {n_patterns:,} of them with a defect pattern")

    bad_maps = labeled["waferMap"].apply(lambda wafer: wafer.max() > 2).sum()
    if bad_maps:
        sys.exit(f"  [error] {bad_maps} maps contain values outside 0/1/2")
    print("  [ok] all maps contain only 0 (empty), 1 (good die), 2 (defective die)")

    old_features = [col for col in labeled.columns if col.startswith(FEATURE_PREFIXES)]
    if old_features:
        print(f"  [info] {len(old_features)} existing feature columns will be replaced")
        labeled = labeled.drop(columns=old_features)
    return labeled, n_patterns


def compute_features(maps):
    test = extract_features(maps[0])
    if test.shape != (len(FEATURES_61),) or not np.isfinite(test).all():
        sys.exit("  [error] feature extraction failed on the first map")

    start = time.time()
    for wafer in maps[:50]:
        extract_features(wafer)
    per_map = (time.time() - start) / 50
    n_cores = os.cpu_count() or 1
    print(f"  [ok] test run passed, {per_map * 1000:.1f} ms per map, {n_cores} CPU cores, "
          f"expected time ~{per_map * len(maps) / n_cores / 60:.0f}-"
          f"{per_map * len(maps) / max(n_cores // 2, 1) / 60:.0f} min")

    print("\nExtracting features")
    results = []
    start = time.time()
    # chunks only exist to print progress, the workers stay alive between them
    with Parallel(n_jobs=-1, batch_size=64) as parallel:
        for chunk in np.array_split(np.arange(len(maps)), N_PROGRESS_STEPS):
            results += parallel(delayed(extract_features)(maps[i]) for i in chunk)
            done = len(results)
            elapsed = time.time() - start
            left = elapsed / done * (len(maps) - done)
            print(f"  {done / len(maps):6.1%}  {done:>7,} / {len(maps):,} maps   "
                  f"elapsed {elapsed / 60:4.1f} min   left ~{left / 60:4.1f} min", flush=True)
    return np.vstack(results)


def summarize(labeled):
    features = labeled[FEATURES_61]
    n_bad = int((~np.isfinite(features.to_numpy())).sum())
    if n_bad:
        sys.exit(f"  [error] {n_bad} NaN or infinite feature values")
    print("\nChecking results")
    print("  [ok] no NaN or infinite values")

    near_constant = features.columns[features.std() < 1e-4].tolist()
    if near_constant:
        print(f"  [warning] {len(near_constant)} features are almost constant: {near_constant}")
    else:
        print("  [ok] no constant features, every column carries information")
    print(f"  [info] wafers without any defective die: {int((labeled['extra_region_density'] == 0).sum()):,}")

    edge_cols = ["dens_top", "dens_bottom", "dens_left", "dens_right"]
    sanity = pd.DataFrame({
        "center_density": labeled["dens_inner_r2c2"],
        "edge_density": labeled[edge_cols].mean(axis=1),
        "eccentricity": labeled["geom_eccentricity"],
        "solidity": labeled["geom_solidity"],
        "centroid_dist": labeled["extra_centroid_dist"],
        "failureType": labeled["failureType"],
    }).groupby("failureType").mean().reindex(CLASSES)
    print("\n  Mean values per class (Center should peak in the middle, Edge-Ring at the edges):")
    print(sanity.round(3).to_string().replace("\n", "\n  "))

    OUTPUT_DIR.mkdir(exist_ok=True)
    labeled.groupby("failureType")[FEATURES_61].mean().reindex(CLASSES).to_csv(
        OUTPUT_DIR / "feature_means_by_class.csv")


def save_figures(labeled):
    means = labeled.groupby("failureType")[FEATURES_61].mean()
    plots = [("density", DENSITY_COLS, "bar"),
             ("radon_mean", RADON_COLS[:N_RADON_POINTS], "line"),
             ("radon_std", RADON_COLS[N_RADON_POINTS:], "line")]

    for name, cols, kind in plots:
        fig, axes = plt.subplots(3, 3, figsize=(14, 10), sharey=True)
        for ax, cls in zip(axes.ravel(), CLASSES):
            values = means.loc[cls, cols].to_numpy()
            if kind == "bar":
                ax.bar(range(len(cols)), values)
                ax.set_xticks(range(len(cols)))
                ax.set_xticklabels([col.replace("dens_", "").replace("inner_", "") for col in cols],
                                   rotation=90, fontsize=7)
            else:
                ax.plot(range(1, len(cols) + 1), values, marker="o", markersize=3)
            ax.set_title(cls)
        fig.suptitle(f"Mean {name} features per class")
        fig.tight_layout()
        fig.savefig(OUTPUT_DIR / f"features_{name}_by_class.png", dpi=120)
        plt.close(fig)


def save_atomic(df, path):
    # writing to a temp file first means an interrupted run can't corrupt the data
    temp = path.with_suffix(".tmp")
    df.to_pickle(temp)
    temp.replace(path)


def main():
    start = time.time()
    labeled, n_patterns = load_and_check()

    maps = labeled["waferMap"].to_numpy()
    features = pd.DataFrame(compute_features(maps), columns=FEATURES_61, index=labeled.index)
    labeled = pd.concat([labeled, features], axis=1)

    summarize(labeled)
    save_figures(labeled)

    print("\nSaving")
    patterns = labeled[labeled["isPattern"]].reset_index(drop=True)
    if len(patterns) != n_patterns:
        sys.exit("  [error] number of defect wafers changed, nothing was saved")
    save_atomic(labeled, LABELED_FILE)
    save_atomic(patterns, PATTERNS_FILE)
    print(f"  [ok] {LABELED_FILE.name}: {len(labeled):,} wafers, {len(FEATURES_61)} features added")
    print(f"  [ok] {PATTERNS_FILE.name}: {len(patterns):,} wafers, {len(FEATURES_61)} features added")
    print(f"  [ok] figures and class means saved to {OUTPUT_DIR}")
    print(f"\nDone in {(time.time() - start) / 60:.1f} min")


if __name__ == "__main__":
    main()