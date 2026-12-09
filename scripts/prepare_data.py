"""Build a clean, balanced four-class training set at 260x260 for EfficientNetV2B2."""

import csv
import random
import re
import shutil
from pathlib import Path
from PIL import Image, ImageFilter

SEED = 42
IMG_SIZE = (260, 260)
TARGET_PER_CLASS = 460
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train, val, test
PROCESSED_DIR = Path("data/processed")
VALID_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def base_group_key(path: Path) -> str:
    """Keep video events and Roboflow source-image variants in one split."""
    stem = re.sub(r"\.rf\.[0-9a-fA-F]+$", "", path.stem)
    stem = re.sub(r"_frame_\d+$", "", stem)
    for parent in path.parents:
        if re.fullmatch(r"video_\d+", parent.name):
            return f"crosswalk:{parent.name}"
        if parent.name.lower() in {"train", "valid", "test"}:
            return f"{parent.parent.name}:{stem}"
    return f"{path.parent.name}:{stem}"


def load_clean_rgb(path: Path, denoise: bool = False, crop_box: tuple | None = None) -> Image.Image:
    with Image.open(path) as im:
        im = im.convert("RGB")
        if denoise:
            im = im.filter(ImageFilter.MedianFilter(size=3))
        if crop_box is not None:
            w, h = im.size
            x0, y0, x1, y1 = crop_box
            im = im.crop((int(w * x0), int(h * y0), int(w * x1), int(h * y1)))
        return im.resize(IMG_SIZE, Image.Resampling.LANCZOS)


def is_curated_web(path: Path) -> bool:
    return "curated" in path.parts and "web" in path.parts


def list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        return []
    return [p for p in sorted(folder.iterdir()) if p.is_file() and p.suffix.lower() in VALID_EXTS]


def collect_stop_violation() -> list[tuple[Path, bool, tuple | None]]:
    curated_root = Path("data/raw/stop_violation/curated")
    curated = [(p, False, None) for p in list_images(curated_root / "web" / "v2")]
    curated.extend((p, False, None) for p in list_images(curated_root / "web" / "v3"))

    items = []
    ss_root = Path("data/raw/stop_violation/roboflow_stopsign_v1")
    for csv_path in sorted(ss_root.rglob("_annotations.csv")):
        by_fn = {}
        with open(csv_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                by_fn.setdefault(r["filename"], []).append(r)
        is_train = csv_path.parent.name == "train"
        for fn, rows in by_fn.items():
            classes = {r["class"] for r in rows}
            if "stop-sign" not in classes or "stop-sign-fake" in classes:
                continue
            max_ratio = 0.0
            for r in rows:
                w, h = float(r["width"]), float(r["height"])
                bw = float(r["xmax"]) - float(r["xmin"])
                bh = float(r["ymax"]) - float(r["ymin"])
                max_ratio = max(max_ratio, (bw * bh) / max(w * h, 1.0))
            if 0.002 <= max_ratio <= 0.25:
                p = csv_path.parent / fn
                if p.exists():
                    items.append((p, is_train, None))

    sl_root = Path("data/raw/traffic_violations/roboflow_sri_lanka_road_safety_v3")
    for csv_path in sorted(sl_root.rglob("_annotations.csv")):
        by_fn = {}
        with open(csv_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                by_fn.setdefault(r["filename"], []).append(r)
        for fn, rows in by_fn.items():
            classes = {r["class"] for r in rows}
            if "stop" in classes and "red_light" not in classes and "green_light" not in classes:
                p = csv_path.parent / fn
                if p.exists():
                    items.append((p, False, None))

    random.shuffle(items)
    return curated + items[: max(0, TARGET_PER_CLASS - len(curated))]


def collect_red_light_violation() -> list[tuple[Path, bool, tuple | None]]:
    curated = []
    for folder in [
        Path("data/raw/red_light_violation/curated/manual"),
        Path("data/raw/red_light_violation/curated/web/v2"),
        Path("data/raw/red_light_violation/curated/web/v3"),
    ]:
        for p in list_images(folder):
            if p.name not in {"redlight_baku_dashcam.jpg", "redlight_stopline_camera.jpg"}:
                curated.append((p, False, None))

    items = []
    # 1. Explicit red-light-violation from roboflow_traffic_violations_v1
    tv_root = Path("data/raw/red_light_violation/roboflow_traffic_violations_v1")
    for csv_path in sorted(tv_root.rglob("_annotations.csv")):
        by_fn = {}
        with open(csv_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                by_fn.setdefault(r["filename"], []).append(r)
        for fn, rows in by_fn.items():
            classes = {r["class"] for r in rows}
            if "red-light-violation" in classes:
                p = csv_path.parent / fn
                if p.exists():
                    items.append((p, False, None))

    # 2. Street-level red_light + violation from sri_lanka
    sl_root = Path("data/raw/traffic_violations/roboflow_sri_lanka_road_safety_v3")
    for csv_path in sorted(sl_root.rglob("_annotations.csv")):
        by_fn = {}
        with open(csv_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                by_fn.setdefault(r["filename"], []).append(r)
        for fn, rows in by_fn.items():
            classes = {r["class"] for r in rows}
            if "red_light" in classes and "green_light" not in classes and "stop" not in classes:
                p = csv_path.parent / fn
                if p.exists():
                    items.append((p, False, None))

    # 3. High-confidence red_light + vehicle crossing stop_line from roboflow_traffic_intel_v1
    ti_root = Path("data/raw/red_light_violation/roboflow_traffic_intel_v1")
    ti_pool = []
    for csv_path in sorted(ti_root.rglob("_annotations.csv")):
        by_fn = {}
        with open(csv_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                by_fn.setdefault(r["filename"], []).append(r)
        for fn, rows in by_fn.items():
            classes = {r["class"] for r in rows}
            if "red_light" in classes and "green_light" not in classes and "yellow_light" not in classes and "stop_line" in classes:
                sl_ymin = min(float(b["ymin"]) for b in rows if b["class"] == "stop_line")
                vehs = [b for b in rows if b["class"] in ("car", "motobike")]
                if any(float(v["ymin"]) < sl_ymin and float(v["ymax"]) > sl_ymin - 35 for v in vehs):
                    p = csv_path.parent / fn
                    if p.exists():
                        ti_pool.append((p, False, None))

    random.shuffle(ti_pool)
    items.extend(ti_pool[:30])
    random.shuffle(items)
    return curated + items[: max(0, TARGET_PER_CLASS - len(curated))]


def collect_crosswalk_violation() -> list[tuple[Path, bool, tuple | None]]:
    curated_root = Path("data/raw/crosswalk_violation/curated")
    curated = [(p, False, None) for p in list_images(curated_root / "web" / "v2")]
    reviewed_v3 = {
        "cw_suv_zebra_pedestrians.jpg",
        "cw_two_cars_zebra_gdansk.jpg",
        "cw_dashcam_overtake_bulgaria.jpg",
        "paso_peatonal_1.jpg",
        "paso_peatonal_2.jpg",
        "paso_peatonal_3.jpg",
    }
    curated.extend(
        (p, False, None)
        for p in list_images(curated_root / "web" / "v3")
        if p.name in reviewed_v3
    )

    # Cap overhead Bangkok event frames so street-level scenes are strongly represented
    overhead = [(p, False, None) for p in sorted(Path("data/derived/crosswalk_event_frames").rglob("*.jpg"))]
    overhead.extend((p, False, None) for p in sorted((curated_root / "manual").glob("*.jpg")))
    random.shuffle(overhead)
    return curated + overhead[: min(260, max(0, TARGET_PER_CLASS - len(curated)))]


def collect_normal() -> list[tuple[Path, bool, tuple | None]]:
    curated_root = Path("data/raw/normal/curated")
    curated = [(p, False, None) for p in list_images(curated_root / "web" / "v2")]
    curated.extend((p, False, None) for p in list_images(curated_root / "web" / "v3"))

    items = []
    ne_dir = curated_root / "manual"
    if ne_dir.exists():
        red_waits = sorted(ne_dir.glob("normal_red_wait_*.jpg"))
        random.shuffle(red_waits)
        items.extend((p, False, None) for p in red_waits[:45])
        items.extend((p, False, None) for p in sorted(ne_dir.glob("normal_green_flow_*.jpg")))
        items.extend((p, False, None) for p in sorted(ne_dir.glob("normal_clear_crosswalk_*.jpg")))

    green_pool = []
    for root in [
        Path("data/raw/red_light_violation/roboflow_traffic_intel_v1"),
        Path("data/raw/traffic_violations/roboflow_sri_lanka_road_safety_v3"),
    ]:
        for csv_path in sorted(root.rglob("_annotations.csv")):
            by_fn = {}
            with open(csv_path, encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    by_fn.setdefault(r["filename"], []).append(r)
            for fn, rows in by_fn.items():
                classes = {r["class"] for r in rows}
                if "green_light" in classes and not (classes & {"red_light", "yellow_light", "violation", "stop"}):
                    p = csv_path.parent / fn
                    if p.exists():
                        green_pool.append((p, False, None))

    random.shuffle(green_pool)
    needed = max(0, TARGET_PER_CLASS - len(curated) - len(items))
    items.extend(green_pool[:needed])
    random.shuffle(items)
    return curated + items[: max(0, TARGET_PER_CLASS - len(curated))]


def split_without_leakage(items: list[tuple[Path, bool, tuple | None]]) -> dict[str, list[tuple[Path, bool, tuple | None]]]:
    groups: dict[str, list[tuple[Path, bool, tuple | None]]] = {}
    for it in items:
        groups.setdefault(base_group_key(it[0]), []).append(it)

    forced_train = [it for it in items if is_curated_web(it[0])]
    forced_keys = {base_group_key(it[0]) for it in forced_train}
    keys = [key for key in groups if key not in forced_keys]
    random.shuffle(keys)

    n = len(items)
    n_train = int(n * SPLIT_RATIOS[0])
    n_val = int(n * SPLIT_RATIOS[1])

    splits = {"train": list(forced_train), "val": [], "test": []}
    for k in keys:
        grp = groups[k]
        if len(splits["train"]) < n_train:
            splits["train"].extend(grp)
        elif len(splits["val"]) < n_val:
            splits["val"].extend(grp)
        else:
            splits["test"].extend(grp)
    return splits


def main() -> None:
    random.seed(SEED)
    datasets = {
        "stop_violation": collect_stop_violation(),
        "red_light_violation": collect_red_light_violation(),
        "crosswalk_violation": collect_crosswalk_violation(),
        "normal": collect_normal(),
    }

    if PROCESSED_DIR.exists():
        shutil.rmtree(PROCESSED_DIR)

    web_repeats = {
        "crosswalk_violation": 8,
        "red_light_violation": 8,
        "stop_violation": 8,
        "normal": 4,
    }

    total = 0
    for cls, items in datasets.items():
        splits = split_without_leakage(items)
        train_saved = 0
        for sp_name, sp_items in splits.items():
            out_dir = PROCESSED_DIR / sp_name / cls
            out_dir.mkdir(parents=True, exist_ok=True)
            for idx, (p, denoise, crop_box) in enumerate(sp_items):
                try:
                    im = load_clean_rgb(p, denoise=denoise, crop_box=crop_box)
                    copies = web_repeats[cls] if sp_name == "train" and is_curated_web(p) else 1
                    for r_idx in range(copies):
                        im.save(out_dir / f"{cls}_{idx:04d}_r{r_idx}.jpg", "JPEG", quality=93)
                        total += 1
                        if sp_name == "train":
                            train_saved += 1
                except Exception as exc:
                    print(f"[WARN] Failed {p}: {exc}")
        print(
            f"[OK] {cls:22s}: train_files={train_saved:3d} (unique={len(splits['train']):3d}), "
            f"val={len(splits['val']):3d}, test={len(splits['test']):3d}",
            flush=True,
        )

    print(f"\nDone! Total clean processed images: {total}", flush=True)


if __name__ == "__main__":
    main()
