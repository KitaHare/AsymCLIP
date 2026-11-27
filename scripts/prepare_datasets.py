"""Generate unified `meta_{dataset}.json` index files for MVTec AD, MPDD, BTAD, and VisA.

Usage examples:
  python scripts/prepare_datasets.py --dataset mvtec --dataset-dir data/mvtec_ad --out-root data
  python scripts/prepare_datasets.py --dataset mpdd  --dataset-dir data/mpdd     --out-root data
  python scripts/prepare_datasets.py --dataset btad  --dataset-dir data/btad     --out-root data
  python scripts/prepare_datasets.py --dataset visa  --dataset-dir data/visa     --out-root data
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def _rel(path: Path, base: Path) -> str:
    return path.resolve().relative_to(base.resolve()).as_posix()


def _find_mask(gt_dir: Path, img_path: Path) -> Path | None:
    stem = img_path.stem
    for cand in (
        gt_dir / f"{stem}_mask.png",
        gt_dir / f"{stem}.png",
        gt_dir / f"{stem}.bmp",
        gt_dir / f"{stem}_mask.bmp",
    ):
        if cand.exists():
            return cand
    matches = sorted(gt_dir.glob(f"{stem}*"))
    return matches[0] if matches else None


def index_mvtec_or_mpdd(dataset_dir: Path, out_root: Path) -> dict[str, list[dict]]:
    test_split: dict[str, list[dict]] = {}
    for cls_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        test_dir = cls_dir / "test"
        if not test_dir.is_dir():
            continue
        rows = []
        for sub in sorted(p for p in test_dir.iterdir() if p.is_dir()):
            is_anom = 0 if sub.name.lower() == "good" else 1
            gt_sub = cls_dir / "ground_truth" / sub.name
            for img in sorted(p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS):
                mp = _find_mask(gt_sub, img) if is_anom else None
                rows.append(
                    {
                        "img_path": _rel(img, out_root),
                        "mask_path": _rel(mp, out_root) if mp is not None else "",
                        "cls_name": cls_dir.name,
                        "specie_name": sub.name,
                        "anomaly": is_anom,
                    }
                )
        if rows:
            test_split[cls_dir.name] = rows
    return test_split


def index_btad(dataset_dir: Path, out_root: Path) -> dict[str, list[dict]]:
    test_split: dict[str, list[dict]] = {}
    for cls_dir in sorted(p for p in dataset_dir.iterdir() if p.is_dir()):
        test_dir = cls_dir / "test"
        if not test_dir.is_dir():
            continue
        rows = []
        for sub in sorted(p for p in test_dir.iterdir() if p.is_dir()):
            is_anom = 0 if sub.name.lower() in ("ok", "good") else 1
            gt_sub = cls_dir / "ground_truth" / sub.name
            for img in sorted(p for p in sub.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS):
                mp = _find_mask(gt_sub, img) if is_anom else None
                rows.append(
                    {
                        "img_path": _rel(img, out_root),
                        "mask_path": _rel(mp, out_root) if mp is not None else "",
                        "cls_name": cls_dir.name,
                        "specie_name": sub.name,
                        "anomaly": is_anom,
                    }
                )
        if rows:
            test_split[cls_dir.name] = rows
    return test_split


def index_visa(dataset_dir: Path, out_root: Path) -> dict[str, list[dict]]:
    csv_path = dataset_dir / "split_csv" / "1cls.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Expected VisA official split CSV at {csv_path}")
    test_split: dict[str, list[dict]] = {}
    with csv_path.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["split"].strip().lower() != "test":
                continue
            cls = row["object"].strip()
            is_anom = 0 if row["label"].strip().lower() == "normal" else 1
            img = dataset_dir / row["image"].strip()
            mp_str = row.get("mask", "").strip()
            mp = (dataset_dir / mp_str) if (is_anom and mp_str) else None
            test_split.setdefault(cls, []).append(
                {
                    "img_path": _rel(img, out_root),
                    "mask_path": _rel(mp, out_root) if (mp is not None and mp.exists()) else "",
                    "cls_name": cls,
                    "specie_name": row["label"].strip(),
                    "anomaly": is_anom,
                }
            )
    return dict(sorted(test_split.items()))


def main() -> None:
    p = argparse.ArgumentParser(description="Build unified meta_{dataset}.json for ZSAD datasets")
    p.add_argument("--dataset", choices=("mvtec", "mpdd", "btad", "visa"), required=True)
    p.add_argument("--dataset-dir", type=Path, required=True, help="Unpacked dataset directory")
    p.add_argument("--out-root", type=Path, default=None, help="Directory to write meta_{dataset}.json (default: parent of dataset-dir)")
    args = p.parse_args()

    out_root = args.out_root.resolve() if args.out_root is not None else args.dataset_dir.resolve().parent
    if args.dataset in ("mvtec", "mpdd"):
        test_split = index_mvtec_or_mpdd(args.dataset_dir, out_root)
    elif args.dataset == "btad":
        test_split = index_btad(args.dataset_dir, out_root)
    else:
        test_split = index_visa(args.dataset_dir, out_root)

    if not test_split:
        raise RuntimeError(f"No classes found under {args.dataset_dir}")

    meta_path = out_root / f"meta_{args.dataset}.json"
    meta_path.write_text(json.dumps({"test": test_split}, indent=2) + "\n", encoding="utf-8")
    n_imgs = sum(len(v) for v in test_split.values())
    n_anom = sum(sum(r["anomaly"] for r in v) for v in test_split.values())
    print(f"[OK] Wrote {meta_path}: {len(test_split)} classes, {n_imgs} images ({n_anom} anomalous)")


if __name__ == "__main__":
    main()
