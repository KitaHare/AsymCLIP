"""Preprocessing, Pure-Stdlib CLIP BPE Tokenizer, and Industrial Dataset Loaders (VisA / MVTec AD / MPDD / BTAD)."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image

SIDE = 518
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(3, 1, 1)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(3, 1, 1)

MVTEC_TEX_CLASSES = {"carpet", "grid", "leather", "tile", "wood"}
VISA_ALL_CLASSES = (
    "candle", "capsules", "cashew", "chewinggum", "fryum",
    "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
)

# Exact AA-CLIP / CLIP-ZSAD prompt templates (6 normal + 10 abnormal)
NORMAL_TEMPLATES = (
    "{cls}.",
    "a photo of {cls}.",
    "a {cls}.",
    "a photo of a {cls}.",
    "the {cls}.",
    "a photo of the {cls}.",
)
ABNORMAL_TEMPLATES = (
    "a damaged {cls}.",
    "a photo of a damaged {cls}.",
    "a broken {cls}.",
    "a photo of a broken {cls}.",
    "a {cls} with flaw.",
    "a photo of a {cls} with flaw.",
    "a {cls} with defect.",
    "a photo of a {cls} with defect.",
    "a {cls} with damage.",
    "a photo of a {cls} with damage.",
)

# Exact AA-CLIP / CLIP-ZSAD class descriptions for VisA & MVTec AD (bit-exact reproducible prompts)
VISA_CLASS_NAMES = {
    "candle": "candle",
    "capsules": "capsules",
    "cashew": "cashew nut",
    "chewinggum": "chewing gum",
    "fryum": "wheel-shaped fryum snack",
    "macaroni1": "orange macaroni",
    "macaroni2": "scattered yellow macaroni",
    "pcb1": "dual ultrasonic distance sensor pcb module",
    "pcb2": "integrated circuits board",
    "pcb3": "infrared sensor pcb module",
    "pcb4": "battery charging pcb module",
    "pipe_fryum": "pipe-shaped fryum",
}
MVTEC_CLASS_NAMES = {
    "bottle": "dark bottle",
    "cable": "top view of three cables",
    "capsule": "black and orange capsule",
    "carpet": "gray carpet",
    "grid": "metal or plastic mesh",
    "hazelnut": "single brown hazelnut",
    "leather": "brown leather",
    "metal_nut": "metal nut which has four notched edges",
    "pill": "oval white pill with small red speckles and the letters 'FF' engraved",
    "screw": "screw",
    "tile": "speckled tile surface",
    "toothbrush": "toothbrush head",
    "transistor": "a three-legged transistor placed vertically",
    "wood": "wood surface",
    "zipper": "a black zipper",
}
BTAD_CLASS_NAMES = {
    "01": "industrial object",
    "02": "industrial surface",
    "03": "industrial part",
}


def default_bpe_path() -> Path:
    return Path(__file__).resolve().parents[1] / "assets" / "bpe_simple_vocab_16e6.txt.gz"


def preprocess_np(image: Image.Image, side: int = SIDE) -> np.ndarray:
    """Exact CLIP ViT-L/14@518 bicubic RGB preprocessing -> `[3, side, side]` FP32."""
    rgb = image.convert("RGB")
    if rgb.size != (side, side):
        rgb = rgb.resize((side, side), Image.Resampling.BICUBIC)
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return (np.transpose(arr, (2, 0, 1)) - MEAN) / STD


def load_mask_bin(
    mask_path: Path | None,
    anomaly: int,
    size: int = SIDE,
    interp=Image.Resampling.BILINEAR,
    source_threshold: int = 0,
) -> np.ndarray:
    """Unified mask loader: binarize native mask (>source_threshold), resize, threshold > 0.5."""
    if (not anomaly) or (mask_path is None) or (not mask_path.exists()):
        return np.zeros((size, size), dtype=bool)
    with Image.open(mask_path) as im:
        arr = np.asarray(im.convert("L"))
        m = Image.fromarray((arr > source_threshold).astype("uint8") * 255)
        return np.asarray(m.resize((size, size), interp)) > 127


def build_clip_tokenizer(bpe_path: str | Path | None = None):
    """Pure-stdlib OpenAI CLIP BPE tokenizer (bit-exact match with OpenAI clip.tokenize)."""
    bp = Path(bpe_path) if bpe_path is not None else default_bpe_path()
    if not bp.exists():
        raise FileNotFoundError(f"Missing CLIP BPE vocabulary file: {bp}")

    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    byte_encoder = dict(zip(bs, [chr(x) for x in cs]))
    merges = gzip.open(bp).read().decode("utf-8").split("\n")[1 : 49152 - 256 - 2 + 1]
    merges = [tuple(m.split()) for m in merges]
    vocab = list(byte_encoder.values()) + [v + "</w>" for v in byte_encoder.values()]
    for m in merges:
        vocab.append("".join(m))
    vocab.extend(["<|startoftext|>", "<|endoftext|>"])
    encoder = dict(zip(vocab, range(len(vocab))))
    bpe_ranks = dict(zip(merges, range(len(merges))))
    pat = re.compile(r"""<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[a-zA-Z]+|[0-9]|[^\s\w]+""", re.IGNORECASE)
    cache: dict[str, str] = {}

    def bpe(token: str) -> str:
        if token in cache:
            return cache[token]
        word = tuple(token[:-1]) + (token[-1] + "</w>",)
        pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
        if not pairs:
            cache[token] = token + "</w>"
            return cache[token]
        while True:
            bigram = min(pairs, key=lambda p: bpe_ranks.get(p, float("inf")))
            if bigram not in bpe_ranks:
                break
            first, second = bigram
            new_word = []
            i = 0
            while i < len(word):
                try:
                    j = word.index(first, i)
                    new_word.extend(word[i:j])
                    i = j
                except ValueError:
                    new_word.extend(word[i:])
                    break
                if i < len(word) - 1 and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            if len(word) == 1:
                break
            pairs = {(word[i], word[i + 1]) for i in range(len(word) - 1)}
        out = " ".join(word)
        cache[token] = out
        return out

    def tokenize(text: str) -> list[int]:
        text = re.sub(r"\s+", " ", text.strip()).lower()
        bpe_tokens = []
        for tok in re.findall(pat, text):
            tok_enc = "".join(byte_encoder[b] for b in tok.encode("utf-8"))
            bpe_tokens.extend(encoder[t] for t in bpe(tok_enc).split(" "))
        ids = [encoder["<|startoftext|>"]] + bpe_tokens[:75] + [encoder["<|endoftext|>"]]
        return ids + [0] * (77 - len(ids))

    return tokenize


def tokenize_class_prompt(prompt_name: str, tokenize_fn=None) -> tuple[np.ndarray, np.ndarray]:
    """Tokenize a single class name into `(normal_ids [6, 77], abnormal_ids [10, 77])`."""
    fn = tokenize_fn or build_clip_tokenizer()
    norm_ids = np.asarray([fn(t.format(cls=prompt_name)) for t in NORMAL_TEMPLATES], dtype=np.int32)
    anom_ids = np.asarray([fn(t.format(cls=prompt_name)) for t in ABNORMAL_TEMPLATES], dtype=np.int32)
    return norm_ids, anom_ids


def prompt_name_for_class(dataset: str, cls_name: str) -> str:
    ds = dataset.lower()
    if ds == "mvtec":
        return MVTEC_CLASS_NAMES.get(cls_name, cls_name.replace("_", " "))
    if ds == "visa":
        return VISA_CLASS_NAMES.get(cls_name, cls_name.replace("_", " "))
    if ds == "btad":
        return BTAD_CLASS_NAMES.get(cls_name, cls_name.replace("_", " "))
    return cls_name.replace("_", " ")


def load_eval_dataset(
    dataset: str,
    data_root: str | Path,
    bpe_path: str | Path | None = None,
    classes: list[str] | None = None,
) -> tuple[dict[str, list[dict]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Load test split metadata (`meta_{dataset}.json`) and CLIP prompt tokens."""
    root = Path(data_root)
    ds = dataset.lower()
    meta_path = root / f"meta_{ds}.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {meta_path}. Run `python scripts/prepare_datasets.py` first."
        )
    raw = json.loads(meta_path.read_text(encoding="utf-8"))["test"]
    rows_by_cls: dict[str, list[dict]] = {}
    for cls, rows in sorted(raw.items()):
        if classes is not None and cls not in classes:
            continue
        rows_by_cls[cls] = [
            {
                "img_path": root / r["img_path"],
                "mask_path": (root / r["mask_path"]) if r["anomaly"] and r.get("mask_path") else None,
                "anomaly": int(r["anomaly"]),
            }
            for r in rows
        ]
    tok_fn = build_clip_tokenizer(bpe_path)
    tok_map = {c: tokenize_class_prompt(prompt_name_for_class(ds, c), tok_fn) for c in rows_by_cls}
    return rows_by_cls, tok_map


def load_visa_train_rows(
    visa_root: str | Path,
    split_csv: str | Path | None = None,
    classes: list[str] | None = None,
) -> tuple[dict[str, list[dict]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Load standard VisA 1-cls `test` split (2,162 images across 12 classes, AA-CLIP / VCP-CLIP source protocol).

    Accepts either `meta_visa.json` (generated by `scripts/prepare_datasets.py`) or official VisA
    `split_csv/1cls.csv` directly under `visa_root`.
    """
    root = Path(visa_root)
    rows_by_cls: dict[str, list[dict]] = {}
    meta_p = root / "meta_visa.json"
    if split_csv is None and meta_p.exists():
        raw = json.loads(meta_p.read_text(encoding="utf-8"))["test"]
        for cls, rows in sorted(raw.items()):
            if classes is not None and cls not in classes:
                continue
            rows_by_cls[cls] = [
                {
                    "img_path": root / r["img_path"],
                    "mask_path": (root / r["mask_path"]) if r["anomaly"] and r.get("mask_path") else None,
                    "anomaly": int(r["anomaly"]),
                }
                for r in rows
            ]
    else:
        csv_path = Path(split_csv) if split_csv is not None else (root / "split_csv" / "1cls.csv")
        if not csv_path.exists():
            raise FileNotFoundError(f"VisA split CSV not found: {csv_path} (and no {meta_p})")
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                if row["split"].strip().lower() != "test":
                    continue
                cls = row["object"].strip()
                if classes is not None and cls not in classes:
                    continue
                is_anom = 0 if row["label"].strip().lower() == "normal" else 1
                mp = row.get("mask", "").strip()
                rows_by_cls.setdefault(cls, []).append(
                    {
                        "img_path": root / row["image"].strip(),
                        "mask_path": (root / mp) if (is_anom and mp) else None,
                        "anomaly": is_anom,
                    }
                )
    tok_fn = build_clip_tokenizer()
    tok_map = {c: tokenize_class_prompt(prompt_name_for_class("visa", c), tok_fn) for c in sorted(rows_by_cls)}
    return dict(sorted(rows_by_cls.items())), tok_map
