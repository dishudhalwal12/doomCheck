"""DoomFilter V2 benchmark: ViT + FFT forensics scorer evaluation.

Generates pitch-deck-ready quantitative metrics (accuracy, precision, recall,
F1, ROC-AUC, confusion matrix, per-sample latency) for the exact
`deepfake_service.score_face_image` scorer used by `POST /analyze`.

Usage (from this `backend/` directory):

    python evaluate_benchmark.py
    python evaluate_benchmark.py --num-per-class 100
    python evaluate_benchmark.py --source local --local-data-dir ./eval_data
    python evaluate_benchmark.py --output-dir ./benchmark_results --threshold 0.5

Sources:
  * `hf` (default auto): streams `Hemg/deepfake-and-real-images` from the
    Hugging Face Hub (`label` 0=Fake, 1=Real) with reservoir sampling per
    class — no multi-gigabyte download.
  * `local`: images under `<local-data-dir>/real/` and `<local-data-dir>/fake/`.

Outputs (default `backend/benchmark_results/`):
  * `metrics_summary.json`
  * `confusion_matrix.png` (dark #0B0B0D theme, 300 DPI)
  * `roc_curve.png` (dark #0B0B0D theme, 300 DPI)

Positive class = FAKE (1). Local ViT inference needs the requirements in
`requirements.txt` (torch/transformers); set `HF_TOKEN` in `.env` instead to
score through the HF Inference API and keep local RAM minimal.
"""

from __future__ import annotations

import argparse
import io
import itertools
import json
import random
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".tif", ".tiff"}


# ---------------------------------------------------------------------------
# Sample loading
# ---------------------------------------------------------------------------

def _to_pil_image(value: Any) -> Any | None:
    """Best-effort conversion of dataset/local values to a PIL RGB image."""
    try:
        from PIL import Image
    except Exception:
        return None

    if value is None:
        return None
    if isinstance(value, Image.Image):
        return value.convert("RGB").copy()
    if isinstance(value, (bytes, bytearray)):
        try:
            with Image.open(io.BytesIO(bytes(value))) as image:
                return image.convert("RGB").copy()
        except Exception:
            return None
    if isinstance(value, dict):
        for key in ("bytes", "path", "image", "url"):
            if value.get(key) is not None:
                converted = _to_pil_image(value[key])
                if converted is not None:
                    return converted
        return None
    if isinstance(value, (str, Path)):
        raw = str(value)
        try:
            if raw.startswith(("http://", "https://")):
                request = urllib.request.Request(raw, headers={"User-Agent": "DoomFilter-Benchmark"})
                with urllib.request.urlopen(request, timeout=30) as response:
                    data = response.read()
                with Image.open(io.BytesIO(data)) as image:
                    return image.convert("RGB").copy()
            path = Path(raw).expanduser()
            if path.is_file():
                with Image.open(path) as image:
                    return image.convert("RGB").copy()
        except Exception:
            return None
    return None


def _evenly_spaced(items: list[Any], count: int) -> list[Any]:
    if len(items) <= count:
        return list(items)
    if count <= 1:
        return [items[len(items) // 2]]
    picked: list[Any] = []
    seen: set[int] = set()
    for i in range(count):
        index = round(i * (len(items) - 1) / (count - 1))
        if index not in seen:
            seen.add(index)
            picked.append(items[index])
    return picked


def load_local_samples(data_dir: Path, num_per_class: int) -> list[tuple[Any, int]]:
    """Load balanced samples from `<data_dir>/real/` and `<data_dir>/fake/`."""
    try:
        from PIL import Image
    except Exception as exc:  # pragma: no cover - exercised only without Pillow
        raise SystemExit("Pillow is required: pip install -r requirements.txt") from exc

    samples: list[tuple[Any, int]] = []
    for label, folder_name in ((0, "real"), (1, "fake")):
        folder = data_dir / folder_name
        if not folder.is_dir():
            raise SystemExit(f"Local eval folder not found: {folder}")
        files = sorted(
            path for path in folder.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not files:
            raise SystemExit(f"No images found under {folder}")
        for path in _evenly_spaced(files, num_per_class):
            try:
                with Image.open(path) as image:
                    samples.append((image.convert("RGB").copy(), label))
            except Exception as exc:
                print(f"warning: skipping unreadable image {path}: {exc}", file=sys.stderr)
    return samples


def _label_names_from_features(features: Any) -> list[str] | None:
    try:
        label_feature = features.get("label") if isinstance(features, dict) else None
        names = getattr(label_feature, "names", None)
        if names:
            return [str(name) for name in names]
    except Exception:
        pass
    return None


def _normalize_label(raw: Any, label_names: list[str] | None) -> int | None:
    """Map a dataset label to 0=real / 1=fake."""
    if isinstance(raw, bool):
        return 1 if raw else 0
    if isinstance(raw, int):
        if label_names and 0 <= raw < len(label_names):
            return _normalize_label(label_names[raw], None)
        # Conventional fallback when class names are unavailable.
        return 1 if raw == 1 else 0 if raw == 0 else None
    if isinstance(raw, float) and raw.is_integer():
        return _normalize_label(int(raw), label_names)
    if isinstance(raw, str):
        text = raw.strip().lower()
        if any(token in text for token in ("fake", "deepfake", "synthetic", "artificial", "generated", "spoof")):
            return 1
        if any(token in text for token in ("real", "authentic", "genuine", "original", "human")):
            return 0
    if isinstance(raw, dict):
        for key in ("label", "class", "category", "name"):
            if key in raw:
                return _normalize_label(raw[key], label_names)
    return None


def _open_streaming_dataset(dataset_name: str, split: str, skip: int = 0) -> Any:
    from datasets import load_dataset

    try:
        dataset = load_dataset(dataset_name, split=split, streaming=True)
    except Exception:
        dataset = load_dataset(dataset_name, streaming=True)
    if isinstance(dataset, dict):
        dataset = dataset.get(split) or dataset.get("train") or next(iter(dataset.values()))
    if skip and hasattr(dataset, "skip"):
        try:
            dataset = dataset.skip(skip)
        except Exception:
            pass
    return dataset


def _dataset_total_rows(dataset_name: str, split: str) -> int | None:
    try:
        url = f"https://datasets-server.huggingface.co/info?dataset={dataset_name}"
        with urllib.request.urlopen(url, timeout=15) as response:
            info = json.loads(response.read().decode("utf-8", "ignore"))
        configs = info.get("dataset_info") or {}
        for config in configs.values():
            splits = config.get("splits") or {}
            entry = splits.get(split) or next(iter(splits.values()), None)
            if entry and entry.get("num_examples"):
                return int(entry["num_examples"])
    except Exception:
        return None
    return None


def load_hf_samples(
    dataset_name: str,
    num_per_class: int,
    seed: int,
    max_scan: int,
    split: str = "train",
) -> list[tuple[Any, int]]:
    """Stream a balanced subset from Hugging Face with reservoir sampling."""
    try:
        import datasets  # noqa: F401  (availability check; used via _open_streaming_dataset)
    except Exception as exc:
        raise SystemExit(
            "The `datasets` package is required for HF streaming: "
            "pip install -r requirements.txt (or use --source local)."
        ) from exc

    print(f"Streaming {dataset_name} (reservoir sampling, no full download)...")
    iterable = _open_streaming_dataset(dataset_name, split)
    label_names = _label_names_from_features(getattr(iterable, "features", None))
    # Many image datasets are class-grouped in stream order (e.g. all Fake
    # rows first). Interleave the first half with a skipped-to-middle stream
    # so the reservoir sees both classes without scanning ~half the dataset.
    total_rows = _dataset_total_rows(dataset_name, split)
    row_groups: Any = iterable
    if total_rows and total_rows > 1000:
        try:
            second_half = _open_streaming_dataset(dataset_name, split, skip=total_rows // 2)
            row_groups = itertools.chain.from_iterable(itertools.zip_longest(iterable, second_half))
        except Exception:
            row_groups = iterable

    rng = random.Random(seed)
    reservoirs: dict[int, list[tuple[Any, int]]] = {0: [], 1: []}
    seen_counts: dict[int, int] = {0: 0, 1: 0}
    scanned = 0
    for row in row_groups:
        if scanned >= max_scan:
            break
        scanned += 1
        if not isinstance(row, dict):
            continue
        label: int | None = None
        for key in ("label", "labels", "class", "category"):
            if key in row:
                label = _normalize_label(row[key], label_names)
                break
        if label is None:
            continue
        image = None
        for key in ("image", "img", "picture", "photo", "file", "bytes", "path", "url"):
            if key in row and row[key] is not None:
                image = _to_pil_image(row[key])
                if image is not None:
                    break
        if image is None:
            continue
        seen_counts[label] += 1
        reservoir = reservoirs[label]
        if len(reservoir) < num_per_class:
            reservoir.append((image, label))
        else:
            replace_index = rng.randrange(seen_counts[label])
            if replace_index < num_per_class:
                reservoir[replace_index] = (image, label)
        if len(reservoirs[0]) >= num_per_class and len(reservoirs[1]) >= num_per_class:
            # Keep scanning a little is unnecessary; reservoir is already valid
            # only if we saw enough of each class - but early rows may be
            # class-grouped, so continue until max_scan or both reservoirs
            # have been exposed to a long tail. Break only near the scan cap
            # when both are full and at least 4x requested rows were seen.
            if scanned >= num_per_class * 4:
                break
    print(f"Scanned {scanned} streamed rows (real seen={seen_counts[0]}, fake seen={seen_counts[1]}).")
    samples = reservoirs[0] + reservoirs[1]
    rng.shuffle(samples)
    return samples


def load_samples(args: argparse.Namespace) -> tuple[list[tuple[Any, int]], str]:
    local_dir = Path(args.local_data_dir).expanduser()
    if args.source == "local":
        return load_local_samples(local_dir, args.num_per_class), f"local:{local_dir}"
    if args.source == "hf":
        return (
            load_hf_samples(args.dataset, args.num_per_class, args.seed, args.max_scan, args.split),
            f"hf:{args.dataset}",
        )
    # auto: prefer a populated local folder, else stream Hugging Face.
    if local_dir.is_dir():
        try:
            samples = load_local_samples(local_dir, args.num_per_class)
            if samples:
                return samples, f"local:{local_dir}"
        except SystemExit:
            pass
    return (
        load_hf_samples(args.dataset, args.num_per_class, args.seed, args.max_scan, args.split),
        f"hf:{args.dataset}",
    )


# ---------------------------------------------------------------------------
# Scoring + metrics + plots
# ---------------------------------------------------------------------------

def score_samples(samples: list[tuple[Any, int]]) -> tuple[list[int], list[float], list[float]]:
    import numpy as np
    from deepfake_service import score_face_image

    y_true: list[int] = []
    y_scores: list[float] = []
    latencies_ms: list[float] = []

    def score_one(image: Any) -> float:
        rgb = np.asarray(image.convert("RGB"))
        bgr = rgb[:, :, ::-1].copy()  # scorer expects cv2-style BGR
        result = score_face_image(bgr)
        return float(result.get("deepfake_score") or 0.0)

    # Warm up lazy imports / ViT pipeline once (untimed) so the first sample
    # does not dominate latency statistics with model-loading time.
    if samples:
        try:
            score_one(samples[0][0])
        except Exception as exc:
            print(f"warning: warm-up scoring failed: {exc}", file=sys.stderr)

    for index, (image, label) in enumerate(samples, start=1):
        started = time.perf_counter()
        try:
            score = score_one(image)
        except Exception as exc:
            print(f"warning: scoring failed for sample {index}: {exc}", file=sys.stderr)
            score = 0.0
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
        y_true.append(int(label))
        y_scores.append(max(0.0, min(1.0, float(score))))
        if index % 25 == 0 or index == len(samples):
            print(f"scored {index}/{len(samples)}")
    return y_true, y_scores, latencies_ms


def score_samples_ensemble(samples: list[tuple[Any, int]]) -> tuple[list[int], list[float], list[float], list[dict[str, Any]]]:
    """Ensemble scorer (v1.3.0): Ateeqq + Wvolf/FFT via score_image_ensemble.

    Returns the usual (y_true, y_scores, latencies) plus per-sample detail
    dicts so main() can report per-model means. Missing secondary models
    degrade per-signal exactly as the runtime does.
    """
    import numpy as np
    from deepfake_service import score_image_ensemble

    y_true: list[int] = []
    y_scores: list[float] = []
    latencies_ms: list[float] = []
    details: list[dict[str, Any]] = []

    def score_one(image: Any) -> dict[str, Any]:
        rgb = np.asarray(image.convert("RGB"))
        bgr = rgb[:, :, ::-1].copy()
        return score_image_ensemble(bgr)

    if samples:
        try:
            score_one(samples[0][0])
        except Exception as exc:
            print(f"warning: warm-up ensemble scoring failed: {exc}", file=sys.stderr)
    for index, (image, label) in enumerate(samples, start=1):
        started = time.perf_counter()
        try:
            result = score_one(image)
        except Exception as exc:
            print(f"warning: ensemble scoring failed for sample {index}: {exc}", file=sys.stderr)
            result = {"deepfake_score": 0.0}
        latencies_ms.append((time.perf_counter() - started) * 1000.0)
        y_true.append(int(label))
        y_scores.append(max(0.0, min(1.0, float(result.get("deepfake_score") or 0.0))))
        details.append(result)
        if index % 25 == 0 or index == len(samples):
            print(f"scored {index}/{len(samples)}")
    return y_true, y_scores, latencies_ms, details


def _latency_stats(latencies_ms: list[float]) -> dict[str, float | None]:
    if not latencies_ms:
        return {"mean": None, "median": None, "p95": None, "min": None, "max": None}
    ordered = sorted(latencies_ms)
    def percentile(p: float) -> float:
        index = min(len(ordered) - 1, max(0, int(round(p / 100.0 * (len(ordered) - 1)))))
        return float(ordered[index])

    return {
        "mean": round(sum(ordered) / len(ordered), 2),
        "median": round(float(ordered[len(ordered) // 2]), 2),
        "p95": round(percentile(95), 2),
        "min": round(float(ordered[0]), 2),
        "max": round(float(ordered[-1]), 2),
    }


def compute_metrics(
    y_true: list[int], y_scores: list[float], threshold: float
) -> tuple[dict[str, Any], Any]:
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
        roc_curve,
    )

    y_pred = [1 if score >= threshold else 0 for score in y_scores]
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    try:
        roc_value = float(roc_auc_score(y_true, y_scores)) if len(set(y_true)) == 2 else None
    except Exception:
        roc_value = None
    fpr, tpr, _thresholds = roc_curve(y_true, y_scores) if len(set(y_true)) == 2 else ([], [], [])
    metrics: dict[str, Any] = {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_value, 4) if roc_value is not None else None,
        "confusion_matrix": [[int(v) for v in row] for row in matrix.tolist()],
        "confusion_matrix_labels": {"negative": "real", "positive": "fake"},
    }
    return metrics, (fpr, tpr, roc_value)


def _dark_style() -> dict[str, str]:
    return {
        "figure.facecolor": "#0B0B0D",
        "axes.facecolor": "#0B0B0D",
        "savefig.facecolor": "#0B0B0D",
        "text.color": "#F5F5F7",
        "axes.edgecolor": "#F5F5F7",
        "axes.labelcolor": "#F5F5F7",
        "xtick.color": "#F5F5F7",
        "ytick.color": "#F5F5F7",
    }


def save_confusion_matrix_png(matrix: list[list[int]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LinearSegmentedColormap

    plt.rcParams.update(_dark_style())
    values = np.asarray(matrix, dtype=float)
    total = float(values.sum()) or 1.0
    cmap = LinearSegmentedColormap.from_list("doom", ["#1B1B22", "#7F1D2D", "#E11D48"])
    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=300)
    image = ax.imshow(values, cmap=cmap, vmin=0, vmax=max(1.0, float(values.max())))
    labels = ["Real", "Fake"]
    ax.set_xticks([0, 1], labels=[f"Predicted {label}" for label in labels])
    ax.set_yticks([0, 1], labels=[f"Actual {label}" for label in labels])
    ax.set_title("DoomFilter Forensics — Confusion Matrix", fontsize=15, fontweight="bold", pad=16)
    for i in range(2):
        for j in range(2):
            count = int(matrix[i][j])
            percent = 100.0 * float(values[i, j]) / total
            ax.text(
                j, i, f"{count}\n({percent:.1f}%)",
                ha="center", va="center", fontsize=15, fontweight="bold", color="#F5F5F7",
            )
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="#0B0B0D")
    plt.close(fig)


def save_roc_png(roc_data: Any, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(_dark_style())
    fpr, tpr, roc_value = roc_data
    fig, ax = plt.subplots(figsize=(7.2, 6.0), dpi=300)
    if len(fpr) and len(tpr):
        label = f"DoomFilter (AUC={roc_value:.3f})" if roc_value is not None else "DoomFilter"
        ax.plot(fpr, tpr, color="#E11D48", linewidth=2.6, label=label)
    ax.plot([0, 1], [0, 1], color="#F5F5F7", linewidth=1.4, linestyle="--", alpha=0.75, label="Chance")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("DoomFilter Forensics — ROC Curve", fontsize=15, fontweight="bold", pad=16)
    ax.grid(True, color="#F5F5F7", alpha=0.14, linewidth=0.7)
    ax.legend(facecolor="#0B0B0D", edgecolor="#F5F5F7", labelcolor="#F5F5F7", loc="lower right")
    for spine in ax.spines.values():
        spine.set_color("#F5F5F7")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight", facecolor="#0B0B0D")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark DoomFilter deepfake forensics (ViT + FFT).")
    parser.add_argument("--num-per-class", type=int, default=100, help="Samples per class (real/fake). Default: 100.")
    parser.add_argument("--source", choices=["auto", "local", "hf"], default="auto")
    parser.add_argument("--local-data-dir", default=str(BACKEND_DIR / "eval_data"))
    parser.add_argument("--dataset", default="Hemg/deepfake-and-real-images")
    parser.add_argument("--split", default="train", help="HF split when supported by the dataset config.")
    parser.add_argument("--max-scan", type=int, default=10000, help="Max streamed HF rows to scan (reservoir sampling).")
    parser.add_argument("--threshold", type=float, default=None, help="Fake if deepfake_score >= threshold (default: DEEPFAKE_THRESHOLD env or 0.5).")
    parser.add_argument("--ensemble", action="store_true", help="Use the v1.3.0 ensemble scorer (Ateeqq + Wvolf/FFT, max fusion) instead of the legacy score_face_image scorer.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=str(BACKEND_DIR / "benchmark_results"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    args.num_per_class = max(1, int(args.num_per_class))
    samples, source_label = load_samples(args)
    if not samples:
        print("No evaluation samples could be loaded.", file=sys.stderr)
        return 1
    n_real = sum(1 for _img, label in samples if label == 0)
    n_fake = sum(1 for _img, label in samples if label == 1)
    if n_real == 0 or n_fake == 0:
        print(f"Benchmark needs both classes (got real={n_real}, fake={n_fake}).", file=sys.stderr)
        return 1

    from deepfake_service import get_detection_threshold, get_vit_models

    threshold = get_detection_threshold() if args.threshold is None else max(0.0, min(1.0, float(args.threshold)))
    print(f"Scoring {len(samples)} samples (real={n_real}, fake={n_fake}) at threshold={threshold:.2f}...")
    ensemble_details: list[dict[str, Any]] = []
    if args.ensemble:
        y_true, y_scores, latencies, ensemble_details = score_samples_ensemble(samples)
    else:
        y_true, y_scores, latencies = score_samples(samples)
    metrics, roc_data = compute_metrics(y_true, y_scores, threshold)

    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": source_label,
        "dataset": args.dataset if source_label.startswith("hf:") else None,
        "num_real": n_real,
        "num_fake": n_fake,
        "total": len(samples),
        "threshold": threshold,
        "positive_class": "fake",
        **metrics,
        "latency_ms": _latency_stats(latencies),
        "scorer": {
            "visual_models": get_vit_models(),
            "signals": ["spatial_vit", "fft_artifact"] if not args.ensemble else ["ai_image_detector", "spatial_vit", "fft_artifact"],
            "note": (
                "score_image_ensemble fusion: max(ai_generated, face_swap) with 0.50/0.78 verdict thresholds"
                if args.ensemble
                else "score_face_image fusion: 0.65*ViT + 0.35*FFT (FFT-only when ViT unavailable)"
            ),
        },
    }
    if args.ensemble and ensemble_details:
        def _mean_of(key: str) -> float | None:
            values = [float(d[key]) for d in ensemble_details if d.get(key) is not None]
            return round(sum(values) / len(values), 4) if values else None

        summary["ensemble"] = {
            "ai_generated_score_mean": _mean_of("ai_generated_score"),
            "face_swap_score_mean": _mean_of("face_swap_score"),
            "fft_artifact_score_mean": _mean_of("fft_artifact_score"),
            "models_used": sorted({m for d in ensemble_details for m in (d.get("models_used") or [])}),
        }
    metrics_path = output_dir / "metrics_summary.json"
    metrics_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    save_confusion_matrix_png(metrics["confusion_matrix"], output_dir / "confusion_matrix.png")
    save_roc_png(roc_data, output_dir / "roc_curve.png")

    print(json.dumps({k: summary[k] for k in ("accuracy", "precision", "recall", "f1_score", "roc_auc", "confusion_matrix")}, indent=2))
    print(f"Latency ms: {summary['latency_ms']}")
    print(f"Wrote {metrics_path}")
    print(f"Wrote {output_dir / 'confusion_matrix.png'}")
    print(f"Wrote {output_dir / 'roc_curve.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
