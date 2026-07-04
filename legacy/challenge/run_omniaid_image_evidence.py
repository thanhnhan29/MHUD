from __future__ import annotations

if __package__ in {None, ""}:
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parent))

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm


DEFAULT_DATA_ROOT = Path("/raid/hvtham/trident/data")
DEFAULT_REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_OMNIAID_ROOT = DEFAULT_REPO_ROOT / "OmniAID"
DEFAULT_CHECKPOINT = DEFAULT_OMNIAID_ROOT / "checkpoint_omniaid_dino.pth"
DEFAULT_CONFIG = DEFAULT_OMNIAID_ROOT / "config/config_omniaid_dino.json"
DEFAULT_THRESHOLD = 0.68


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run OmniAID-DINO image Type-B evidence for TRIDENT.")
    parser.add_argument("--split", choices=("public_val", "private_test"), required=True)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--omniaid-root", type=Path, default=DEFAULT_OMNIAID_ROOT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--dino-path", type=str, default=None, help="Optional local DINOv3 snapshot path.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--metrics-out", type=Path, default=None)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--offline", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _default_output(repo_root: Path, split: str) -> Path:
    return repo_root / "omniaid_outputs" / f"{split}_typeb_image" / "evidence.jsonl"


def _default_metrics(repo_root: Path, split: str) -> Path:
    return repo_root / "omniaid_outputs" / f"{split}_typeb_image" / "metrics.json"


def _resolve_dino_path(omniaid_root: Path, explicit: str | None) -> str:
    if explicit:
        return explicit
    cache_root = omniaid_root / "models--facebook--dinov3-vitl16-pretrain-lvd1689m"
    snapshots_dir = cache_root / "snapshots"
    if snapshots_dir.exists():
        for snapshot in sorted(path for path in snapshots_dir.iterdir() if path.is_dir()):
            if (snapshot / "config.json").exists():
                return str(snapshot)
    return "facebook/dinov3-vitl16-pretrain-lvd1689m"


def _load_samples(data_root: Path, split: str, max_samples: int | None) -> list[dict[str, Any]]:
    manifest_path = data_root / "OEQ" / split / "manifest_image.csv"
    if not manifest_path.exists():
        raise FileNotFoundError(f"missing manifest: {manifest_path}")

    answers_by_id: dict[str, dict[str, str]] = {}
    answers_path = data_root / "OEQ" / split / "answers_image.csv"
    if answers_path.exists():
        answers_by_id = {row["sample_id"]: row for row in _read_csv(answers_path)}

    samples: list[dict[str, Any]] = []
    for row in _read_csv(manifest_path):
        sample_id = str(row.get("sample_id") or "").strip()
        media_path = str(row.get("media_path") or "").strip()
        if not sample_id or not media_path:
            continue
        rel_path = Path("OEQ") / split / media_path
        abs_path = data_root / rel_path
        if not abs_path.exists():
            continue
        answer = answers_by_id.get(sample_id, {})
        label_text = str(answer.get("label") or "").strip().lower()
        label = None
        if label_text == "fake":
            label = 1
        elif label_text == "real":
            label = 0
        samples.append(
            {
                "sample_id": sample_id,
                "track_id": row.get("track_id"),
                "media_path": str(rel_path),
                "image_path": str(abs_path),
                "label": label,
                "label_text": label_text or None,
            }
        )
        if max_samples is not None and len(samples) >= max_samples:
            break
    return samples


class ImageEvidenceDataset(Dataset):
    def __init__(self, samples: list[dict[str, Any]], image_size: int = 448) -> None:
        self.samples = samples
        self.transform = transforms.Compose(
            [
                transforms.Resize([512, 512]),
                transforms.Resize([image_size, image_size]),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.samples[index]
        image = Image.open(row["image_path"]).convert("RGB")
        return {
            "image": self.transform(image),
            "sample_id": row["sample_id"],
            "track_id": row.get("track_id") or "",
            "media_path": row["media_path"],
            "image_path": row["image_path"],
            "label": -1 if row.get("label") is None else int(row["label"]),
            "label_text": row.get("label_text") or "",
        }


def _compute_metrics(rows: list[dict[str, Any]], threshold: float) -> dict[str, Any] | None:
    labeled = [row for row in rows if row.get("label") in {0, 1}]
    if not labeled:
        return None
    y_true = [int(row["label"]) for row in labeled]
    y_pred = [1 if float(row["fake_prob"]) >= threshold else 0 for row in labeled]
    tp = sum(yt == 1 and yp == 1 for yt, yp in zip(y_true, y_pred))
    tn = sum(yt == 0 and yp == 0 for yt, yp in zip(y_true, y_pred))
    fp = sum(yt == 0 and yp == 1 for yt, yp in zip(y_true, y_pred))
    fn = sum(yt == 1 and yp == 0 for yt, yp in zip(y_true, y_pred))
    n = len(y_true)
    acc = (tp + tn) / n if n else 0.0
    real_recall = tn / (tn + fp) if (tn + fp) else 0.0
    fake_recall = tp / (tp + fn) if (tp + fn) else 0.0
    bal_acc = (real_recall + fake_recall) / 2.0
    precision_fake = tp / (tp + fp) if (tp + fp) else 0.0
    f1_fake = 2 * precision_fake * fake_recall / (precision_fake + fake_recall) if (precision_fake + fake_recall) else 0.0
    return {
        "threshold": threshold,
        "n": n,
        "accuracy": acc,
        "balanced_accuracy": bal_acc,
        "f1_fake": f1_fake,
        "precision_fake": precision_fake,
        "recall_fake": fake_recall,
        "recall_real": real_recall,
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def _load_model(args: argparse.Namespace):
    if args.offline:
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    sys_path = str(args.omniaid_root.resolve())
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    from models.OmniAID_DINO import OmniAID_DINO

    with args.config.open("r", encoding="utf-8") as handle:
        cfg_dict = json.load(handle)
    cfg_dict["is_hybrid"] = True
    cfg_dict["DINOV3_path"] = _resolve_dino_path(args.omniaid_root, args.dino_path)
    cfg = SimpleNamespace(**cfg_dict)

    model = OmniAID_DINO(config=cfg).to(args.device)
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(state_dict, strict=True)
    model.eval()
    return model, cfg.DINOV3_path


def main() -> None:
    args = parse_args()
    args.data_root = args.data_root.resolve()
    args.omniaid_root = args.omniaid_root.resolve()
    args.checkpoint = args.checkpoint.resolve()
    args.config = args.config.resolve()
    args.output = args.output.resolve() if args.output else _default_output(DEFAULT_REPO_ROOT, args.split).resolve()
    args.metrics_out = args.metrics_out.resolve() if args.metrics_out else _default_metrics(DEFAULT_REPO_ROOT, args.split).resolve()

    if args.output.exists() and not args.overwrite:
        raise FileExistsError(f"output exists; use --overwrite to replace: {args.output}")
    for path in (args.omniaid_root, args.checkpoint, args.config):
        if not path.exists():
            raise FileNotFoundError(path)

    samples = _load_samples(args.data_root, args.split, args.max_samples)
    if not samples:
        raise RuntimeError(f"No image samples loaded for split={args.split}")

    model, dino_path = _load_model(args)
    dataset = ImageEvidenceDataset(samples)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=str(args.device).startswith("cuda"),
    )

    rows: list[dict[str, Any]] = []
    with torch.inference_mode():
        for batch in tqdm(loader, desc=f"OmniAID {args.split} image", unit="batch"):
            images = batch["image"].to(args.device, non_blocking=True)
            output = model(images)
            logits = output["cls"] if isinstance(output, dict) else output
            probs = torch.softmax(logits, dim=1).detach().cpu()
            for index in range(probs.shape[0]):
                fake_prob = float(probs[index, 1])
                real_prob = float(probs[index, 0])
                pred = 1 if fake_prob >= args.threshold else 0
                label = int(batch["label"][index])
                row = {
                    "sample_id": batch["sample_id"][index],
                    "record_id": batch["sample_id"][index],
                    "task_type": "typeb_oeq",
                    "modality": "image",
                    "detector": "OmniAID-DINO",
                    "prediction": "fake" if pred == 1 else "real",
                    "pred_text": "fake" if pred == 1 else "real",
                    "detector_label": "fake" if pred == 1 else "real",
                    "omniaid_label": "fake" if pred == 1 else "real",
                    "pred": pred,
                    "real_prob": real_prob,
                    "fake_prob": fake_prob,
                    "threshold": args.threshold,
                    "media_path": batch["media_path"][index],
                    "image_path": batch["image_path"][index],
                    "track_id": batch["track_id"][index],
                }
                if label in {0, 1}:
                    row["label"] = label
                    row["label_text"] = batch["label_text"][index]
                rows.append(row)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    summary: dict[str, Any] = {
        "split": args.split,
        "task": "typeb_oeq",
        "modality": "image",
        "detector": "OmniAID-DINO",
        "checkpoint": str(args.checkpoint),
        "dinov3_path": str(dino_path),
        "threshold": args.threshold,
        "samples": len(rows),
        "output": str(args.output),
    }
    metrics = _compute_metrics(rows, args.threshold)
    if metrics:
        summary["metrics"] = metrics
    args.metrics_out.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[OmniAID evidence] wrote {len(rows)} rows -> {args.output}")
    if metrics:
        print(
            "[OmniAID evidence] "
            f"acc={metrics['accuracy']:.4f} bal_acc={metrics['balanced_accuracy']:.4f} f1_fake={metrics['f1_fake']:.4f}"
        )
    print(f"[OmniAID evidence] metrics -> {args.metrics_out}")


if __name__ == "__main__":
    main()
