"""Run a frozen model on one or more chest X-ray images and print the five probabilities and 0/1 predictions.

    python scripts/predict_image.py --run-dir outputs/cnn_bce_20261026-171105 path/to/image1.png [image2.png ...]

Uses the run's own config.yaml (architecture and preprocessing), best.pt (refused unless its SHA-256 equals the hash
frozen in thresholds.json) and the validation-tuned thresholds. Research use only: not a diagnostic device.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT))

import torch  # noqa: E402

from data.dataset import LABELS, load_grayscale  # noqa: E402
from data.transforms import build_transforms  # noqa: E402
from models import build_model  # noqa: E402
from training.checkpoint import file_sha256, load_checkpoint  # noqa: E402
from utils.config import load_config  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu")
    ap.add_argument("images", nargs="+")
    args = ap.parse_args()
    run = Path(args.run_dir)
    cfg = load_config(run / "config.yaml")
    frozen = json.loads((run / "thresholds.json").read_text(encoding="utf-8"))
    if file_sha256(run / "best.pt") != frozen["checkpoint_sha256"]:
        raise SystemExit("best.pt does not match the checkpoint the thresholds were frozen with")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    model = build_model({**cfg["model"], "pretrained": False}, image_size=int(cfg["data"]["image_size"]))
    load_checkpoint(run / "best.pt", model, map_location="cpu")
    model.to(device).eval()
    tf = build_transforms("eval", cfg["data"], cfg.get("preprocessing"))
    thr = torch.tensor([frozen["thresholds"][n] for n in LABELS])
    with torch.no_grad():
        for path in args.images:
            x = tf(load_grayscale(path, int(cfg["data"]["image_size"])))[None].to(device)
            prob = torch.sigmoid(model(x).float()).cpu()[0]
            print(path)
            for n, p, t in zip(LABELS, prob.tolist(), thr.tolist()):
                print(f"  {n:13s} probability {p:.3f}  threshold {t:.3f}  -> {'POSITIVE' if p >= t else 'negative'}")
    print("Research prototype: not clinically validated; not for diagnosis.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
