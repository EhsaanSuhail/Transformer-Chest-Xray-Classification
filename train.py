"""Train one model (cnn | vit | hybrid) on CXR_5_Disease.

Model selection and threshold tuning use the validation split only; the test
split is evaluated separately afterwards with `evaluate.py`.

    python train.py --model cnn
    python train.py --model vit --epochs 20 --set optim.lr=5e-5
    python train.py --model hybrid --loss weighted_bce
    python train.py --model cnn --epochs 2 --train-limit 2000 --val-limit 1000   # quick pipeline run
    python train.py --model cnn --clahe                     # optional CLAHE experiment (baseline = no flag)
    python train.py --resume outputs/<run>                  # continue from last.pt
    python train.py --resume outputs/<run> --finalize-only  # re-freeze thresholds from best.pt
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from models import MODEL_NAMES
from training.losses import LOSS_NAMES
from training.train import fit
from utils.config import load_config

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs" / "default.yaml"


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=str(DEFAULT_CONFIG), help="YAML config (default: configs/default.yaml)")
    p.add_argument("--model", choices=MODEL_NAMES)
    p.add_argument("--loss", choices=LOSS_NAMES)
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--train-limit", type=int, help="fixed random subset of N training images (quick runs)")
    p.add_argument("--val-limit", type=int, help="fixed random subset of N validation images (quick runs)")
    p.add_argument("--num-workers", type=int)
    p.add_argument("--device", help="auto | cuda | cpu")
    p.add_argument("--data-root", help="dataset folder containing train/ validation/ test/")
    p.add_argument("--output-dir", help="parent folder for run folders")
    p.add_argument("--run-name", help="run folder name (default: <model>_<loss>_<timestamp>)")
    p.add_argument("--no-pretrained", action="store_true", help="random initialisation instead of ImageNet")
    p.add_argument("--clahe", action="store_true",
                   help="optional experiment: apply CLAHE to every split (same as --set preprocessing.clahe.enabled=true; "
                        "tune with --set preprocessing.clahe.clip_limit=... preprocessing.clahe.tile_grid_size=[8,8])")
    p.add_argument("--resume", metavar="RUN_DIR", help="continue a run from its last.pt, using its config.yaml")
    p.add_argument("--finalize-only", action="store_true",
                   help="with --resume: skip training; re-tune thresholds on validation from best.pt")
    p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE",
                   help="override any config key, e.g. --set optim.weight_decay=0.01 train.amp=false")
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.finalize_only and not args.resume:
        raise SystemExit("--finalize-only requires --resume RUN_DIR")
    flags = {
        "model.name": args.model, "loss.name": args.loss, "train.epochs": args.epochs,
        "data.batch_size": args.batch_size, "optim.lr": args.lr, "data.train_limit": args.train_limit,
        "data.val_limit": args.val_limit, "data.num_workers": args.num_workers, "train.device": args.device,
        "data.root": args.data_root, "experiment.output_dir": args.output_dir, "experiment.name": args.run_name,
    }
    overrides = [f"{key}={value}" for key, value in flags.items() if value is not None]
    if args.no_pretrained:
        overrides.append("model.pretrained=false")
    if args.clahe:
        overrides.append("preprocessing.clahe.enabled=true")
    overrides += args.set

    config_path = Path(args.resume) / "config.yaml" if args.resume else Path(args.config)
    cfg = load_config(config_path, overrides)
    try:
        fit(cfg, run_dir=args.resume, finalize_only=args.finalize_only)
    except KeyboardInterrupt:
        print("\ninterrupted. Continue later with: python train.py --resume <run folder>")
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
