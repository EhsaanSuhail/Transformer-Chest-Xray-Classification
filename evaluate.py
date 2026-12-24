"""Final evaluation of a trained run with its frozen checkpoint and validation-tuned thresholds.

    python evaluate.py --run-dir outputs/<run>                     # test split (logged)
    python evaluate.py --run-dir outputs/<run> --split validation
"""
import sys

from evaluation.evaluate import main

if __name__ == "__main__":
    sys.exit(main())
