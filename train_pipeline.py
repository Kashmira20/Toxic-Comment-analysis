# train_pipeline.py
# Run this script to train the toxicity model from scratch.
# Usage: python train_pipeline.py [--use-synthetic] [--sample-size 5000]

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline.data_loader import (  # noqa: E402
    generate_synthetic_data,
    load_jigsaw_data,
    preprocess_and_save,
)
from src.pipeline.toxicity_model import save_model, train  # noqa: E402
from src.config import RAW_DATA_DIR  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser(description="Train the toxicity detection model")
    parser.add_argument(
        "--use-synthetic",
        action="store_true",
        help="Use synthetic data instead of Jigsaw CSV",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Limit dataset size for faster training (e.g., 5000)",
    )
    parser.add_argument(
        "--csv-path",
        type=str,
        default=None,
        help="Path to Jigsaw train.csv",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  Toxic Comment Analyzer — Training Pipeline")
    print("=" * 60)

    if args.use_synthetic:
        print("\nUsing synthetic data (for testing only).")
        df = generate_synthetic_data(n_samples=1000)
    else:
        csv_path = args.csv_path or (RAW_DATA_DIR / "jigsaw_train.csv")
        if not Path(csv_path).exists():
            print(f"\nJigsaw CSV not found at: {csv_path}")
            print("Falling back to synthetic data for demonstration.")
            df = generate_synthetic_data(n_samples=1000)
        else:
            df = load_jigsaw_data(csv_path=csv_path, sample_size=args.sample_size)

    print("\nPreprocessing text...")
    df = preprocess_and_save(df, "train_clean.csv")

    print("\nTraining model...")
    result = train(df)

    print("\nSaving model...")
    save_model(result["pipeline"])

    print("\nTraining complete.")
    print("Metrics:", result["metrics"])
    print("=" * 60)


if __name__ == "__main__":
    main()
