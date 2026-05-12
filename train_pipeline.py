# train_pipeline.py
# Run this script to train the toxicity model from scratch.
# Usage: python train_pipeline.py [--use-synthetic] [--sample-size 5000]

import argparse
import sys
from pathlib import Path

# Add project root to path so imports work from any directory
sys.path.insert(0, str(Path(__file__).parent))

from src.pipeline.data_loader import (
    load_jigsaw_data,
    preprocess_and_save,
    generate_synthetic_data,
)
from src.pipeline.toxicity_model import train, save_model
from src.config import RAW_DATA_DIR


def parse_args():
    parser = argparse.ArgumentParser(description="Train the toxicity detection model")
    parser.add_argument(
        "--use-synthetic",
        action="store_true",
        help="Use synthetic data instead of Jigsaw CSV (for testing without dataset)",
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
        help="Path to Jigsaw train.csv (defaults to data/raw/jigsaw_train.csv)",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 60)
    print("  Toxic Comment Analyzer — Training Pipeline")
    print("=" * 60)

    # Step 1: Load data
    if args.use_synthetic:
        print("\nUsing synthetic data (for testing only).")
        df = generate_synthetic_data(n_samples=1000)
    else:
        csv_path = args.csv_path or (RAW_DATA_DIR / "jigsaw_train.csv")
        if not Path(csv_path).exists():
            print(f"\nJigsaw CSV not found at: {csv_path}")
            print(
                "Download from: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge/data"
            )
            print("\nFalling back to synthetic data for demonstration.")
            df = generate_synthetic_data(n_samples=1000)
        else:
            df = load_jigsaw_data(csv_path=csv_path, sample_size=args.sample_size)

    # Step 2: Preprocess and save
    print("\nPreprocessing text...")
    df = preprocess_and_save(df, "train_clean.csv")

    # Step 3: Train
    print("\nTraining model...")
    result = train(df)

    # Step 4: Save model
    print("\nSaving model...")
    save_model(result["pipeline"])

    print("\nTraining complete.")
    print("Metrics:", result["metrics"])
    print("=" * 60)


if __name__ == "__main__":
    main()
