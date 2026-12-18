import argparse
import os
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv
from sklearn.model_selection import train_test_split

from logger_config import logger_config

logger_config()


def load_data(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)


def prepare_data(
    input_path: str | Path,
    train_path: str | Path,
    test_path: str | Path,
    *,
    test_size: float,
    seed: int,
) -> None:
    df = load_data(input_path)
    if "Wine" not in df.columns:
        raise ValueError("The dataset must contain the 'Wine' target column")
    if df.isnull().any().any():
        raise ValueError("The dataset contains missing values")

    prepared = df.apply(pd.to_numeric, errors="raise")
    X_train, X_test, y_train, y_test = split_data(prepared, test_size, seed)
    feature_columns = prepared.columns.drop("Wine")

    for path, features, labels in (
        (train_path, X_train, y_train),
        (test_path, X_test, y_test),
    ):
        subset = pd.DataFrame(features, columns=feature_columns)
        subset["Wine"] = labels
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        subset.to_csv(destination, columns=prepared.columns, index=False)
        print(f"Saved {len(subset)} samples to: {destination}")


def extract_features_and_target(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = df.drop(columns=["Wine"]).to_numpy(dtype=np.float32)
    y = df["Wine"].to_numpy(dtype=np.float32)
    return X, y


def split_data(
    df: pd.DataFrame, test_size: float, seed: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X, y = extract_features_and_target(df)
    return train_test_split(X, y, test_size=test_size, random_state=seed)


def parse_args() -> argparse.Namespace:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Prepare the wine dataset")
    parser.add_argument(
        "--input",
        default=os.getenv("SOURCE_DATA_PATH")
        or os.getenv("DATA_PATH", "dataset/wine.csv"),
        help="Path to the source CSV file",
    )
    parser.add_argument(
        "--train-output",
        default=os.getenv("TRAIN_DATA_PATH", "prepared/train.csv"),
        help="Path for the training CSV file",
    )
    parser.add_argument(
        "--test-output",
        default=os.getenv("TEST_DATA_PATH", "prepared/test.csv"),
        help="Path for the test CSV file",
    )
    parser.add_argument("--seed", type=int, default=os.getenv("SEED", "42"))
    parser.add_argument(
        "--test-size", type=float, default=os.getenv("TEST_SIZE", "0.2")
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    prepare_data(
        args.input,
        args.train_output,
        args.test_output,
        test_size=args.test_size,
        seed=args.seed,
    )
