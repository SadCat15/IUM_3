import argparse
import logging
import os
from pathlib import Path

import joblib
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import extract_features_and_target, load_data
from logger_config import logger_config

logger_config()
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the wine classifier")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed passed to the classifier",
    )
    return parser.parse_args()


def train(seed_override: int | None = None):
    load_dotenv()
    data_path = os.getenv("TRAIN_DATA_PATH", "prepared/train.csv")
    seed = seed_override if seed_override is not None else int(os.getenv("SEED", "42"))
    max_iter = int(os.getenv("MAX_ITER", "1000"))

    logger.info("Loading data from: %s", data_path)
    X_train, y_train = extract_features_and_target(load_data(data_path))
    logger.info("Training samples: %s", len(X_train))

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=max_iter, random_state=seed)),
        ]
    )
    logger.info("Training model...")
    model.fit(X_train, y_train)
    logger.info("Training completed")
    output_path = os.getenv("MODEL_PATH")
    model_path = (
        Path(output_path)
        if output_path
        else Path(__file__).parent / "models" / "wine_classifier.joblib"
    )
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    logger.info("Model saved: %s", model_path)


if __name__ == "__main__":
    cli_args = parse_args()
    train(seed_override=cli_args.seed)
