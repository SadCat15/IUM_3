import logging
import os
import sys
from pathlib import Path

import joblib
from dotenv import load_dotenv
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_prep import load_data, split_data
from logger_config import logger_config

logger_config()
logger = logging.getLogger(__name__)


def train():
    load_dotenv()
    data_path = os.getenv("DATA_PATH", "not found DATA_PATH")
    seed = os.getenv("SEED", "not found SEED")
    test_size = os.getenv("TEST_SIZE", "not found TEST_SIZE")
    max_iter = os.getenv("MAX_ITER", "not found MAX_ITER")

    for var in {data_path, seed, test_size, max_iter}:
        if "not found" in var:
            print(f"ERROR: ENV variables not loaded! EXIT with code 1 {var}")
            sys.exit(1)

    seed = int(seed)
    test_size = float(test_size)
    max_iter = int(max_iter)

    logger.info("Loading data from: %s", data_path)
    df = load_data(data_path)
    X_train, X_test, y_train, _ = split_data(df, test_size=test_size, seed=seed)
    logger.info(
        "Data split: %s training samples, %s test samples", len(X_train), len(X_test)
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=max_iter)),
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
    train()
