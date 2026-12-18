import argparse
import json
import logging
import os
from pathlib import Path

import joblib
from dotenv import load_dotenv
from sklearn.metrics import accuracy_score, classification_report

from data_prep import extract_features_and_target, load_data
from logger_config import logger_config

logger_config()
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the wine classifier")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Seed used in Data prep, recorded in metrics",
    )
    parser.add_argument(
        "--min-accuracy",
        type=float,
        default=0.8,
        help="Minimum accepted accuracy; use a value above 1.0 to test failure",
    )
    return parser.parse_args()


def evaluate(min_accuracy: float = 0.8, seed_override: int | None = None) -> float:
    if min_accuracy < 0.0:
        raise ValueError("min_accuracy must not be negative")

    load_dotenv()
    data_path = os.getenv("TEST_DATA_PATH", "prepared/test.csv")
    seed = seed_override if seed_override is not None else int(os.getenv("SEED", "42"))
    test_size = float(os.getenv("TEST_SIZE", "0.2"))

    base_dir = Path(__file__).parent
    model_path = Path(
        os.getenv("MODEL_PATH", base_dir / "models" / "wine_classifier.joblib")
    )
    metrics_path = Path(os.getenv("METRICS_PATH", base_dir / "metrics.json"))
    results_path = Path(os.getenv("RESULTS_PATH", base_dir / "wyniki.txt"))

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. ")

    logger.info("Loading model...")
    model = joblib.load(model_path)

    logger.info("Loading test data from: %s", data_path)
    X_test, y_test = extract_features_and_target(load_data(data_path))
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    metrics = {
        "accuracy": accuracy,
        "min_accuracy": min_accuracy,
        "passed": accuracy >= min_accuracy,
        "seed": seed,
        "test_size": test_size,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    results = f"Ewaluacja modelu:\n\tAccuracy: {accuracy:.4f}\n\tClassification report:\n{report}"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(results, encoding="utf-8")
    logger.info("Accuracy: %.4f", accuracy)
    logger.info("Metrics saved in: %s", metrics_path)
    logger.info("Results saved in: %s", results_path)

    if accuracy < min_accuracy:
        logger.error("Quality threshold not met: %.4f < %.4f", accuracy, min_accuracy)
        raise SystemExit(1)

    return accuracy


if __name__ == "__main__":
    cli_args = parse_args()
    evaluate(min_accuracy=cli_args.min_accuracy, seed_override=cli_args.seed)
