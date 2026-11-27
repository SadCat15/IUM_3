import logging
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

from logger_config import logger_config


def wait_for_training(url: str, results_path: Path, timeout: float = 120) -> None:
    deadline = time.monotonic() + timeout
    logging.info(f"Waiting for train at {url}")
    while time.monotonic() < deadline:
        try:
            with urlopen(url, timeout=3) as response:
                if response.status != 200 or not response.read(1):
                    raise ValueError("Model response is empty or unsuccessful")
            if not results_path.is_file() or results_path.stat().st_size == 0:
                raise ValueError("Results file is missing or empty")
            logging.info(f"Connected to train by service name: {url} (HTTP 200)")
            logging.info(f"Results available in shared volume: {results_path}")
            return
        except (URLError, OSError, ValueError) as error:
            logging.info(f"Train is not ready yet: {error}")
            time.sleep(1)
    raise TimeoutError(f"Train did not become ready within {timeout} seconds: {url}")


def main() -> None:
    logger_config()
    wait_for_training("http://train:5000/wine_classifier.joblib", Path("/results/wyniki.txt"))
    handler = partial(SimpleHTTPRequestHandler, directory="/results")
    with ThreadingHTTPServer(("0.0.0.0", 8080), handler) as server:
        logging.info("Serving results on container port 8080")
        server.serve_forever()


if __name__ == "__main__":
    main()
