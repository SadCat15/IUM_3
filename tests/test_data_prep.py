import os
import sys

import pytest
from dotenv import load_dotenv

from data_prep import load_data, prepare_data

load_dotenv()
SEED = os.getenv("SEED", "not found SEED")
DATA_PATH = os.getenv("DATA_PATH", "not found DATA_PATH")

for var in {SEED, DATA_PATH}:
    if "not found" in var:
        print(f"ERROR: ENV variables not loaded! EXIT with code 1 {var}")
        sys.exit(1)

SEED = int(SEED)


@pytest.fixture
def prepared_paths(tmp_path):
    train_path = tmp_path / "train.csv"
    test_path = tmp_path / "test.csv"
    prepare_data(DATA_PATH, train_path, test_path, test_size=0.2, seed=SEED)
    return train_path, test_path


def test_split_sizes(prepared_paths):
    _, test_path = prepared_paths
    data = load_data(DATA_PATH)
    test_data = load_data(test_path)
    assert len(test_data) == pytest.approx(len(data) * 0.2, abs=1)
    assert test_data.columns.equals(data.columns)


def test_sum_sets_sizes(prepared_paths):
    train_path, test_path = prepared_paths
    data = load_data(DATA_PATH)
    train_data = load_data(train_path)
    test_data = load_data(test_path)
    assert len(train_data) + len(test_data) == len(data)
    assert train_data.columns.equals(data.columns)
    assert train_data.merge(test_data).empty


def test_wrong_input_load_data():
    with pytest.raises(FileNotFoundError):
        _ = load_data("This file doesn't exist")


def test_no_input_load_data():
    with pytest.raises(TypeError):
        _ = load_data()
