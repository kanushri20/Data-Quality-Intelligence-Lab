"""Input validation: bad uploads and unusable datasets must fail with a readable message, never a traceback."""
import io

import numpy as np
import pandas as pd
import pytest

from dqil.ingestion.validate import (check_dataset, check_upload, estimate_fits, read_table, stratified_subsample)


def test_upload_type_size_and_empty_checks():
    assert check_upload("data.csv", 1000).ok
    assert check_upload("sheet.XLSX", 1000).ok
    bad_type = check_upload("notes.pdf", 1000)
    assert not bad_type.ok and "not supported" in bad_type.errors[0]
    assert "empty" in check_upload("data.csv", 0).errors[0]
    too_big = check_upload("data.csv", 60 * 1024 * 1024, max_mb=50)
    assert not too_big.ok and "limit" in too_big.errors[0]


def test_read_table_csv_tsv_and_semicolon():
    assert read_table(io.BytesIO(b"a,b\n1,2\n3,4\n"), "x.csv").shape == (2, 2)
    assert read_table(io.BytesIO(b"a\tb\n1\t2\n"), "x.tsv").shape == (1, 2)
    semi = read_table(io.BytesIO(b"a;b\n1;2\n"), "x.csv")
    assert list(semi.columns) == ["a", "b"]


def test_read_table_drops_blank_rows_and_columns_and_strips_names():
    raw = b" a ,b,empty\n1,2,\n,,\n3,4,\n"
    df = read_table(io.BytesIO(raw), "x.csv")
    assert list(df.columns) == ["a", "b"]
    assert len(df) == 2


def test_read_table_errors_are_readable():
    with pytest.raises(ValueError, match="no data"):
        read_table(io.BytesIO(b""), "empty.csv")
    with pytest.raises(ValueError, match="no usable rows"):
        read_table(io.BytesIO(b"a,b\n,\n,\n"), "blank.csv")


def _frame(n=100, classes=2, seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    y = np.arange(n) % classes
    return X, y


def test_check_dataset_accepts_a_normal_dataset():
    X, y = _frame()
    assert check_dataset(X, y).ok


def test_check_dataset_blocks_unusable_targets():
    X, _ = _frame(60)
    single = check_dataset(X, np.zeros(60))
    assert not single.ok and "single distinct value" in single.errors[0]

    y = np.array([0] * 59 + [1])
    rare = check_dataset(X, y)
    assert not rare.ok and "only 1 row" in rare.errors[0]

    small = check_dataset(X.iloc[:10], np.array([0, 1] * 5))
    assert not small.ok and "At least 30" in small.errors[0]

    no_features = check_dataset(pd.DataFrame(index=range(60)), np.arange(60) % 2)
    assert not no_features.ok


def test_check_dataset_warnings_for_suspicious_inputs():
    X, y = _frame(200)
    X["const"] = 1
    X["empty"] = np.nan
    X["ticket"] = [f"T{i}" for i in range(200)]          # text ID column
    X["mostly_missing"] = np.where(np.arange(200) < 150, np.nan, 1.0)
    v = check_dataset(X, y)
    assert v.ok
    text = " | ".join(v.warnings)
    assert "const" in text and "empty" in text and "ticket" in text and "mostly_missing" in text


def test_continuous_numbers_are_not_flagged_as_ids():
    X, y = _frame(200)                                    # floats are unique per row but are NOT IDs
    assert not any("ID" in w for w in check_dataset(X, y).warnings)


def test_many_target_values_warns_about_regression():
    X, _ = _frame(200)
    v = check_dataset(X, np.arange(200))
    assert any("regression" in w for w in v.warnings)


def test_stratified_subsample_keeps_every_class():
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=5000)})
    y = np.array([0] * 4900 + [1] * 100)
    rare = np.array([0] * 4990 + [1] * 9 + [2] * 1)       # class 2 has a single row
    Xs, ys = stratified_subsample(X, y, 300, seed=1)
    assert len(Xs) <= 300 + 5 and set(np.unique(ys)) == {0, 1}
    Xr, yr = stratified_subsample(X, rare, 300, seed=1)
    assert set(np.unique(yr)) == {0, 1, 2}                 # never silently drops a class
    assert (yr == 1).sum() >= 2
    assert len(Xs) == len(ys)


def test_stratified_subsample_is_noop_when_small_enough():
    X = pd.DataFrame({"a": range(10)})
    Xs, ys = stratified_subsample(X, np.arange(10) % 2, 100)
    assert len(Xs) == 10


def test_estimate_fits_counts_baseline_and_clean():
    # 2 strategies + baseline = 3 pipelines; 2 models; 3 seeds; 1 corruption + clean = 2 scenarios
    assert estimate_fits(2, 2, 3, 1) == 3 * 2 * 3 * 2
    assert estimate_fits(2, 2, 3, 1, include_clean=False) == 3 * 2 * 3 * 1
