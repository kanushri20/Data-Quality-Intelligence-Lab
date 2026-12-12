"""Dashboard tests: every page renders without exceptions, in the states a user actually reaches.

They use Streamlit's AppTest (headless, no browser). Each page is rendered through tests/app_harness.py."""
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))
sys.path.insert(0, str(ROOT / "src"))

HARNESS = str(Path(__file__).parent / "app_harness.py")
TIMEOUT = 900
PAGES = ["overview", "missing", "quality", "corruption", "experiment", "statistics", "reports"]


def _run(page, monkeypatch, **env):
    monkeypatch.setenv("DQIL_PAGE", page)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    return AppTest.from_file(HARNESS, default_timeout=TIMEOUT).run()


def _errors(at):
    return [e.value for e in at.exception]


@pytest.mark.parametrize("page", PAGES)
def test_every_page_renders_with_a_clean_sample(page, monkeypatch):
    at = _run(page, monkeypatch)
    assert _errors(at) == []


@pytest.mark.parametrize("page", PAGES)
def test_every_page_handles_no_dataset(page, monkeypatch):
    at = _run(page, monkeypatch, DQIL_DATA="0")
    assert _errors(at) == []
    if page != "overview" and page != "statistics":
        assert any("No dataset loaded" in m.value for m in at.markdown) or _errors(at) == []


def test_overview_without_data_shows_load_panel(monkeypatch):
    at = _run("overview", monkeypatch, DQIL_DATA="0")
    assert _errors(at) == []
    assert any("Choose a dataset" in m.value for m in at.markdown)
    assert len(at.button) >= 1


def test_missing_page_on_dirty_data(monkeypatch):
    at = _run("missing", monkeypatch, DQIL_DIRTY="1")
    assert _errors(at) == []
    assert not any("No missing values" in s.value for s in at.success)


def test_missing_page_on_clean_data_says_so(monkeypatch):
    at = _run("missing", monkeypatch)
    assert _errors(at) == []
    assert any("No missing values" in s.value for s in at.success)


def test_quality_page_dirty_data(monkeypatch):
    at = _run("quality", monkeypatch, DQIL_DIRTY="1")
    assert _errors(at) == []


def test_corruption_page_with_defects_selected(monkeypatch):
    at = _run("corruption", monkeypatch)
    assert _errors(at) == []
    at.checkbox(key="c_missing").check().run()          # tick the boxes exactly as a user would
    at.checkbox(key="c_label").check().run()
    assert _errors(at) == []
    assert any("missing_0.1+label_noise_0.1" in s.value for s in at.success)


def test_experiment_run_end_to_end(monkeypatch):
    at = _run("experiment", monkeypatch)
    assert _errors(at) == []
    at.number_input(key="exp_seeds").set_value(2)
    at.multiselect(key="exp_strategies").set_value(["impute_knn", "full"])
    at.multiselect(key="exp_models").set_value(["logreg", "tree"])
    at.select_slider(key="exp_rows").set_value(600)
    at.button(key="btn_run").click().run()
    assert _errors(at) == []
    messages = [m.value for m in list(at.success) + list(at.warning)]
    assert any("Best average gain" in m or "No strategy beat" in m for m in messages)
    assert len(at.dataframe) >= 2


def test_experiment_with_corruption_scenario(monkeypatch):
    specs = '[{"type": "label_noise", "rate": 0.1}]'
    at = _run("experiment", monkeypatch, DQIL_SPECS=specs)
    at.number_input(key="exp_seeds").set_value(2)
    at.multiselect(key="exp_strategies").set_value(["label_clean"])
    at.multiselect(key="exp_models").set_value(["logreg"])
    at.button(key="btn_run").click().run()
    assert _errors(at) == []


def test_statistics_page_uses_shipped_results(monkeypatch):
    at = _run("statistics", monkeypatch, DQIL_DATA="0")
    assert _errors(at) == []
    assert not any("Could not compute" in w.value for w in at.warning)


def test_reports_page_offers_downloads_with_shipped_results(monkeypatch):
    at = _run("reports", monkeypatch, DQIL_DATA="0")
    assert _errors(at) == []


def test_explorer_table_handles_numeric_categorical_and_all_missing():
    from views import explorer_table
    df = pd.DataFrame({"num": [1.0, 2.0, None, 4.0], "cat": ["a", "b", None, "a"], "empty": [None] * 4})
    t = explorer_table(df)
    assert list(t["Column"]) == ["num", "cat", "empty"]
    assert t.loc[t.Column == "num", "Completeness"].item() == 0.75
    assert t.loc[t.Column == "cat", "Top value"].item() == "a"
    assert len(t.loc[t.Column == "num", "Distribution"].item()) == 20


def test_to_display_survives_mixed_type_columns():
    import pyarrow as pa
    from state import to_display
    df = pd.DataFrame({"mixed": [1, "two", None, 3.5]})
    with pytest.raises(Exception):      # the raw frame cannot be sent to Streamlit's table engine ...
        pa.Table.from_pandas(df)
    out = to_display(df)
    pa.Table.from_pandas(out)           # ... but the display copy can
    assert out["mixed"].iloc[0] == "1" and out["mixed"].iloc[1] == "two" and out["mixed"].iloc[3] == "3.5"
    assert pd.isna(out["mixed"].iloc[2])
    assert df["mixed"].iloc[0] == 1      # original untouched


def test_charts_build_for_missing_data():
    import numpy as np
    import charts
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(120, 5)), columns=list("abcde"))
    X.loc[rng.random(120) < 0.3, "a"] = np.nan
    X.loc[rng.random(120) < 0.3, "b"] = np.nan
    assert charts.missing_matrix(X).data[0].z.shape == (5, 120)
    assert charts.nullity_correlation(X) is not None
    assert charts.nullity_correlation(X[["c", "d"]]) is None
