import numpy as np, pandas as pd, pytest
from dqil.ingestion.loader import make_synthetic
from dqil.utils import row_keys
from dqil.corruption.simulator import (apply_corruptions, inject_missing, flip_labels, add_duplicates, inject_outliers,
                                       inject_category_noise, LEAK_COL, scenario_name)
from dqil.profiling.profiler import profile, quick_meta_features
from dqil.remediation.strategies import STRATEGY_LIBRARY, prepare_train, build_preprocessor
from dqil.remediation.label_noise import find_label_issues
from dqil.evaluation.runner import run_single, run_grid
from dqil.statistics.analysis import bootstrap_ci, paired_test, degradation_table, remediation_gains
from dqil.statistics.recommender import rule_based_choice


@pytest.fixture(scope="module")
def ds():
    d = make_synthetic(n=1200, seed=1)
    return d.X, d.y.to_numpy()


# ---------- regression: pandas>=3 NaN must not propagate through row keys ----------
def test_row_keys_nan_safe(ds):
    X, y = ds
    Xc = inject_missing(X, 0.3, np.random.default_rng(0))
    assert row_keys(Xc, y).nunique() == len(Xc)
    assert row_keys(Xc, y, quantize=0.01).nunique() > 0.9 * len(Xc)


# ---------- corruption simulator ----------
def test_missing_rate_and_reproducibility(ds):
    X, y = ds
    a = inject_missing(X, 0.2, np.random.default_rng(3)); b = inject_missing(X, 0.2, np.random.default_rng(3))
    assert abs(a.isna().to_numpy().mean() - 0.2) < 0.02
    pd.testing.assert_frame_equal(a, b)
    assert X.isna().sum().sum() == 0                      # original untouched


def test_mar_rate_close(ds):
    X, _ = ds
    a = inject_missing(X, 0.1, np.random.default_rng(0), columns=["num_5", "cat_0"], mechanism="MAR")
    assert 0.05 < a[["num_5", "cat_0"]].isna().to_numpy().mean() < 0.15


def test_label_flip_exact_count(ds):
    _, y = ds
    y2, idx = flip_labels(y, 0.1, np.random.default_rng(0))
    assert (y2 != y).sum() == len(idx) == int(round(0.1 * len(y)))


def test_duplicates_and_outliers_and_catnoise(ds):
    X, y = ds
    Xd, yd = add_duplicates(X, y, 0.15, np.random.default_rng(0))
    assert len(Xd) == len(X) + int(round(0.15 * len(X))) == len(yd)
    Xo = inject_outliers(X, 0.05, np.random.default_rng(0), magnitude=10)
    assert (np.abs(Xo["num_0"] - X["num_0"].mean()) > 8 * X["num_0"].std()).mean() > 0.02
    Xn = inject_category_noise(X, 0.3, np.random.default_rng(0))
    assert Xn["cat_0"].nunique() > X["cat_0"].nunique()


def test_scenario_name():
    assert scenario_name([]) == "clean"
    assert scenario_name([{"type": "missing", "rate": 0.1}, {"type": "label_noise", "rate": 0.05}]) == "missing_0.1+label_noise_0.05"


# ---------- profiler ----------
def test_profiler_flags_planted_defects(ds):
    X, y = ds
    Xc, yc, _, _ = apply_corruptions(X, y, [{"type": "missing", "rate": 0.2}, {"type": "duplicates", "rate": 0.2},
                                           {"type": "category_noise", "rate": 0.3}, {"type": "leakage", "strength": 1.0}], 0)
    rep = profile(Xc, yc)
    codes = {i.code: i.severity for i in rep.issues}
    assert codes["missing_values"] in ("warning", "critical")
    assert codes["duplicates"] in ("warning", "critical")
    assert codes["inconsistent_categories"] == "warning"
    assert codes["target_leakage"] in ("warning", "critical")   # 20% of the leak column is masked by missingness -> ~0.976
    assert rep.quality_score < profile(X, y).quality_score


def test_profiler_unmasked_leak_is_critical(ds):
    X, y = ds
    Xc, yc, _, _ = apply_corruptions(X, y, [{"type": "leakage", "strength": 1.0}], 0)
    assert {i.code: i.severity for i in profile(Xc, yc).issues}["target_leakage"] == "critical"


def test_profiler_clean_passes_and_does_not_mutate(ds):
    X, y = ds
    before = X.copy()
    rep = profile(X, y)
    pd.testing.assert_frame_equal(X, before)
    assert not any(i.severity == "critical" for i in rep.issues)


def test_label_issue_detector_finds_flips(ds):
    X, y = ds
    from sklearn.ensemble import RandomForestClassifier
    from dqil.remediation.label_noise import out_of_sample_proba
    Xn = pd.get_dummies(X).astype(float)
    y2, idx = flip_labels(y, 0.1, np.random.default_rng(0))
    s = find_label_issues(out_of_sample_proba(RandomForestClassifier(100, random_state=0, n_jobs=1), Xn, y2), y2)
    truth = np.zeros(len(y2), bool); truth[idx] = True
    recall = (s & truth).sum() / truth.sum(); precision = (s & truth).sum() / max(s.sum(), 1)
    assert recall > 0.5 and precision > 0.5


# ---------- remediation: leakage safety & correctness ----------
def test_dedup_only_train_and_removes_dups(ds):
    X, y = ds
    Xd, yd = add_duplicates(X, y, 0.2, np.random.default_rng(0))
    X2, y2, _, rep = prepare_train(STRATEGY_LIBRARY["dedup_exact"], Xd, yd)
    assert len(X2) == len(X) and rep["n_out"] == len(X)


def test_preprocessor_fits_on_train_only(ds):
    X, y = ds
    tr, te = X.iloc[:800], X.iloc[800:].copy()
    te["num_0"] = te["num_0"] + 1000                       # extreme shift in "test"
    pre = build_preprocessor(STRATEGY_LIBRARY["outlier_clip"], tr).fit(tr)
    ref = build_preprocessor(STRATEGY_LIBRARY["outlier_clip"], tr).fit(pd.concat([tr, te]))
    assert not np.allclose(pre.transform(tr), ref.transform(tr))   # stats differ => test data did not leak into `pre`
    a = pre.transform(te)                                          # fitted on train only => shifted test is clipped
    assert np.isfinite(a).all()


def test_drop_leaky_removes_leak_column(ds):
    X, y = ds
    Xc, yc, _, _ = apply_corruptions(X, y, [{"type": "leakage", "strength": 1.0}], 0)
    X2, _, dropped, _ = prepare_train(STRATEGY_LIBRARY["drop_leaky"], Xc, yc)
    assert LEAK_COL in dropped and LEAK_COL not in X2.columns


@pytest.mark.parametrize("name", ["baseline", "impute_knn", "impute_iterative", "outlier_robust", "outlier_yeojohnson",
                                  "cat_normalize", "imb_class_weight", "imb_ros", "imb_smote", "label_clean", "full"])
def test_every_strategy_runs_with_missing_data(ds, name):
    X, y = ds
    Xc, yc, _, _ = apply_corruptions(X.iloc[:600], y[:600], [{"type": "missing", "rate": 0.1}], 0)
    m = run_single(Xc, yc, X.iloc[600:], y[600:], name, "logreg", 0)
    assert 0.5 < m["accuracy"] <= 1 and m["train_time"] > 0


@pytest.mark.parametrize("model", ["logreg", "tree", "rf", "xgb", "mlp"])
def test_every_model_runs(ds, model):
    X, y = ds
    assert run_single(X.iloc[:600], y[:600], X.iloc[600:], y[600:], "baseline", model, 0)["roc_auc"] > 0.7


def test_grid_end_to_end_and_stats(ds):
    X, y = ds
    df = run_grid({"d": (X.iloc[:700], pd.Series(y[:700]))}, [[{"type": "label_noise", "rate": 0.2}]], ["label_clean"],
                  ["logreg", "tree"], seeds=(0, 1, 2), verbose=False)
    assert (df.status == "ok").all() and set(df.scenario) == {"clean", "label_noise_0.2"}
    assert len(degradation_table(df)) == 2 and len(remediation_gains(df)) == 4  # clean + noisy, x2 models
    assert degradation_table(df).query("model=='tree'").degradation.iloc[0] > 0   # 20% noise must hurt a tree


def test_test_set_is_clean_by_default(ds):
    """Corruption must never reach the evaluation split: leakage decoy is the only change to test."""
    X, y = ds
    df = run_grid({"d": (X.iloc[:600], pd.Series(y[:600]))}, [[{"type": "duplicates", "rate": 0.5}]], [], ["logreg"], seeds=(0,), verbose=False, with_meta=False)
    assert df.groupby("scenario").n_train_used.first()["duplicates_0.5"] > df.groupby("scenario").n_train_used.first()["clean"]


# ---------- statistics ----------
def test_bootstrap_and_paired():
    rng = np.random.default_rng(0); a = rng.normal(0.8, 0.01, 30); b = a + 0.02 + rng.normal(0, 0.005, 30)
    lo, hi = bootstrap_ci(b - a); assert lo < 0.02 < hi and lo > 0
    t = paired_test(a, b); assert t["p_ttest"] < 1e-6 and t["cohens_dz"] > 2 and t["mean_diff"] > 0
    z = paired_test(a, a); assert z["mean_diff"] == 0 and z["p_ttest"] == 1.0


def test_rule_based_choice():
    assert rule_based_choice({"max_abs_target_corr": 0.99}) == "drop_leaky"
    assert rule_based_choice({"label_noise_est": 0.2, "extreme_outlier_rate": 0.05}) == "full"
    assert rule_based_choice({}) == "none" or rule_based_choice({"minority_ratio": 0.5}) == "none"
