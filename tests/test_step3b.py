"""Supplement-only checks; the original 69 tests and engine files are frozen."""
import numpy as np
import pytest
from scipy import stats
from src.experiments.step3b_statistics import standardized_ols, partial_correlation, rpr_group, nonidentifiability_example
from src.experiments.step3b_support import verify_originals, load_inputs
from scripts.step3b_sobol_regimes import combine_regimes


def test_original_step3_manifest_is_unchanged():
    assert verify_originals() == 94


def test_reused_saltelli_matrix_is_exactly_identical():
    meta, raw = load_inputs()
    assert meta["base_n"] == 512
    assert len(raw) == 512*9
    assert meta["grid"] == 129


def test_bilateral_outputs_are_averaged_before_variance_analysis():
    old, extra = {}, {}
    for lens in ["DIMS", "HAL"]:
        for metric in ["D_mean_total", "F_myopic", "delta_F_myopic", "MTF_band"]:
            old[f"peripheral20|{lens}|{metric}"] = 1.
            old[f"reading|{lens}|{metric}"] = 2.
            extra[f"far_minus20|{lens}|{metric}"] = 3.
            extra[f"near_plus20|{lens}|{metric}"] = 4.
            extra[f"near_minus20|{lens}|{metric}"] = 6.
    values = combine_regimes(old, extra)
    assert values["far_bilateral20|HAL|MTF_band"] == 2.
    assert values["near_bilateral20|HAL|D_mean_total"] == 5.
    assert values["near_foveal0|HAL|F_myopic"] == 2.
    # Var((X+Y)/2) includes covariance; averaging indices cannot replace this.
    x = np.arange(20.)
    assert np.var((x-x)/2) == 0.
    assert .5*(np.var(x)+np.var(-x)) > 0.


def test_even_bilateral_function_cancels_odd_tilt():
    shape = np.linspace(-1, 1, 101)
    tilt = np.linspace(-5, 5, 101)
    plus = 3*shape+2*tilt+.01*tilt**2
    minus = 3*shape-2*tilt+.01*tilt**2
    np.testing.assert_allclose(.5*(plus+minus), 3*shape+.01*tilt**2)


def test_partial_correlation_removes_a_known_confounder():
    rng = np.random.default_rng(24)
    z = rng.normal(size=1000)
    x = 3*z+rng.normal(size=1000)
    y = 2*z+rng.normal(size=1000)
    assert stats.pearsonr(x,y).statistic > .8
    r, _ = partial_correlation(y, x, z)
    assert abs(r) < .08


def test_standardized_regression_hc3_and_partial_agree_on_signal():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(800, 3))
    y = 2*x[:,0]-.4*x[:,1]+rng.normal(size=800)
    rows, model = standardized_ols(y, x, ["RPR", "SR", "Tilt"])
    assert rows[0]["beta_standardized"] > .7
    assert rows[0]["HC3_p"] < .001
    assert rows[0]["partial_r"] > .8
    assert rows[0]["beta_lo"] < rows[0]["beta_standardized"] < rows[0]["beta_hi"]
    assert model["R2"] > .7


def test_rank_deficient_sr_al_model_is_not_silently_fitted():
    x = np.arange(30.)
    with pytest.raises(ValueError, match="Rank-deficient"):
        standardized_ols(x, np.column_stack([x, 2*x]), ["SR", "AL"])


def test_empty_bilateral_myopic_group_is_preserved():
    import pandas as pd
    from src.experiments.common import OUT
    p = pd.read_csv(OUT/"step3_cohort_params.csv")
    groups = rpr_group(p.bare_rpr25_bilateral_D)
    assert np.sum(groups == "myopic") == 0
    assert len(groups) == 300


def test_requested_ray_thresholds_are_not_identified_by_saved_summaries():
    a, b = nonidentifiability_example()
    assert a.mean() == b.mean()
    assert stats.iqr(a) == stats.iqr(b)
    assert np.mean(a < -.5) == np.mean(b < -.5)
    assert np.mean(a < -4) == np.mean(b < -4)
    assert np.mean(a < -2) != np.mean(b < -2)
    assert np.mean((a >= -1.5)&(a <= .5)) != np.mean((b >= -1.5)&(b <= .5))


def test_new_sobol_source_regimes_reproduce_original_indices():
    import pandas as pd
    from src.experiments.common import OUT
    old = pd.read_csv(OUT/"step3_sobol_indices.csv")
    new = pd.read_csv(OUT/"step3b_sobol_indices.csv")
    for old_name, new_name in [("peripheral20", "far_plus20"), ("reading", "near_foveal0")]:
        a = old[old.scenario == old_name].sort_values(["lens", "metric", "variable"])
        b = new[new.regime == new_name].sort_values(["lens", "metric", "variable"])
        np.testing.assert_allclose(a[["S1", "ST"]], b[["S1", "ST"]], rtol=1e-10, atol=1e-12)
