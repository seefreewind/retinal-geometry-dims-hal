import numpy as np
import pytest

from src.eye_model import ParametricEye, Retina
from src.eye_model.cohort_generator import EllipsoidRetina, generate_cohort
from src.eye_model.dispersion import ocular_indices, polycarbonate_index, BASE_INDICES
from src.eye_model.finite_bundle import EyeLensSystem, calibrate_carrier
from src.lens_model import SpectacleLens, load_lenses
from src.metrics.optical_metrics import evaluate_system, add_sv_attenuation
from src.metrics.refraction import relative_peripheral_refraction
from src.experiments.sobol import saltelli_design, sobol_indices


def test_native_ellipsoid_mapping_and_legacy_sag_equivalence():
    e = EllipsoidRetina(12., 11.5, 13.)
    assert e.rx_mm == pytest.approx(144/13)
    assert e.qx == pytest.approx((12/13)**2-1)
    legacy = Retina(e.rx_mm, e.ry_mm, e.qx, e.qy)
    x, y = np.array([0., 2., -4.]), np.array([0., 1., 3.])
    np.testing.assert_allclose(e.z(x, y, 25), legacy.z(x, y, 25), atol=1e-12)


@pytest.mark.parametrize("field", [20., 30.])
def test_anatomical_prolate_stretch_increases_hyperopic_rpr(field):
    retinas = [EllipsoidRetina(12., 12., az) for az in [10., 11., 12., 13., 14.]]
    assert np.all(np.diff([r.rx_mm for r in retinas]) < 0)
    assert np.all(np.diff([r.qx for r in retinas]) < 0)
    rpr = [relative_peripheral_refraction(ParametricEye(retina=r), field)[0] for r in retinas]
    assert np.all(np.diff(rpr) > 0)


def test_tilt_is_exact_rotated_ellipsoid_not_sag_shear():
    r = EllipsoidRetina(12., 11.6, 13., 4.)
    x, y = np.array([0., 2., -3.]), np.array([0., 1., 2.])
    z, gx, gy = r.surface_z_gradient(x, y, 25.)
    a, g = r.quadratic()
    p = np.column_stack([x, y, z-25.])
    np.testing.assert_allclose(np.einsum("ni,ij,nj->n", p, a, p)+2*p@g, 0., atol=1e-12)
    assert r.z(0., 0., 25.) == 25.
    h = 1e-5
    np.testing.assert_allclose((r.z(x+h, y, 25)-r.z(x-h, y, 25))/(2*h), gx, atol=1e-8)
    assert r.z(3., 0., 25.) != r.z(-3., 0., 25.)


def test_cohort_seed_bounds_and_axial_refraction():
    a, b = generate_cohort(12), generate_cohort(12)
    assert a == b
    for row in a:
        assert -6 < row["sr_d"] < -1
        assert -5 <= row["theta_nt_deg"] <= 5
        assert min(row[k] for k in ["ax_mm", "ay_mm", "az_mm"]) >= 8
        from src.eye_model.cohort_generator import eye_from_row
        e = eye_from_row(row)
        assert abs(np.trace(e.refraction_matrix(0))/2-row["sr_d"]) < .05


def test_spectral_anchor_and_normal_dispersion():
    np.testing.assert_allclose(ocular_indices(555), BASE_INDICES, atol=1e-15)
    assert polycarbonate_index(555) == pytest.approx(1.586)
    assert np.all(np.array(ocular_indices(486.1)) > ocular_indices(555))
    assert np.all(np.array(ocular_indices(656.3)) < ocular_indices(555))
    assert polycarbonate_index(486.1) > polycarbonate_index(555) > polycarbonate_index(656.3)


def test_band_window_partition_and_fast_metric_matches_historical_limit():
    e, c = ParametricEye(), load_lenses()
    radius = calibrate_carrier(e, c)
    s = EyeLensSystem(e, SpectacleLens("HAL", c, radius))
    full = evaluate_system(s, 25., grid_size=97, fft_padding=2)
    fast = evaluate_system(s, 25., grid_size=97, fft_padding=2, compute_hessian=False)
    assert abs(full.metrics["D_mean_total"]-fast.metrics["D_mean_total"]) < .02
    assert fast.metrics["F_moderate"]+fast.metrics["F_excessive"] == pytest.approx(fast.metrics["F_myopic"])
    assert 0 <= fast.metrics["MTF_band"] <= 1
    add_sv_attenuation(fast, fast)
    assert fast.metrics["delta_F_myopic"] == 0.
    assert fast.metrics["delta_MTF_rel"] == 0.


def test_native_eye_individual_best_focus_consistency():
    from src.metrics.wavefront import through_focus
    e = ParametricEye(target_refraction_d=-4., retina=EllipsoidRetina(12., 11.8, 13., 3.))
    c = load_lenses()
    c["common"]["calibration_grid_size"] = 97
    r = calibrate_carrier(e, c)
    z = evaluate_system(EyeLensSystem(e, SpectacleLens("SV", c, r)), grid_size=97, compute_hessian=False)
    trial, score, _ = through_focus(z, [-.05, 0., .05])
    assert abs(trial[np.argmax(score)]) <= .05


def test_sobol_ishigami_ground_truth_and_variance_consistency():
    x = saltelli_design([[-np.pi, np.pi]]*3, 8192)
    y = np.sin(x[..., 0])+7*np.sin(x[..., 1])**2+.1*x[..., 2]**4*np.sin(x[..., 0])
    first, total, ci = sobol_indices(y, bootstrap=100)
    np.testing.assert_allclose(first, [.3139, .4424, 0.], atol=.025)
    np.testing.assert_allclose(total, [.5576, .4424, .2437], atol=.025)
    assert first.sum() <= 1.
    # At finite N, the zero-interaction second input can differ by a few 1e-7.
    # Test the theoretical ordering within estimator uncertainty; do not clip it.
    assert np.all(total+1e-5 >= first)
    assert np.all(ci[1] >= ci[0])


def test_rays_missing_ocular_body_are_vignetted_not_fabricated():
    c = load_lenses()
    system = EyeLensSystem(ParametricEye(), SpectacleLens("SV", c))
    rays = system.trace(np.array([[0., 0., -25.], [12., 0., -25.]]), np.tile([0., 0., 1.], (2, 1)))
    assert rays.valid[0]
    assert not rays.valid[1]
    assert rays.transmission[1] == 0.


def test_holm_adjustment_and_dependent_eye_bootstrap_units():
    from src.experiments.cohort_statistics import holm, bootstrap_summary
    np.testing.assert_allclose(holm([.01, .03, .04]), [.03, .06, .06])
    x = np.arange(10.)
    indices = np.random.default_rng(123).integers(0, 10, (20, 10))
    a, b = bootstrap_summary(x, indices), bootstrap_summary(x+2, indices)
    np.testing.assert_allclose(b[:, 0]-a[:, 0], 2.)
    np.testing.assert_allclose(b[:, 1], a[:, 1])
