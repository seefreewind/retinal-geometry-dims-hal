"""Gate 2b finite-focus and literature-surface checks; no efficacy claims."""

import copy
import numpy as np
import pytest

from src.constants import WAVELENGTH_MM
from src.eye_model import ParametricEye
from src.eye_model.finite_bundle import EyeLensSystem, calibrate_carrier, calibrate_carrier_paraxial, normalize
from src.lens_model import SpectacleLens, load_lenses
from src.metrics.optical_metrics import (evaluate_system, fft_psf_mtf, reference_sphere_opl,
                                         add_sv_attenuation)


@pytest.fixture(scope="module")
def setup():
    eye = ParametricEye()
    config = load_lenses()
    radius = calibrate_carrier(eye, config)
    lenses = {name: SpectacleLens(name, config, radius) for name in ["SV", "DIMS", "HAL"]}
    return eye, config, lenses


@pytest.fixture(scope="module")
def results(setup):
    eye, _, lenses = setup
    return {(angle, name): evaluate_system(EyeLensSystem(eye, lens), angle)
            for angle in [0., 15., 20., 25.] for name, lens in lenses.items()}


def test_sv_finite_focus_has_documented_nonzero_paraxial_refraction(setup):
    eye, config, lenses = setup
    lens = lenses["SV"]
    m = np.eye(2)
    # Independent [y,n*theta] transfer calculation from front vertex to retina.
    for r, n1, n2, distance in [
        (lens.front_radius_mm, 1., lens.n, config["common"]["center_thickness_mm"]),
        (lens.back_radius_mm, lens.n, 1., 12.),
        (7.72, 1., 1.376, .55), (6.5, 1.376, 1.336, 3.05),
        (10.2, 1.336, 1.42, 4.), (-6., 1.42, 1.336, eye.al_mm-7.6)
    ]:
        m = np.array([[1., distance/n2], [0., 1.]])@np.array([[1., 0.], [-(n2-n1)/r, 1.]])@m
    residual_d = 1000*m[0, 0]/m[0, 1]
    # Subjective finite-pupil focus intentionally replaces paraxial zero.
    assert .1 < residual_d < .8
    assert lens.back_radius_mm < calibrate_carrier_paraxial(eye, config)


@pytest.mark.parametrize("name", ["DIMS", "HAL"])
def test_central_four_mm_pupil_matches_sv(results, name):
    sv, z = results[0., "SV"], results[0., name]
    assert z.metrics["lenslet_energy_fraction"] == 0.
    assert z.metrics["n_rays"] > 700
    for key in ["D_mean_total", "F_myopic", "IQR_D_total", "MTF_6_cpd"]:
        assert z.metrics[key] == pytest.approx(sv.metrics[key], abs=1e-12)
    np.testing.assert_allclose(z.pupil, sv.pupil, atol=1e-12)
    np.testing.assert_allclose(z.psf, sv.psf, atol=1e-12)


def test_dims_twenty_degree_matched_local_add(results):
    dims, sv = results[20., "DIMS"], results[20., "SV"]
    # Compare SAME entrance cells; pooled carrier and lenslet means confound
    # lenslet power with the eye's pupil-dependent baseline aberration.
    mask = (dims.accepted & sv.accepted & (dims.lenslet_ids >= 0)
            & np.isfinite(dims.defocus_d) & np.isfinite(sv.defocus_d))
    increment = np.mean(dims.defocus_d[mask]-sv.defocus_d[mask])
    assert increment == pytest.approx(-3.50, abs=.6)
    # This is a conditional matched effect, NOT global mean subtraction.
    assert np.sum(mask) > 1000


def test_hal_conditional_spread_at_twenty_degrees(results):
    dims, hal = [results[20., name].metrics for name in ["DIMS", "HAL"]]
    assert hal["IQR_D_lenslet"] > dims["IQR_D_lenslet"]


def test_hal_conditional_spread_at_twenty_five_degrees(results):
    # Total mixture IQR is not a lenslet-depth-of-focus invariant: carrier
    # fraction differs between designs. Only conditional IQR isolates that issue.
    assert results[25., "HAL"].metrics["IQR_D_lenslet"] > results[25., "DIMS"].metrics["IQR_D_lenslet"]


@pytest.mark.parametrize("angle", [15., 20., 25.])
def test_treatment_mtf_normalization_and_signed_sv_comparison(results, angle):
    sv = results[angle, "SV"]
    for name in ["DIMS", "HAL"]:
        z = results[angle, name]
        add_sv_attenuation(z, sv)
        assert z.metrics["delta_MTF_6_cpd"] == pytest.approx(1-z.metrics["MTF_6_cpd"]/sv.metrics["MTF_6_cpd"])
        # At an SV OTF minimum a lenslet design can improve one frequency;
        # Gate 2b explicitly tests carrier contrast, not forced all-frequency loss.
        if angle == 25.:
            assert .03 < z.metrics["MTF_6_cpd"] < sv.metrics["MTF_6_cpd"]
        assert np.sum(z.psf) == pytest.approx(1., abs=1e-12)
        assert z.mtf[0] == 1.
        assert np.all((z.mtf >= 0) & (z.mtf <= 1+1e-12))
        assert z.metrics["n_defocus_rays"] > .995*z.metrics["n_rays"]


@pytest.mark.parametrize("name", ["SV", "DIMS", "HAL"])
def test_analytic_surface_normal_and_clear_zone(setup, name):
    _, _, lenses = setup
    lens = lenses[name]
    xy = np.array([[1., .2]]) if name == "SV" else lens.centers[[len(lens.centers)//2]]+[[.12, .15]]
    h = 1e-5
    _, gx, gy, _, _ = lens.surface(xy)
    for axis, analytic in [(0, gx), (1, gy)]:
        delta = np.eye(2)[axis]*h
        numeric = (lens.surface(xy+delta)[0]-lens.surface(xy-delta)[0])/(2*h)
        np.testing.assert_allclose(analytic, numeric, atol=1e-8)
    np.testing.assert_allclose(np.linalg.norm(lens.normals(xy), axis=1), 1.)
    _, _, _, owner, _ = lens.surface([[0., 0.], [2., 1.]])
    assert np.all(owner == -1)


def test_dims_pitch_fill_and_positive_cap_sign(setup):
    _, _, lenses = setup
    lens = lenses["DIMS"]
    a, pitch = lens.cap_radius, lens.spec["pitch_mm"]
    filling = np.pi*a*a/(np.sqrt(3)*pitch*pitch/2)
    assert filling == pytest.approx(.428, abs=.001)
    distance, _ = lens.tree.query(lens.centers, k=2)
    np.testing.assert_allclose(distance[:, 1], pitch)
    center = lens.centers[[0]]
    sv = lenses["SV"]
    assert lens.surface(center)[0][0] < sv.surface(center)[0][0]
    edge = center+[[a, 0.]]
    np.testing.assert_allclose(lens.surface(edge)[0], sv.surface(edge)[0], atol=1e-12)


def test_hal_source_table_and_explicit_minimal_layout_correction(setup):
    _, config, lenses = setup
    lens = lenses["HAL"]
    assert len(config["HAL"]["rings"]) == 11
    assert len(lens.centers) == sum(r["N"] for r in config["HAL"]["rings"])
    assert len(lens.centers) == 1018
    assert lens.spec["layout_policy"] == "minimum_radius_clearance"
    np.testing.assert_allclose([r["r_mm"] for r in config["HAL"]["rings"]],
                               [5., 7.3, 9.6, 11.9, 14.2, 16.7, 18.9, 21.1, 23.4, 25.7, 28.])
    np.testing.assert_allclose([r["A6_mm_inv5"] for r in config["HAL"]["rings"]],
                               [-.00844]*5+[-.00787, -.00758, -.00657, -.00626, -.00498, -.00448])
    changed = [r["ring"] for r in lens.ring_layout if r["r_effective_mm"] != r["r_source_mm"]]
    assert changed == [2, 3, 4]
    for r in config["HAL"]["rings"]:
        assert 1-(1+r["Q"])*lens.cap_radius**2/r["R_mm"]**2 > 0


@pytest.mark.parametrize("name,limits", [("DIMS", (.40, .45)), ("HAL", (.35, .42))])
def test_all_pair_nonoverlap_and_measured_fill(setup, name, limits):
    _, _, lenses = setup
    lens = lenses[name]
    report = lens.geometry_report()
    assert report["minimum_center_distance_mm"] > lens.spec["diameter_mm"]
    assert not lens.tree.query_pairs(lens.spec["diameter_mm"])
    assert limits[0] <= report["measured_union_fill"] <= limits[1]
    assert abs(report["measured_union_fill"]-report["theoretical_fill"]) < .002


def test_literal_table_incompatibility_is_detected_not_hidden(setup):
    from pathlib import Path
    literal = load_lenses(Path(__file__).parents[1]/"configs/lenses_literal_table.yaml")
    lens = SpectacleLens("HAL", literal)
    assert lens.tree.query(lens.centers, k=2)[0][:, 1].min() < 1.10
    assert len(lens.tree.query_pairs(1.10)) > 0


@pytest.mark.parametrize("ring", range(11))
def test_hal_a6_profile_continuity_and_smooth_decreasing_ray_power(setup, ring):
    _, _, lenses = setup
    lens = lenses["HAL"]
    idx = np.flatnonzero(lens.ring_index == ring)[0]
    rho = np.linspace(0., lens.cap_radius, 501)
    height, slope, power = lens.radial_profile(rho, idx)
    assert abs(height[-1]) < 1e-14
    assert height[0] < 0.
    assert slope[0] == 0.
    assert np.all(np.isfinite(power))
    assert np.all(np.diff(power) <= 1e-8)
    assert power[0] == pytest.approx(lens.adds[idx], abs=.02)
    # Independent central derivative verifies the A6 term's units and coefficient.
    h = 1e-5
    r = .3
    numerical = (lens.radial_profile(r+h, idx)[0]-lens.radial_profile(r-h, idx)[0])/(2*h)
    assert numerical == pytest.approx(lens.radial_profile(r, idx)[1], abs=1e-9)


def test_sv_gate_and_zernike_through_focus_consistency(setup, results):
    from src.metrics.wavefront import axial_lsa, fit_zernikes, through_focus
    eye, _, lenses = setup
    z = results[0., "SV"]
    fit = fit_zernikes(z)["clinical_coefficients_um"]
    assert .04 <= fit[4, 0] <= .12
    assert abs(z.metrics["D_mean_total"]) < .25
    assert z.metrics["F_myopic"] < .20
    assert z.metrics["MTF_6_cpd"] > .70
    assert z.metrics["MTF_6_cpd"] > results[15., "SV"].metrics["MTF_6_cpd"]
    lsa = axial_lsa(EyeLensSystem(eye, lenses["SV"]))
    mz = -4*np.sqrt(3)*fit[2, 0]/lsa["entrance_pupil_radius_mm"]**2
    assert abs(z.metrics["D_mean_total"]-mz) < .03
    trials, scores, _ = through_focus(z, [-.05, -.025, 0., .025, .05])
    assert abs(trials[np.argmax(scores)]) <= .025
    # Demonstrate why the historical Hessian average is not a focus estimate.
    assert abs(z.metrics["D_hessian_mean_total"]-mz) > .2


def test_hal_reading_fraction_conditional_spread_and_carrier_contrast(setup):
    eye, _, lenses = setup
    z = {n: evaluate_system(EyeLensSystem(eye, lenses[n], gaze_y_deg=-15.,
                                        near_distance_mm=400., accomm_lag_D=1.)) for n in ["DIMS", "HAL"]}
    hal, dims = z["HAL"].metrics, z["DIMS"].metrics
    assert .25 <= hal["f_lenslet"] <= .5
    assert hal["MTF_6_cpd"] > .03
    assert hal["IQR_D_lenslet"] > dims["IQR_D_lenslet"]


def test_hal_twenty_five_degree_fraction(results):
    assert .25 <= results[25., "HAL"].metrics["f_lenslet"] <= .5


def test_exact_reference_sphere_opl_and_path_invariance():
    p = np.array([[0., 0., 0.], [.5, 0., .1], [0., -.8, -.2]])
    target, n, radius = np.array([0., 0., 20.]), 1.336, 17.
    d = normalize(target-p)
    opl = 100.-n*np.linalg.norm(target-p, axis=1)
    reference = reference_sphere_opl(p, d, opl, target, radius, n)
    np.testing.assert_allclose(reference, 100.-n*radius, atol=1e-12)
    extended = reference_sphere_opl(p+.7*d, d, opl+n*.7, target, radius, n)
    np.testing.assert_allclose(extended, reference, atol=1e-12)


def test_diffraction_limited_circular_aperture_cpd_and_piston_tilt():
    n, radius = 257, 2.
    x = np.linspace(-2.5, 2.5, n)
    xx, yy = np.meshgrid(x, x)
    pupil = (xx*xx+yy*yy <= radius*radius).astype(complex)
    psf, frequency, mtf = fft_psf_mtf(pupil, x[1]-x[0], padding=2)
    cutoff = 2*radius/WAVELENGTH_MM*np.pi/180
    nu = frequency/cutoff
    analytic = np.where(nu <= 1, 2/np.pi*(np.arccos(np.clip(nu, 0, 1))-nu*np.sqrt(np.maximum(0, 1-nu*nu))), 0.)
    np.testing.assert_allclose(mtf, analytic, atol=.012)
    _, _, tilted = fft_psf_mtf(pupil*np.exp(1j*(1.3+2*xx-yy)), x[1]-x[0], padding=2)
    np.testing.assert_allclose(mtf, tilted, atol=1e-12)
    assert np.sum(psf) == pytest.approx(1.)


def test_gaze_pivot_and_physical_reading_accommodation(setup):
    eye, _, lenses = setup
    settings = dict(gaze_y_deg=-15., near_distance_mm=400., accomm_lag_D=1.)
    system = EyeLensSystem(eye, lenses["DIMS"], **settings)
    np.testing.assert_allclose(system.to_world(system.center), system.center)
    cornea = system.to_world([0., 0., 0.])
    assert cornea[1] < 0  # Downward gaze moves the cornea downward.
    np.testing.assert_allclose(system.rotation.T@system.rotation, np.eye(3), atol=1e-12)
    assert system.accomm_response_D == pytest.approx(1.5)
    assert system.crystalline_front_radius < 10.2
    z = evaluate_system(system, grid_size=193)
    assert z.metrics["lenslet_energy_fraction"] > .2
    with pytest.raises(ValueError):
        EyeLensSystem(eye, lenses["SV"], accomm_lag_D=1.)


@pytest.mark.parametrize("name", ["SV", "DIMS", "HAL"])
def test_wavefront_sampling_convergence(setup, results, name):
    eye, _, lenses = setup
    coarse = evaluate_system(EyeLensSystem(eye, lenses[name]), 25., grid_size=193)
    fine = results[25., name]
    assert abs(coarse.metrics["MTF_6_cpd"]-fine.metrics["MTF_6_cpd"]) < .02
    assert abs(coarse.metrics["D_mean_total"]-fine.metrics["D_mean_total"]) < .10
    assert abs(coarse.metrics["F_myopic"]-fine.metrics["F_myopic"]) < .02
    assert fine.metrics["max_smooth_phase_step_waves"] < .5


def test_unsupported_wavelength_is_rejected(setup):
    _, config, _ = setup
    modified = copy.deepcopy(config)
    modified["common"]["wavelength_nm"] = 650.
    with pytest.raises(ValueError):
        SpectacleLens("SV", modified)
