"""Independent paraxial, Snell, symmetry and geometry regression checks."""

import numpy as np
import pytest
import yaml
from pathlib import Path

from src.constants import WAVELENGTH_MM, WAVELENGTH_NM
from src.eye_model import ParametricEye, Retina, random_retina
from src.metrics.refraction import power_vector, relative_peripheral_refraction as rpr


def axial_abcd_refraction(al):
    """Independent first-order [height(mm), n*angle] matrix calculation."""
    matrix = np.eye(2)
    for radius, n1, n2, thickness in [
        (7.72, 1., 1.376, .55), (6.5, 1.376, 1.336, 3.05),
        (10.2, 1.336, 1.42, 4.), (-6., 1.42, 1.336, al-7.6)
    ]:
        refract = np.array([[1., 0.], [-(n2-n1)/radius, 1.]])
        translate = np.array([[1., thickness/n2], [0., 1.]])
        matrix = translate@refract@matrix
    return 1000*matrix[0, 0]/matrix[0, 1]


@pytest.mark.parametrize("target", [-6., -3., 0., 2.])
def test_axial_accuracy_and_independent_abcd(target):
    eye = ParametricEye(target_refraction_d=target)
    assert abs(power_vector(eye.refraction_matrix(0))[0]-target) < .05
    assert abs(axial_abcd_refraction(eye.al_mm)-target) < 1e-4


def test_explicit_al_overrides_target_and_defocus_sign():
    emmetropic = ParametricEye(target_refraction_d=0.)
    # Longer retina-to-optics distance: focus anterior, myopia. Shorter: hyperopia.
    longer = ParametricEye(al_mm=emmetropic.al_mm+1)
    shorter = ParametricEye(al_mm=emmetropic.al_mm-1)
    assert power_vector(longer.refraction_matrix(0))[0] < 0
    assert power_vector(shorter.refraction_matrix(0))[0] > 0
    assert axial_abcd_refraction(longer.al_mm) < 0
    assert axial_abcd_refraction(shorter.al_mm) > 0


@pytest.mark.parametrize("angle", [5, 10, 20, 30, 35])
def test_q_only_posterior_elongation_shifts_rpr_myopically(angle):
    # Lower Q at fixed R lowers anterior sag, moving peripheral retina posteriorly.
    # This is not equivalent to reducing the vertex radius (which increases sag).
    values = [rpr(ParametricEye(retina=Retina(qx=q, qy=q)), angle)[0]
              for q in [.8, 0., -.8]]
    assert values[0] > values[1] > values[2]


def test_presets_signs_and_equal_axial_lengths():
    cfg = yaml.safe_load((Path(__file__).parents[1]/"configs/eye.yaml").read_text())
    eyes = {key: ParametricEye(**cfg["eye"], retina=Retina(**p)) for key, p in cfg["retinas"].items()}
    assert np.ptp([eye.al_mm for eye in eyes.values()]) < 1e-9
    for angle in range(5, 36, 5):
        o, s, p = [rpr(eyes[key], angle)[0] for key in ["Oblate", "Spherical", "Prolate"]]
        assert o > s > p
        assert o > 0 > p
    for eye in eyes.values():
        np.testing.assert_allclose(rpr(eye, 0), 0, atol=1e-12)


def test_units_and_sphero_cylinder_vector():
    assert WAVELENGTH_NM == 555.
    assert WAVELENGTH_MM == pytest.approx(.000555)
    eye = ParametricEye(al_mm=25.)
    assert 24 < eye.al_mm < 27
    assert power_vector(eye.refraction_matrix(0))[0] == pytest.approx(axial_abcd_refraction(25.), abs=1e-4)
    # S=-2,C=-2,axis=0 => Fxx=-2,Fyy=-4 => M=-3,J0=+1.
    np.testing.assert_allclose(power_vector([[-2., 0.], [0., -4.]]), [-3., 1., 0.])
    np.testing.assert_allclose(power_vector([[-3., 1.], [1., -3.]]), [-3., 0., 1.])


def test_symmetry_rotation_and_differential_convergence():
    eye = ParametricEye()
    horizontal = eye.refraction_matrix(30)
    vertical = eye.refraction_matrix(30, 90)
    diagonal = power_vector(eye.refraction_matrix(30, 45))
    assert abs(horizontal[0, 1]) < 1e-8
    np.testing.assert_allclose(np.diag(vertical), np.diag(horizontal)[::-1], atol=1e-6)
    assert abs(diagonal[1]) < 1e-6
    assert diagonal[2] == pytest.approx(power_vector(horizontal)[1], abs=1e-6)
    np.testing.assert_allclose(horizontal, eye.refraction_matrix(-30), atol=1e-6)
    np.testing.assert_allclose(horizontal, eye.refraction_matrix(30, pupil_step_mm=.0005), atol=1e-4)


def test_snell_law_surface_intersection_and_ray_norm():
    origin, direction = np.array([.7, .3, -1.]), np.array([0., 0., 1.])
    point, refracted = ParametricEye.refract_surface(origin, direction, 0., 7.72, -.26, 1., 1.376)
    normal = np.array([-point[0], -point[1], 7.72-.74*point[2]])
    normal /= np.linalg.norm(normal)
    assert np.linalg.norm(refracted) == pytest.approx(1.)
    np.testing.assert_allclose(np.cross(direction, normal), 1.376*np.cross(refracted, normal), atol=1e-12)
    assert point[0]**2+point[1]**2+.74*point[2]**2-2*7.72*point[2] == pytest.approx(0., abs=1e-12)


def test_independent_biconic_radii_and_asymmetry():
    retina = Retina(rx_mm=11., ry_mm=14., qx=.2, qy=-.5, tilt_x_deg=1., asymmetry_mm_inv2=1e-4)
    assert retina.sag(2., 0.) > retina.sag(0., 2.)
    assert retina.z(2., 0., 25.) != retina.z(-2., 0., 25.)
    eye = ParametricEye(retina=retina)
    assert abs(rpr(eye, 30)[0]-rpr(eye, -30)[0]) > .01
    assert eye.retina.z(0., 0., eye.al_mm) == eye.al_mm


def test_random_retina_reproducibility_and_domains():
    assert random_retina(42) == random_retina(42)
    assert random_retina(42) != random_retina(43)
    assert random_retina(42, 0.) == Retina()
    assert np.all(np.isfinite(rpr(ParametricEye(retina=random_retina(42)), 35, 25)))
    with pytest.raises(ValueError):
        Retina(rx_mm=-1.)
    with pytest.raises(ValueError):
        Retina().sag(20.)
    with pytest.raises(ValueError):
        ParametricEye(al_mm=-25.)
