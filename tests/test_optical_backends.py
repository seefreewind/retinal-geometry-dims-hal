"""Optional independent engine checks; core works without either optical library."""

import numpy as np
import pytest

from src.eye_model import ParametricEye


@pytest.mark.parametrize("field_deg", [0., 20., 35.])
def test_vector_trace_matches_optiland(field_deg):
    pytest.importorskip("optiland")
    from optiland import optic
    from optiland.materials import IdealMaterial
    from optiland.rays import RealRays

    system = optic.Optic()
    system.surfaces.add(index=0, radius=np.inf, thickness=np.inf)
    system.surfaces.add(index=1, radius=7.72, conic=-.26, thickness=.55, material=IdealMaterial(1.376))
    system.surfaces.add(index=2, radius=6.5, thickness=3.05, material=IdealMaterial(1.336))
    system.surfaces.add(index=3, radius=10.2, conic=-3.1316, thickness=4., material=IdealMaterial(1.42), is_stop=True)
    system.surfaces.add(index=4, radius=-6., conic=-1., thickness=17.6, material=IdealMaterial(1.336))
    eye = ParametricEye()
    theta = np.deg2rad(field_deg)
    direction = np.array([np.sin(theta), 0., np.cos(theta)])
    origin = eye.chief_origin(direction)
    for offset in [[0., 0., 0.], [.2, .3, 0.], [-.2, -.3, 0.]]:
        start = origin+offset-direction*2.
        rays = RealRays(*[np.array([v]) for v in [*start, *direction, 1., .555]])
        system.surfaces.trace(rays, skip=1)
        p, d = eye.trace(start, direction)
        actual = np.array([rays.x[0], rays.y[0], rays.z[0], rays.L[0], rays.M[0], rays.N[0]])
        np.testing.assert_allclose(actual, np.r_[p, d], atol=1e-9, rtol=1e-9)


def test_visisipy_optiland_backend_smoke():
    visisipy = pytest.importorskip("visisipy")
    visisipy.set_backend("optiland")
    model = visisipy.EyeModel()
    model.build()
    result = visisipy.analysis.refraction(model, field_coordinate=(0., 0.), wavelength=.543,
                                         sampling=32, pupil_diameter=1., use_higher_order_aberrations=False)
    assert np.isfinite(result.M)
    assert abs(result.J0) < 1e-6
    assert abs(result.J45) < 1e-6
