"""Vectorized finite-pupil ray transport and exact geometric optical paths.

The sampling plane is normal to the incident field in air, before spectacles.
Each cell carries equal incident radiant energy (not equal post-stop area).
The physical, rotated iris clips the bundle; no lenslet is selected by fiat.
"""

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq, root


def normalize(x):
    return x/np.linalg.norm(x, axis=-1, keepdims=True)


def snell(d, normal, n1, n2, return_valid=False):
    normal = normalize(normal)
    cosine = np.sum(d*normal, axis=1)
    normal = normal*np.where(cosine < 0, -1., 1.)[:, None]
    cosine = np.abs(cosine)
    eta = n1/n2
    tangent = eta*(d-cosine[:, None]*normal)
    disc = 1-np.sum(tangent*tangent, axis=1)
    valid = disc > 0
    if np.any(~valid) and not return_valid:
        raise ValueError("Total internal reflection")
    ct = np.sqrt(np.maximum(disc, 1e-30))
    v = tangent+ct[:, None]*normal
    rs = ((n1*cosine-n2*ct)/(n1*cosine+n2*ct))**2
    rp = ((n1*ct-n2*cosine)/(n1*ct+n2*cosine))**2
    output = (normalize(v), np.where(valid, 1-(rs+rp)/2, 0.))
    return (*output, valid) if return_valid else output


def conic_intersection(p, d, vertex, radius, q, return_valid=False):
    o = p-np.array([0., 0., vertex])
    w = np.array([1., 1., 1+q])
    a = np.sum(w*d*d, axis=1)
    b = 2*(np.sum(w*o*d, axis=1)-radius*d[:, 2])
    c = np.sum(w*o*o, axis=1)-2*radius*o[:, 2]
    disc = b*b-4*a*c
    real = disc >= 0
    if np.any(~real) and not return_valid:
        raise ValueError("Ray misses conic")
    # Cancellation-safe quadratic roots, including the parabolic a=0 limit.
    safe_a = np.where(abs(a) > 1e-14, a, 1.)
    u = -.5*(b+np.copysign(np.sqrt(np.maximum(disc, 0)), b))
    t1 = u/safe_a
    t2 = np.divide(c, u, out=np.zeros_like(c), where=abs(u)>1e-20)
    choose = abs((o+t1[:, None]*d)[:, 2]) < abs((o+t2[:, None]*d)[:, 2])
    t = np.where(choose, t1, t2)
    t = np.where(abs(a) > 1e-14, t, -c/np.where(abs(b)>1e-20, b, 1.))
    hit = p+t[:, None]*d
    loc = hit-np.array([0., 0., vertex])
    normal = np.column_stack([-loc[:, 0], -loc[:, 1], radius-(1+q)*loc[:, 2]])
    valid = real & np.isfinite(t) & (t >= -1e-7)
    return (hit, normal, t, valid) if return_valid else (hit, normal, t)


def lens_intersection(p, d, lens, front):
    vertex = lens.front_vertex if front else lens.back_vertex
    t = (vertex-p[:, 2])/d[:, 2]
    for _ in range(20):
        hit = p+t[:, None]*d
        z, gx, gy, ids, _ = lens.surface(hit[:, :2], front)
        residual = hit[:, 2]-z
        if np.max(abs(residual)) < 2e-10:
            break
        denominator = d[:, 2]-gx*d[:, 0]-gy*d[:, 1]
        t -= residual/denominator
    else:
        raise ArithmeticError("Piecewise lens intersection did not converge")
    normal = np.column_stack([-gx, -gy, np.ones(len(p))])
    return hit, normal, t, ids


def rotation_matrix(gaze_x_deg=0., gaze_y_deg=0.):
    """Visual (outward, -z) axis follows gaze; y<0 is downward fixation.

    The inward light-propagation axis tilts in the opposite transverse direction.
    """
    x, y = np.deg2rad([-gaze_x_deg, -gaze_y_deg])
    ry = np.array([[np.cos(x), 0., np.sin(x)], [0., 1., 0.], [-np.sin(x), 0., np.cos(x)]])
    rx = np.array([[1., 0., 0.], [0., np.cos(y), np.sin(y)], [0., -np.sin(y), np.cos(y)]])
    return ry@rx


def axial_vergence(al, lens_front_radius):
    m = np.eye(2)
    for r, n1, n2, t in [(7.72, 1., 1.376, .55), (6.5, 1.376, 1.336, 3.05),
                          (lens_front_radius, 1.336, 1.42, 4.), (-6., 1.42, 1.336, al-7.6)]:
        m = np.array([[1., t/n2], [0., 1.]])@np.array([[1., 0.], [-(n2-n1)/r, 1.]])@m
    return 1000*m[0, 0]/m[0, 1]


@dataclass
class Transport:
    point: np.ndarray
    direction: np.ndarray
    opl_mm: np.ndarray
    transmission: np.ndarray
    stop_xy: np.ndarray
    lenslet_id: np.ndarray
    front_xy: np.ndarray
    valid: np.ndarray


class EyeLensSystem:
    def __init__(self, eye, lens, gaze_x_deg=0., gaze_y_deg=0.,
                 near_distance_mm=None, accomm_lag_D=0.):
        self.eye, self.lens = eye, lens
        self.indices = (1.376, 1.336, 1.42, eye.n_image)
        self.wavelength_mm = .000555
        self.rotation = rotation_matrix(gaze_x_deg, gaze_y_deg)
        self.center = np.array([0., 0., lens.common["rotation_center_mm"]])
        self.near_distance_mm = near_distance_mm
        if accomm_lag_D < 0 or (near_distance_mm is not None and near_distance_mm <= 50):
            raise ValueError("Require nonnegative lag and a near distance >50 mm")
        if near_distance_mm is None and accomm_lag_D != 0:
            raise ValueError("Accommodation lag requires a finite object distance")
        demand = 0. if near_distance_mm is None else 1000/near_distance_mm
        response = max(0., demand-accomm_lag_D)
        target = axial_vergence(eye.al_mm, 10.2)-response
        self.crystalline_front_radius = (10.2 if response == 0 else
            brentq(lambda r: axial_vergence(eye.al_mm, r)-target, 2., 15.))
        self.accomm_response_D = response

    def to_world(self, p):
        return (np.asarray(p)-self.center)@self.rotation.T+self.center

    def to_eye(self, p):
        return (p-self.center)@self.rotation+self.center

    def trace(self, starts, directions, initial_opl=None):
        p, d = np.atleast_2d(starts).copy(), np.atleast_2d(directions).copy()
        opl = np.zeros(len(p)) if initial_opl is None else initial_opl.copy()
        transmission = np.ones(len(p))
        valid = np.ones(len(p), dtype=bool)
        front_xy = ids = None
        for front, n1, n2 in [(True, 1., self.lens.n), (False, self.lens.n, 1.)]:
            hit, normal, t, owner = lens_intersection(p, d, self.lens, front)
            if np.any(t < -1e-8):
                raise ArithmeticError("Backward spectacle propagation")
            opl += n1*t
            d, factor = snell(d, normal, n1, n2)
            transmission *= factor
            p = hit
            if front:
                front_xy, ids = hit[:, :2].copy(), owner
        p, d = self.to_eye(p), d@self.rotation
        stop_xy = None
        nc, na, nl, nv = self.indices
        surfaces = [(0., 7.72, -.26, 1., nc), (.55, 6.5, 0., nc, na),
                    (3.6, self.crystalline_front_radius, -3.1316, na, nl),
                    (7.6, -6., -1., nl, nv)]
        for j, (vertex, radius, q, n1, n2) in enumerate(surfaces):
            if j == 2:
                stop_xy = (p+((3.6-p[:, 2])/d[:, 2])[:, None]*d)[:, :2]
            hit, normal, t, intersects = conic_intersection(p, d, vertex, radius, q, return_valid=True)
            valid &= intersects
            # Rays outside the optical body (usually already outside the iris)
            # are physically vignetted, never fabricated as transmitted rays.
            # Benign placeholders keep vectorized downstream geometry finite.
            hit[~valid] = [0., 0., vertex]
            normal[~valid] = [0., 0., 1.]
            d[~valid] = [0., 0., 1.]
            opl += n1*np.where(valid, t, 0.)
            d, factor, refracts = snell(d, normal, n1, n2, return_valid=True)
            valid &= refracts
            transmission *= factor
            transmission[~valid] = 0.
            p = hit
        return Transport(p, d, opl, transmission, stop_xy, ids, front_xy, valid)

    def aim(self, field_deg=0., azimuth_deg=0.):
        """Carrier-only aiming defines one common object and launch grid for all lenses."""
        from src.lens_model import SpectacleLens
        carrier = SpectacleLens("SV", self.lens.config, self.lens.back_radius_mm)
        carrier.n = self.lens.n  # preserve the actual wavelength during chief aiming
        saved = self.lens
        self.lens = carrier
        theta, phi = np.deg2rad([field_deg, azimuth_deg])
        d_eye = np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])
        d = d_eye@self.rotation.T
        ex_eye = np.array([np.cos(theta)*np.cos(phi), np.cos(theta)*np.sin(phi), -np.sin(theta)])
        ex = ex_eye@self.rotation.T
        ey = np.cross(d, ex)
        basis = np.column_stack([ex, ey])
        stop = self.to_world([0., 0., 3.6])
        center = stop-30*d
        source = None if self.near_distance_mm is None else stop-self.near_distance_mm*d
        def direction(p):
            return np.broadcast_to(d, p.shape).copy() if source is None else normalize(p-source)
        def miss(xy):
            p = (center+basis@xy)[None, :]
            return self.trace(p, direction(p)).stop_xy[0]
        try:
            solution = root(miss, [0., 0.])
            if not solution.success and np.linalg.norm(miss(solution.x)) > 1e-8:
                raise ArithmeticError("Carrier chief aiming failed")
            center += basis@solution.x
        finally:
            self.lens = saved
        return center, basis, d, source

    def retinal_intersections(self, result):
        p, d = result.point, result.direction
        t = .5*(self.eye.al_mm-p[:, 2])/d[:, 2]
        retina = self.eye.retina
        if hasattr(retina, "surface_z_gradient"):
            for _ in range(40):
                h = p+t[:, None]*d
                z, zx, zy = retina.surface_z_gradient(h[:, 0], h[:, 1], self.eye.al_mm)
                error = h[:, 2]-z
                if np.max(abs(error)) < 1e-10:
                    return h, t
                step = error/(d[:, 2]-zx*d[:, 0]-zy*d[:, 1])
                for _ in range(25):
                    trial = p+(t-step)[:, None]*d
                    bad = retina.domain_discriminant(trial[:, 0], trial[:, 1]) <= 1e-12
                    if not np.any(bad): break
                    step[bad] *= .5
                t -= step
            raise ArithmeticError("Native ellipsoid intersection failed")
        for _ in range(35):
            h = p+t[:, None]*d
            # Analytic biconic sag derivatives (the scalar Retina API is unchanged).
            x, y = h[:, 0], h[:, 1]
            cx, cy = 1/retina.rx_mm, 1/retina.ry_mm
            rad = 1-(1+retina.qx)*(cx*x)**2-(1+retina.qy)*(cy*y)**2
            if np.any(rad <= 0):
                raise ValueError("Bundle leaves real retinal biconic domain")
            s = np.sqrt(rad)
            numerator = cx*x*x+cy*y*y
            sag = numerator/(1+s)
            gx = 2*cx*x/(1+s)+numerator*(1+retina.qx)*cx*cx*x/(s*(1+s)**2)
            gy = 2*cy*y/(1+s)+numerator*(1+retina.qy)*cy*cy*y/(s*(1+s)**2)
            zx = -gx+np.tan(np.deg2rad(retina.tilt_x_deg))+3*retina.asymmetry_mm_inv2*x*x
            zy = -gy+np.tan(np.deg2rad(retina.tilt_y_deg))
            z = self.eye.al_mm-sag+np.tan(np.deg2rad(retina.tilt_x_deg))*x+np.tan(np.deg2rad(retina.tilt_y_deg))*y+retina.asymmetry_mm_inv2*x**3
            error = h[:, 2]-z
            if np.max(abs(error)) < 1e-10:
                break
            step = error/(d[:, 2]-zx*d[:, 0]-zy*d[:, 1])
            # A vertex-plane first guess can lie outside the real biconic at
            # high fields. Keep every Newton iterate inside the surface domain.
            for _ in range(25):
                trial = p+(t-step)[:, None]*d
                trial_rad = 1-(1+retina.qx)*(cx*trial[:, 0])**2-(1+retina.qy)*(cy*trial[:, 1])**2
                bad = trial_rad <= 1e-10
                if not np.any(bad):
                    break
                step[bad] *= .5
            t -= step
        else:
            raise ArithmeticError("Retinal intersection failed")
        return h, t


def calibrate_carrier_paraxial(eye, config):
    """Fit only rear base radius to zero axial infinitesimal retinal residual."""
    from src.lens_model import SpectacleLens
    def residual(radius):
        system = EyeLensSystem(eye, SpectacleLens("SV", config, radius))
        h = 1e-3
        starts = np.array([[h, 0., -25.], [-h, 0., -25.]])
        traced = system.trace(starts, np.tile([0., 0., 1.], (2, 1)))
        hit, _ = system.retinal_intersections(traced)
        return (hit[0, 0]-hit[1, 0])/(2*h)
    return brentq(residual, 50., 300., xtol=1e-10)


def calibrate_carrier(eye, config):
    """Common finite-pupil subjective focus: exact retrace, mean 6–15 cpd MTF.

    Historical configs without a calibration mode retain their paraxial behavior.
    Only the SV carrier rear radius is varied, once per eye and prescription.
    """
    radius = calibrate_carrier_paraxial(eye, config)
    mode = config["common"].get("carrier_calibration", "paraxial")
    if mode == "paraxial":
        return radius
    if mode != "best_mtf_6_15":
        raise ValueError("Unknown carrier calibration criterion")
    from scipy.optimize import minimize_scalar
    from src.lens_model import SpectacleLens
    from src.metrics.optical_metrics import evaluate_system
    def objective(r):
        system = EyeLensSystem(eye, SpectacleLens("SV", config, r))
        result = evaluate_system(system, grid_size=config["common"].get("calibration_grid_size", 193), fft_padding=2, compute_defocus=False)
        band = (result.frequencies_cpd >= 6) & (result.frequencies_cpd <= 15)
        return -float(np.mean(result.mtf[band]))
    solution = minimize_scalar(objective, bounds=(.85*radius, 1.1*radius), method="bounded",
                               options={"xatol": 2e-4})
    if not solution.success:
        raise ArithmeticError("Finite-pupil carrier optimization failed")
    return float(solution.x)
