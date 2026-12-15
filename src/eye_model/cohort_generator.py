"""Anatomically coupled ellipsoids, with exact rigid NT tilt and no self-crossing.

The legacy Retina(R,Q) remains untouched. These are fitted posterior ellipsoid
surfaces, not a claim that the anterior globe is the same ellipsoid.
"""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.stats import norm, truncnorm, qmc
import yaml

from src.eye_model.parametric_eye import ParametricEye
from src.metrics.refraction import relative_peripheral_refraction


def load_cohort_config():
    return yaml.safe_load((Path(__file__).parents[2]/"configs/cohort.yaml").read_text())


@dataclass(frozen=True)
class EllipsoidRetina:
    ax_mm: float
    ay_mm: float
    az_mm: float
    theta_nt_deg: float = 0.

    def __post_init__(self):
        if not np.all(np.isfinite([self.ax_mm, self.ay_mm, self.az_mm, self.theta_nt_deg])) or min(self.ax_mm, self.ay_mm, self.az_mm) <= 0:
            raise ValueError("Finite positive semiaxes required")
        if abs(self.theta_nt_deg) > 15:
            raise ValueError("Posterior-cap tilt outside supported anatomical range")

    @property
    def rx_mm(self): return self.ax_mm**2/self.az_mm
    @property
    def ry_mm(self): return self.ay_mm**2/self.az_mm
    @property
    def qx(self): return (self.ax_mm/self.az_mm)**2-1
    @property
    def qy(self): return (self.ay_mm/self.az_mm)**2-1

    def quadratic(self):
        t = np.deg2rad(self.theta_nt_deg)
        rotation = np.array([[np.cos(t), 0., np.sin(t)], [0., 1., 0.], [-np.sin(t), 0., np.cos(t)]])
        matrix = rotation@np.diag([self.ax_mm**-2, self.ay_mm**-2, self.az_mm**-2])@rotation.T
        gradient_half = rotation[:, 2]/self.az_mm
        return matrix, gradient_half

    def domain_discriminant(self, x, y):
        a, g = self.quadratic()
        b = 2*(a[2, 0]*x+a[2, 1]*y+g[2])
        c = a[0, 0]*x*x+2*a[0, 1]*x*y+a[1, 1]*y*y+2*(g[0]*x+g[1]*y)
        return b*b-4*a[2, 2]*c

    def surface_z_gradient(self, x, y, al_mm):
        a, g = self.quadratic()
        x, y = np.asarray(x), np.asarray(y)
        b = 2*(a[2, 0]*x+a[2, 1]*y+g[2])
        c = a[0, 0]*x*x+2*a[0, 1]*x*y+a[1, 1]*y*y+2*(g[0]*x+g[1]*y)
        disc = b*b-4*a[2, 2]*c
        if np.any(disc <= 0):
            raise ValueError("Outside single-valued posterior ellipsoid cap")
        # Posterior root, cancellation safe near the anchored foveal vertex.
        t = -2*c/(b+np.sqrt(disc))
        gz = a[2, 0]*x+a[2, 1]*y+a[2, 2]*t+g[2]
        gx = -(a[0, 0]*x+a[0, 1]*y+a[0, 2]*t+g[0])/gz
        gy = -(a[1, 0]*x+a[1, 1]*y+a[1, 2]*t+g[1])/gz
        return al_mm+t, gx, gy

    def z(self, x, y, al_mm):
        return self.surface_z_gradient(x, y, al_mm)[0]

    def sag(self, x, y=0.):
        return -self.z(x, y, 0.)

    def intersect_chief(self, direction, al_mm, origin=None):
        origin = np.zeros(3) if origin is None else np.asarray(origin)
        d = np.asarray(direction)
        p = origin-np.array([0., 0., al_mm])
        a, g = self.quadratic()
        roots = np.roots([d@a@d, 2*(p@a@d+g@d), p@a@p+2*g@p])
        good = [v.real for v in roots if abs(v.imag) < 1e-9 and v.real >= 0]
        if not good:
            raise ValueError("Chief ray misses posterior ellipsoid")
        return origin+max(good)*d


def retina_from_rq(rx, qx, vertical_ratio=1., tilt=0.):
    az = rx/(1+qx)
    ax = rx/np.sqrt(1+qx)
    return EllipsoidRetina(ax, ax*vertical_ratio, az, tilt)


def generate_cohort(n=None, config=None):
    c = load_cohort_config() if config is None else config
    n = c["n_eyes"] if n is None else n
    p, seed = c["retina"], c["seed"]
    samples = qmc.LatinHypercube(5, seed=seed).random(n)
    rng = np.random.default_rng(seed+1)
    rows = []
    for i, u in enumerate(samples):
        sr = c["sr_range_d"][0]+np.ptp(c["sr_range_d"])*u[0]
        tries = 0
        while True:
            z = norm.ppf(np.clip(u[1:4], 1e-8, 1-1e-8))
            rx = p["rx_intercept_mm"]+p["rx_sr_slope_mm_per_d"]*sr+p["rx_sd_mm"]*z[0]
            qx = p["qx_intercept"]+p["qx_sr_slope_per_d"]*sr+p["qx_sd"]*(p["rx_qx_correlation"]*z[0]+np.sqrt(1-p["rx_qx_correlation"]**2)*z[1])
            tilt = truncnorm.ppf(u[4], p["tilt_bounds_deg"][0]/p["tilt_sd_deg"], p["tilt_bounds_deg"][1]/p["tilt_sd_deg"], scale=p["tilt_sd_deg"])
            if p["rx_bounds_mm"][0] < rx < p["rx_bounds_mm"][1] and p["qx_bounds"][0] < qx < p["qx_bounds"][1]:
                retina = retina_from_rq(rx, qx, np.exp(p["vertical_axis_log_sd"]*z[2]), tilt)
                axes = [retina.ax_mm, retina.ay_mm, retina.az_mm]
                if min(axes) >= p["semiaxis_bounds_mm"][0] and max(axes) <= p["semiaxis_bounds_mm"][1]:
                    break
            tries += 1
            u[1:4] = rng.uniform(size=3)  # SR stratum retained; no optical-outcome filtering.
        eye = ParametricEye(target_refraction_d=sr, retina=retina)
        r25 = [relative_peripheral_refraction(eye, a)[0] for a in [-25., 25.]]
        r30 = [relative_peripheral_refraction(eye, a)[0] for a in [-30., 30.]]
        mean = float(r25[1])  # fixed +25 degree primary; bilateral mean retained.
        rows.append(dict(eye_id=i, sr_d=float(sr), al_mm=eye.al_mm,
                         ax_mm=retina.ax_mm, ay_mm=retina.ay_mm, az_mm=retina.az_mm,
                         rx_mm=retina.rx_mm, ry_mm=retina.ry_mm, qx=retina.qx, qy=retina.qy,
                         theta_nt_deg=retina.theta_nt_deg, shape_ratio=retina.az_mm/retina.ax_mm,
                         bare_rpr_minus25_D=float(r25[0]), bare_rpr_plus25_D=float(r25[1]),
                         bare_rpr25_D=mean, bare_rpr25_bilateral_D=float(np.mean(r25)),
                         bare_rpr30_D=float(r30[1]), bare_rpr30_bilateral_D=float(np.mean(r30)),
                         rpr_group="hyperopic" if mean > .5 else ("myopic" if mean < -.5 else "near_emmetropic"),
                         anatomical_resamples=tries))
    return rows


def eye_from_row(row):
    return ParametricEye(target_refraction_d=float(row["sr_d"]), al_mm=float(row["al_mm"]),
                         retina=EllipsoidRetina(*[float(row[k]) for k in ["ax_mm", "ay_mm", "az_mm", "theta_nt_deg"]]))
