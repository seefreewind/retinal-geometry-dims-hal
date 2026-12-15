"""Independent 3-D vector-Snell homogeneous-index schematic-eye baseline.

Four Navarro-like refracting conics and a stop at the anterior lens vertex.
Indices are explicit monochromatic approximations, not a subject-specific fit.
Retina is a non-refracting biconic detector. Radii are positive magnitudes;
posterior sag points anteriorly: z = AL - sag. Q alone does not determine RPR.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq, root

from src.constants import MM_PER_M, N_AIR, N_VITREOUS


@dataclass(frozen=True)
class Retina:
    rx_mm: float = 12.0
    ry_mm: float = 12.0
    qx: float = 0.0
    qy: float = 0.0
    tilt_x_deg: float = 0.0  # dz/dx = tan(tilt_x); posterior pole stays fixed
    tilt_y_deg: float = 0.0
    asymmetry_mm_inv2: float = 0.0  # odd horizontal sag term, coefficient of x^3

    def __post_init__(self):
        if not np.all(np.isfinite(list(self.__dict__.values()))):
            raise ValueError("Retinal parameters must be finite")
        if min(self.rx_mm, self.ry_mm) <= 0:
            raise ValueError("Retinal radius magnitudes must be positive mm")

    def sag(self, x, y=0.0):
        """Anterior sag in mm; standard biconic, with independent x/y sections."""
        x, y = np.asarray(x), np.asarray(y)
        rad = 1 - (1 + self.qx) * (x / self.rx_mm)**2 - (1 + self.qy) * (y / self.ry_mm)**2
        if np.any(rad < 0):
            raise ValueError("Point outside real-valued biconic domain")
        return (x*x/self.rx_mm + y*y/self.ry_mm) / (1 + np.sqrt(rad))

    def z(self, x, y, al_mm):
        return (al_mm - self.sag(x, y)
                + np.tan(np.deg2rad(self.tilt_x_deg))*x
                + np.tan(np.deg2rad(self.tilt_y_deg))*y
                + self.asymmetry_mm_inv2*np.asarray(x)**3)

    def intersect_chief(self, direction, al_mm, origin=None):
        """Find first posterior intersection, before leaving biconic domain."""
        d = np.asarray(direction)
        origin = np.zeros(3) if origin is None else np.asarray(origin)
        upper = 2*al_mm / d[2]
        def residual(t):
            p = origin+t*d
            return p[2] - self.z(p[0], p[1], al_mm)
        grid = np.linspace(0, upper, 300)
        for a, b in zip(grid[:-1], grid[1:]):
            try:
                if residual(a)*residual(b) <= 0:
                    return origin+brentq(residual, a, b, xtol=1e-12)*d
            except ValueError:
                break
        raise ValueError("No posterior retinal intersection within valid domain")


def random_retina(seed: int, scale: float = 1.0) -> Retina:
    """Seeded smooth 3-D morphology samples; not a clinical population model."""
    if not 0 <= scale <= 1:
        raise ValueError("scale must be in [0, 1]")
    r = np.random.default_rng(seed)
    return Retina(rx_mm=12+r.uniform(-1, 1)*scale,
                  ry_mm=12+r.uniform(-1, 1)*scale,
                  qx=r.uniform(-0.6, 0.6)*scale, qy=r.uniform(-0.6, 0.6)*scale,
                  tilt_x_deg=r.uniform(-2, 2)*scale,
                  tilt_y_deg=r.uniform(-2, 2)*scale,
                  asymmetry_mm_inv2=r.uniform(-1e-4, 1e-4)*scale)


def unit(v):
    return np.asarray(v) / np.linalg.norm(v)


@dataclass
class ParametricEye:
    target_refraction_d: float = -3.0
    al_mm: float | None = None
    retina: Retina = field(default_factory=Retina)
    n_image: float = N_VITREOUS

    def __post_init__(self):
        if self.n_image <= N_AIR:
            raise ValueError("Require n_image > 1")
        if self.al_mm is None:
            # Vary only AL; never retune anterior optics across retinal groups.
            def error(al):
                self.al_mm = al
                return np.trace(self.refraction_matrix(0))/2-self.target_refraction_d
            self.al_mm = brentq(error, 18., 35., xtol=1e-10)
        if not np.isfinite(self.al_mm) or self.al_mm <= 0:
            raise ValueError("AL must be finite positive mm")

    @staticmethod
    def refract_surface(origin, direction, vertex, r, q, n_before, n_after):
        """Exact conic intersection and vector Snell law; all distances mm."""
        o, d = np.asarray(origin, dtype=float), unit(direction)
        o = o - np.array([0., 0., vertex])
        # Implicit conic x²+y²+(1+Q)z²-2Rz = 0.
        weight = np.array([1., 1., 1+q])
        a = np.sum(weight*d*d)
        b = 2*(np.sum(weight*o*d)-r*d[2])
        c = np.sum(weight*o*o)-2*r*o[2]
        roots = np.roots([a, b, c])
        real = [float(t.real) for t in roots if abs(t.imag) < 1e-10]
        if not real:
            raise ValueError("Ray misses equivalent surface")
        t = min(real, key=lambda t: abs((o+t*d)[2]))
        p = o+t*d
        normal = unit(np.array([-p[0], -p[1], r-(1+q)*p[2]]))
        eta = n_before/n_after
        tangent = eta*(d-np.dot(d, normal)*normal)
        if normal[2] < 0:
            normal = -normal
        return p+np.array([0., 0., vertex]), unit(tangent + np.sqrt(1-np.dot(tangent, tangent))*normal)

    def trace(self, origin, direction, cornea_only=False):
        """Navarro-like geometry; no GRIN, accommodation or dispersion."""
        surfaces = [(0., 7.72, -0.26, 1., 1.376),
                    (0.55, 6.5, 0., 1.376, 1.336),
                    (3.6, 10.2, -3.1316, 1.336, 1.42),
                    (7.6, -6., -1., 1.42, self.n_image)]
        p, d = origin, direction
        for vertex, r, q, n1, n2 in surfaces[:2] if cornea_only else surfaces:
            p, d = self.refract_surface(p, d, vertex, r, q, n1, n2)
        return p, d

    def chief_origin(self, direction):
        """Aim the incident chief ray through the physical stop (z=3.6 mm)."""
        def miss(xy):
            p, d = self.trace([*xy, 0.], direction, cornea_only=True)
            return (p + (3.6-p[2])/d[2]*d)[:2]
        solution = root(miss, -3.6*direction[:2]/direction[2])
        if not solution.success or np.linalg.norm(miss(solution.x)) > 1e-8:
            raise ArithmeticError("Chief-ray stop aiming failed")
        return np.array([*solution.x, 0.])

    def refraction_matrix(self, field_deg, azimuth_deg=0., pupil_step_mm=1e-3):
        """Infinitesimal-pupil corrective power tensor (D), no empirical RPR fit.

        Differential ray maps A=dx_retina/dx_pupil and B=dx_retina/d(angle).
        A - B F/1000 = 0 => F=1000 B^-1 A. Both coordinate planes are
        chief-normal, avoiding oblique-plane cosine/vertex-distance artefacts.
        """
        theta, phi = np.deg2rad([field_deg, azimuth_deg])
        d = np.array([np.sin(theta)*np.cos(phi), np.sin(theta)*np.sin(phi), np.cos(theta)])
        ex = unit(np.array([np.cos(theta)*np.cos(phi), np.cos(theta)*np.sin(phi), -np.sin(theta)]))
        ey = np.cross(d, ex)
        basis = np.column_stack([ex, ey])
        origin = self.chief_origin(d)
        last, chief = self.trace(origin, d)
        hit = self.retina.intersect_chief(chief, self.al_mm, last)
        out_x = unit(ex - chief*np.dot(ex, chief))
        out = np.column_stack([out_x, np.cross(chief, out_x)])
        def intercept(pupil, angle):
            p, v = self.trace(origin+basis@pupil, unit(d+basis@angle))
            t = np.dot(hit-p, chief)/np.dot(v, chief)
            return out.T@(p+t*v-hit)
        zero = np.zeros(2)
        a, b = np.zeros((2, 2)), np.zeros((2, 2))
        for j in range(2):
            dp = np.eye(2)[j]*pupil_step_mm
            da = np.eye(2)[j]*1e-5
            a[:, j] = (intercept(dp, zero)-intercept(-dp, zero))/(2*pupil_step_mm)
            b[:, j] = (intercept(zero, da)-intercept(zero, -da))/(2e-5)
        f = MM_PER_M*np.linalg.solve(b, a)
        if np.max(np.abs(f-f.T)) > 1e-4:
            raise ArithmeticError("Non-symmetric differential power tensor")
        # Rotate tangential/sagittal input basis to fixed field-horizontal/vertical.
        rot = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
        return rot@((f+f.T)/2)@rot.T
