"""OSA-normalized Zernike fits and through-focus diagnostics.

Phase OPD is actual minus reference OPL along inward rays. Clinical outgoing
wavefront W is its negative. Both signs are saved to avoid a hidden convention.
Zernike coefficients use the physical iris coordinates unless specified.
"""

from math import factorial
import numpy as np
from scipy.optimize import minimize_scalar, brentq

from src.constants import WAVELENGTH_MM
from src.metrics.optical_metrics import evaluate_system, fft_psf_mtf


def zernike(n, m, x, y):
    rho, phi = np.hypot(x, y), np.arctan2(y, x)
    mm = abs(m)
    radial = np.zeros_like(rho)
    for k in range((n-mm)//2+1):
        radial += ((-1)**k*factorial(n-k)/(factorial(k)*factorial((n+mm)//2-k)*factorial((n-mm)//2-k)))*rho**(n-2*k)
    angular = np.ones_like(rho) if m == 0 else (np.sin(mm*phi) if m < 0 else np.cos(mm*phi))
    return radial*angular*np.sqrt((n+1)*(1 if m == 0 else 2))


def fit_zernikes(result, pupil_radius_mm=2., max_order=6):
    valid = result.accepted
    xy = result.stop_xy_mm[valid]/pupil_radius_mm
    modes = [(n, m) for n in range(max_order+1) for m in range(-n, n+1, 2)]
    design = np.column_stack([zernike(n, m, xy[:, 0], xy[:, 1]) for n, m in modes])
    phase = np.linalg.lstsq(design, result.opd_mm[valid]*1000, rcond=None)[0]
    residual = result.opd_mm[valid]*1000-design@phase
    return {"phase_coefficients_um": dict(zip(modes, phase)),
            "clinical_coefficients_um": dict(zip(modes, -phase)),
            "fit_residual_rms_um": float(np.sqrt(np.mean(residual**2)))}


def through_focus(result, corrections_d=None):
    """Trial-lens phase at entrance plane; positive trial is a plus lens.

    A plus trial changes the propagating OPD by -F*r²/(2*1000), in mm.
    This diagnostic keeps amplitude and entrance mapping fixed. Final carrier
    optimization independently retraces each changed physical back surface.
    """
    corrections_d = np.linspace(-1., 1., 41) if corrections_d is None else np.asarray(corrections_d)
    r2 = np.sum(result.grid_xy_mm**2, axis=2)
    scores, mtf6 = [], []
    for correction in corrections_d:
        pupil = result.pupil*np.exp(-1j*np.pi*correction*r2/(1000*WAVELENGTH_MM))
        _, freq, mtf = fft_psf_mtf(pupil, result.sampling_mm, padding=2)
        band = (freq >= 6) & (freq <= 15)
        scores.append(np.mean(mtf[band]))
        mtf6.append(np.interp(6., freq, mtf))
    return corrections_d, np.asarray(scores), np.asarray(mtf6)


def axial_lsa(system, pupil_radius_mm=2.):
    """Longitudinal spherical aberration: edge minus paraxial axial intercept.

    mm is exact ray-intercept LSA. D is the corresponding entrance-equivalent
    longitudinal vergence difference, using transverse ray-height transfer.
    It is not the mean of local-Hessian powers.
    """
    center, basis, direction, source = system.aim()
    if source is not None:
        raise ValueError("LSA diagnostic requires an axial distant point")
    def at(x):
        p = (center+basis[:, 0]*x)[None, :]
        return system.trace(p, direction[None, :])
    edge_x = brentq(lambda x: at(x).stop_xy[0, 0]-pupil_radius_mm, 1., 4.)
    records = []
    for x in [.001, edge_x]:
        rays = at(x)
        p, d = rays.point[0], rays.direction[0]
        t = -p[0]/d[0]
        zfocus = p[2]+t*d[2]
        transfer = p[0]/x
        vergence = system.eye.n_image*1000*(1/(system.eye.al_mm-p[2])-1/(zfocus-p[2]))*transfer**2
        records.append((zfocus, vergence))
    return {"LSA_mm": float(records[1][0]-records[0][0]),
            "LSA_D": float(records[1][1]-records[0][1]),
            "entrance_pupil_radius_mm": float(edge_x),
            "paraxial_focus_z_mm": float(records[0][0]), "marginal_focus_z_mm": float(records[1][0])}
