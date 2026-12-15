"""Incoherent spectral PSF summation on one angular grid, preserving TCA."""
import copy
import numpy as np
from scipy.ndimage import map_coordinates

from src.eye_model.dispersion import ocular_indices, polycarbonate_index
from src.eye_model.finite_bundle import EyeLensSystem
from src.metrics.optical_metrics import evaluate_system


def spectral_system(system, wavelength_nm):
    result = copy.copy(system)
    result.eye, result.lens = copy.copy(system.eye), copy.copy(system.lens)
    result.indices = ocular_indices(wavelength_nm)
    result.eye.n_image = result.indices[-1]
    result.lens.n = polycarbonate_index(wavelength_nm, system.lens.config["common"]["refractive_index"])
    result.wavelength_mm = wavelength_nm*1e-6
    return result


def polychromatic_mtf(system, field_deg, grid_size):
    mono = evaluate_system(system, field_deg, grid_size=grid_size, compute_hessian=False)
    psf = np.zeros_like(mono.psf)
    size = psf.shape[0]
    yy, xx = np.indices(psf.shape, dtype=float)
    center = size//2
    for wave, weight in [(486.1, .18), (555., .68), (656.3, .14)]:
        z = evaluate_system(spectral_system(system, wave), field_deg, grid_size=grid_size,
                            compute_defocus=False, reference_geometry=mono.reference_geometry, remove_tilt=False)
        ratio = 555./wave
        registered = map_coordinates(z.psf, [(yy-center)*ratio+center, (xx-center)*ratio+center],
                                     order=3, mode="constant")*ratio**2
        registered = np.maximum(registered, 0.)
        registered /= registered.sum()
        psf += weight*registered
    psf /= psf.sum()
    otf = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(psf)))
    image = abs(otf)/abs(otf[center, center])
    scale = mono.sampling_mm/.000555*np.pi/180
    angle = np.linspace(0, 2*np.pi, 180, endpoint=False)
    r = mono.frequencies_cpd[:, None]/scale
    x, y = center+r*np.cos(angle), center+r*np.sin(angle)
    mtf = map_coordinates(image, [y.ravel(), x.ravel()], order=1).reshape(x.shape).mean(axis=1)
    band = (mono.frequencies_cpd >= 3) & (mono.frequencies_cpd <= 12)
    return mono.metrics["MTF_band"], float(np.trapezoid(mtf[band], mono.frequencies_cpd[band])/9.), psf
