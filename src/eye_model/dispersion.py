"""Anchored spectral sanity model, not a new fitted polychromatic eye.

Ocular Cauchy slopes use the Abbe numbers reported by visisipy NavarroMaterials.
Polycarbonate: Sultanova et al. 2009, Sellmeier n²=1+1.4182*l²/(l²-.021304).
All n are offset-anchored at 555 nm to preserve Gate 2b exactly.
"""
import numpy as np

OCULAR_ABBE = (53.049630674367904, 48.49905307541748, 46.3823857404518, 49.685360416317124)
BASE_INDICES = (1.376, 1.336, 1.42, 1.336)


def ocular_indices(wavelength_nm):
    wave = wavelength_nm/1000
    denominator = 1/.4861**2-1/.6563**2
    return tuple(n+(n-1)/v/denominator*(1/wave**2-1/.555**2) for n, v in zip(BASE_INDICES, OCULAR_ABBE))


def polycarbonate_index(wavelength_nm, n555=1.586):
    def sellmeier(lam):
        return np.sqrt(1+1.4182*lam**2/(lam**2-.021304))
    return float(n555+sellmeier(wavelength_nm/1000)-sellmeier(.555))
