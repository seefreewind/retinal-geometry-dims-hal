"""Finite-pupil longitudinal defocus and scalar generalized-pupil PSF/MTF.

OPL is integrated exactly between analytic refracting surfaces (n * length).
The FFT is scalar, monochromatic, local/isoplanatic diffraction, not a full
vector high-NA diffraction calculation. No Zernike truncation or phase wrapping
is applied before constructing the complex pupil. Tilt/piston removal changes
image registration, not the optical blur. Units are mm, D, and cycles/degree.

The historical differential-curvature tensor is n' * 1000 * (I/Lret - K),
pulled back by J.T @ F_image @ J. It is retained as a diagnostic, NOT as
Gate 2b's primary longitudinal dose. The primary secant estimate is
D=n'*1000*(delta_u + delta_q/Lret).dot(delta_q)/|delta_x_entrance|^2.
Its axis is the carrier chief or the traced lenslet vertex ray; axial symmetry
reduces it to the ordinary ray-height/ray-slope axial-intercept vergence.
The historical Hessian estimate is retained only as a diagnostic. Gate 2b's
primary D is a ray-slope/secant longitudinal power about the carrier chief or
the corresponding lenslet's vertex ray. These are distinct in spherical
aberration: an area mean of local Hessians is NOT Zernike defocus.
"""

from dataclasses import dataclass
import numpy as np
from scipy.ndimage import map_coordinates

from src.constants import WAVELENGTH_MM
from src.eye_model.finite_bundle import normalize


@dataclass
class OpticalResult:
    metrics: dict
    frequencies_cpd: np.ndarray
    mtf: np.ndarray
    psf: np.ndarray
    opd_mm: np.ndarray
    pupil: np.ndarray
    defocus_d: np.ndarray
    lenslet_ids: np.ndarray
    accepted: np.ndarray
    grid_xy_mm: np.ndarray
    sampling_mm: float
    image_defocus_d: np.ndarray
    reference_opl_mm: np.ndarray
    stop_xy_mm: np.ndarray
    front_xy_mm: np.ndarray
    hessian_defocus_d: np.ndarray
    hessian_image_defocus_d: np.ndarray
    reference_geometry: tuple


def weighted_quantile(values, quantiles, weights):
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cumulative = (np.cumsum(w)-w/2)/np.sum(w)
    return np.interp(quantiles, cumulative, v)


def reference_sphere_opl(points, directions, opl_mm, target, radius_mm, n_image):
    """Exact signed geometric continuation to the near reference-sphere root."""
    delta = points-target
    projection = np.sum(delta*directions, axis=1)
    discriminant = projection**2-(np.sum(delta*delta, axis=1)-radius_mm**2)
    if np.any(discriminant <= 0):
        raise ValueError("Ray misses image reference sphere")
    sphere_t = -projection-np.sqrt(discriminant)
    return opl_mm+n_image*sphere_t


def fft_psf_mtf(pupil, sampling_mm, wavelength_mm=WAVELENGTH_MM, padding=4, frequencies=None):
    """Unit-energy PSF and radial OTF modulus, using the entrance angular scale.

    Angular PSF sample = lambda / (N_fft * entrance_dx) rad.
    One OTF lag = entrance_dx / lambda * pi/180 cycles per degree.
    There is no assumed 17-mm image-space focal length in this conversion.
    """
    n = pupil.shape[0]
    if pupil.shape != (n, n) or padding < 2:
        raise ValueError("Square pupil and >=2 zero padding required")
    size = int(padding*n)
    padded = np.zeros((size, size), dtype=complex)
    begin = (size-n)//2
    padded[begin:begin+n, begin:begin+n] = pupil
    amplitude = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(padded)))
    psf = abs(amplitude)**2
    psf /= np.sum(psf)
    otf = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(psf)))
    mtf2 = abs(otf)/abs(otf[size//2, size//2])
    frequencies = np.arange(0., 60.001, .25) if frequencies is None else np.asarray(frequencies)
    scale = sampling_mm/wavelength_mm*np.pi/180
    angles = np.linspace(0., 2*np.pi, 180, endpoint=False)
    radius = frequencies[:, None]/scale
    x = size//2+radius*np.cos(angles)
    y = size//2+radius*np.sin(angles)
    radial = np.mean(map_coordinates(mtf2, [y.ravel(), x.ravel()], order=1, mode="constant").reshape(x.shape), axis=1)
    radial[0] = 1.
    return psf, frequencies, radial


def evaluate_system(system, field_deg=0., azimuth_deg=0., grid_size=None,
                    pupil_diameter_mm=None, fft_padding=None, compute_defocus=True,
                    compute_hessian=True, reference_geometry=None, remove_tilt=True):
    common = system.lens.common
    grid_size = common["grid_size"] if grid_size is None else grid_size
    pupil_diameter_mm = common["pupil_diameter_mm"] if pupil_diameter_mm is None else pupil_diameter_mm
    fft_padding = common["fft_padding"] if fft_padding is None else fft_padding
    if grid_size < 31 or grid_size % 2 != 1:
        raise ValueError("Use an odd grid >=31; 257 recommended for wave optics")
    center, basis, d0, source = system.aim(field_deg, azimuth_deg)
    # Entrance pupil is enlarged by corneal refraction, with oblique projection.
    # Bounds are deliberately padded, then verified after physical iris clipping.
    span = pupil_diameter_mm*1.7
    axis = np.linspace(-span/2, span/2, grid_size)
    xx, yy = np.meshgrid(axis, axis)
    xy = np.column_stack([xx.ravel(), yy.ravel()])
    starts = center+xy@basis.T
    def launch(p):
        if source is None:
            return np.broadcast_to(d0, p.shape).copy(), np.zeros(len(p))
        vector = p-source
        return normalize(vector), np.linalg.norm(vector, axis=1)
    directions, initial = launch(starts)
    rays = system.trace(starts, directions, initial)
    if source is not None:
        # Point-source inverse-square irradiance projected onto launch cells.
        distance = np.linalg.norm(starts-source, axis=1)
        rays.transmission *= (np.linalg.norm(center-source)/distance)**2*(directions@d0)
    accepted = ((np.linalg.norm(rays.stop_xy, axis=1) <= pupil_diameter_mm/2)
                & (np.linalg.norm(rays.front_xy-system.lens.offset_xy_mm, axis=1) <= common["aperture_radius_mm"]) & rays.valid)
    mask2 = accepted.reshape(grid_size, grid_size)
    if np.any(mask2[[0, -1], :]) or np.any(mask2[:, [0, -1]]):
        raise ValueError("Entrance sampling window clips the pupil; enlarge span")
    if np.sum(accepted) < 700:
        raise ValueError("Fewer than 700 transmitted pupil samples; increase grid size")
    # Common SV reference ray / retinal point, shared by all lens designs.
    from src.lens_model import SpectacleLens
    from src.eye_model.finite_bundle import EyeLensSystem
    sv = SpectacleLens("SV", system.lens.config, system.lens.back_radius_mm)
    sv.n = system.lens.n
    reference_system = EyeLensSystem(system.eye, sv)
    reference_system.rotation = system.rotation
    reference_system.center = system.center
    reference_system.crystalline_front_radius = system.crystalline_front_radius
    reference_system.indices = system.indices
    reference = reference_system.trace(center[None, :], *launch(center[None, :]))
    target, _ = system.retinal_intersections(reference)
    target, exit_center, chief = target[0], reference.point[0], reference.direction[0]
    if reference_geometry is not None:
        target, exit_center, chief = reference_geometry
    sphere_radius = np.linalg.norm(target-exit_center)
    # Signed distance to the same retinal-centered reference sphere; the near
    # root is the backward continuation to an exit-pupil-side reference surface.
    wavefront = reference_sphere_opl(rays.point, rays.direction, rays.opl_mm,
                                    target, sphere_radius, system.eye.n_image)
    design = np.column_stack([np.ones(len(xy)), xy]) if remove_tilt else np.ones((len(xy), 1))
    weights = rays.transmission[accepted]
    trend = np.linalg.lstsq(design[accepted]*np.sqrt(weights[:, None]),
                           wavefront[accepted]*np.sqrt(weights), rcond=None)[0]
    opd = wavefront-design@trend
    pupil = np.zeros(len(xy), dtype=complex)
    wavelength_mm = system.wavelength_mm
    pupil[accepted] = np.sqrt(rays.transmission[accepted])*np.exp(2j*np.pi*opd[accepted]/wavelength_mm)
    pupil = pupil.reshape(grid_size, grid_size)
    psf, frequencies, mtf = fft_psf_mtf(pupil, axis[1]-axis[0], wavelength_mm=wavelength_mm, padding=fft_padding)
    hit, _ = system.retinal_intersections(rays)
    defocus = np.full(len(xy), np.nan)
    image_defocus = np.full(len(xy), np.nan)
    hessian_defocus = np.full(len(xy), np.nan)
    hessian_image_defocus = np.full(len(xy), np.nan)
    smooth = accepted.copy()
    if compute_defocus:
        # Symmetric infinitesimal differential bundle, not noisy normal differences.
        # Gradients of all surfaces remain analytic in the underlying transport.
        h = 1e-4
        ex = basis[:, 0]@system.rotation
        ex = normalize(ex-chief*np.dot(ex, chief))
        out_basis = np.column_stack([ex, np.cross(chief, ex)])
        def project(result):
            v = result.direction
            t = ((exit_center-result.point)@chief)/(v@chief)
            position = (result.point+t[:, None]*v-exit_center)@out_basis
            slope = (v@out_basis)/(v@chief)[:, None]
            return position, slope
        # In production the historical Hessian is optional; the primary secant
        # metric needs no four extra full-bundle traces. Zero-radius samples
        # still receive the exact differential limit from a tiny sub-bundle.
        differential_ids = np.arange(len(xy)) if compute_hessian else np.flatnonzero(np.sum(xy*xy, axis=1) < 1e-12)
        jp, jv = np.zeros((len(differential_ids), 2, 2)), np.zeros((len(differential_ids), 2, 2))
        for j in range(2):
            plus_start, minus_start = starts[differential_ids]+h*basis[:, j], starts[differential_ids]-h*basis[:, j]
            plus = system.trace(plus_start, *launch(plus_start))
            minus = system.trace(minus_start, *launch(minus_start))
            same = (plus.lenslet_id == rays.lenslet_id[differential_ids]) & (minus.lenslet_id == rays.lenslet_id[differential_ids]) & plus.valid & minus.valid
            smooth[differential_ids] &= same
            qp, vp = project(plus)
            qm, vm = project(minus)
            jp[:, :, j] = (qp-qm)/(2*h)
            jv[:, :, j] = (vp-vm)/(2*h)
        local_ids = np.flatnonzero(smooth[differential_ids])
        ids = differential_ids[local_ids]
        convergence = -jv[local_ids]@np.linalg.inv(jp[local_ids])
        retinal_distance = (hit[ids]-exit_center)@chief
        image_tensor = system.eye.n_image*1000*(np.eye(2)[None, :, :]/retinal_distance[:, None, None]-convergence)
        hessian_image_defocus[ids] = np.trace(image_tensor, axis1=1, axis2=2)/2
        entrance_tensor = np.swapaxes(jp[local_ids], 1, 2)@image_tensor@jp[local_ids]
        hessian_defocus[ids] = np.trace(entrance_tensor, axis1=1, axis2=2)/2
        # Physical ray-slope focus, about each sub-aperture's own optical axis.
        # A lenslet vertex ray is traced, rather than assigning a nominal add.
        position, slope = project(rays)
        ref_position = np.zeros_like(position)
        ref_slope = np.zeros_like(slope)
        ref_launch = np.zeros_like(xy)
        owners = np.unique(rays.lenslet_id[accepted & (rays.lenslet_id >= 0)])
        if len(owners):
            centers_xy = system.lens.centers[owners]
            centers_z = system.lens.surface(centers_xy)[0]
            vertices = np.column_stack([centers_xy, centers_z])
            if source is None:
                vertex_starts = vertices-((vertices-center)@d0)[:, None]*d0
            else:
                vectors = vertices-source
                scale = np.dot(center-source, d0)/(vectors@d0)
                vertex_starts = source+scale[:, None]*vectors
            vertex_rays = system.trace(vertex_starts, *launch(vertex_starts))
            qr, ur = project(vertex_rays)
            xr = (vertex_starts-center)@basis
            for j, owner in enumerate(owners):
                selection = rays.lenslet_id == owner
                ref_position[selection], ref_slope[selection], ref_launch[selection] = qr[j], ur[j], xr[j]
        dq, du, dx = position-ref_position, slope-ref_slope, xy-ref_launch
        r2 = np.sum(dx*dx, axis=1)
        length = (hit-exit_center)@chief
        numerator = system.eye.n_image*1000*np.sum((du+dq/length[:, None])*dq, axis=1)
        away = smooth & (r2 > 1e-12)
        defocus[away] = numerator[away]/r2[away]
        defocus[smooth & ~away] = hessian_defocus[smooth & ~away]
        image_radius2 = np.sum(dq*dq, axis=1)
        image_away = smooth & (image_radius2 > 1e-12)
        image_defocus[image_away] = numerator[image_away]/image_radius2[image_away]
        image_defocus[smooth & ~image_away] = hessian_image_defocus[smooth & ~image_away]
    valid = smooth & np.isfinite(defocus)
    metrics = {"lens": system.lens.name, "field_deg": float(field_deg),
                "grid_size": grid_size, "n_rays": int(np.sum(accepted)),
                "hessian_computed": bool(compute_hessian),
               "n_defocus_rays": int(np.sum(valid)),
               "lenslet_energy_fraction": float(np.sum(rays.transmission[accepted & (rays.lenslet_id >= 0)])/np.sum(weights)),
               "transmission": float(np.mean(weights)),
               "accomm_response_D": system.accomm_response_D,
               "D_image_mean_total": float(np.nanmean(image_defocus)) if np.any(valid) else float("nan"),
                "D_hessian_mean_total": float(np.nanmean(hessian_defocus)) if np.any(np.isfinite(hessian_defocus)) else float("nan"),
                "D_image_hessian_mean_total": float(np.nanmean(hessian_image_defocus)) if np.any(np.isfinite(hessian_image_defocus)) else float("nan"),
                "n_geometrically_vignetted": int(np.sum(~rays.valid)),
               "f_lenslet": float(np.mean(rays.lenslet_id[accepted] >= 0)),
               "opd_rms_um": float(1000*np.sqrt(np.average(opd[accepted]**2, weights=weights)))}
    for label, selection in [("total", valid), ("lenslet", valid & (rays.lenslet_id >= 0)),
                              ("carrier", valid & (rays.lenslet_id < 0))]:
        values = defocus[selection]
        metrics[f"D_mean_{label}"] = float(np.mean(values)) if len(values) else float("nan")
        metrics[f"IQR_D_{label}"] = float(np.diff(weighted_quantile(values, [.25, .75], np.ones(len(values))))[0]) if len(values) else float("nan")
    metrics["F_myopic"] = float(np.sum(rays.transmission[valid & (defocus < -.5)])/np.sum(rays.transmission[valid])) if np.any(valid) else float("nan")
    for name, window in [("F_moderate", (defocus >= -4.) & (defocus < -.5)),
                         ("F_excessive", defocus < -4.)]:
        metrics[name] = float(np.sum(rays.transmission[valid & window])/np.sum(rays.transmission[valid])) if np.any(valid) else float("nan")
    band = (frequencies >= 3.) & (frequencies <= 12.)
    metrics["MTF_band"] = float(np.trapezoid(mtf[band], frequencies[band])/9.)
    for frequency in [3, 6, 10, 15]:
        metrics[f"MTF_{frequency}_cpd"] = float(np.interp(frequency, frequencies, mtf))
    # Diagnostic: maximum adjacent OPD step within one smooth surface branch.
    opd2, ids2 = opd.reshape(mask2.shape), rays.lenslet_id.reshape(mask2.shape)
    max_step = 0.
    for axis_id in [0, 1]:
        diff = np.diff(opd2, axis=axis_id)
        a = (slice(None, -1), slice(None)) if axis_id == 0 else (slice(None), slice(None, -1))
        b = (slice(1, None), slice(None)) if axis_id == 0 else (slice(None), slice(1, None))
        good = mask2[a] & mask2[b] & (ids2[a] == ids2[b])
        if np.any(good):
            max_step = max(max_step, float(np.max(abs(diff[good]))/wavelength_mm))
    metrics["max_smooth_phase_step_waves"] = max_step
    return OpticalResult(metrics, frequencies, mtf, psf,
                         np.where(accepted, opd, np.nan).reshape(mask2.shape), pupil,
                         defocus.reshape(mask2.shape), rays.lenslet_id.reshape(mask2.shape),
                         mask2, xy.reshape(grid_size, grid_size, 2), axis[1]-axis[0],
                         image_defocus.reshape(mask2.shape), wavefront.reshape(mask2.shape),
                         rays.stop_xy.reshape(grid_size, grid_size, 2),
                         rays.front_xy.reshape(grid_size, grid_size, 2),
                         hessian_defocus.reshape(mask2.shape), hessian_image_defocus.reshape(mask2.shape),
                         (target, exit_center, chief))


def add_sv_attenuation(result, sv_result):
    """Signed attenuation; negative values mean contrast improvement, not clipped."""
    for frequency in [3, 6, 10, 15]:
        base = sv_result.metrics[f"MTF_{frequency}_cpd"]
        result.metrics[f"delta_MTF_{frequency}_cpd"] = (1-result.metrics[f"MTF_{frequency}_cpd"]/base
                                                       if base > 1e-8 else float("nan"))
    for key, dest in [("F_myopic", "delta_F_myopic"), ("D_mean_total", "delta_D_mean"), ("MTF_band", "delta_MTF_band")]:
        result.metrics[dest] = result.metrics[key]-sv_result.metrics[key]
    base = sv_result.metrics["MTF_band"]
    result.metrics["delta_MTF_rel"] = (base-result.metrics["MTF_band"])/base if base > 1e-8 else float("nan")
    joint = result.accepted & sv_result.accepted & np.isfinite(result.defocus_d) & np.isfinite(sv_result.defocus_d)
    energy = abs(result.pupil[joint])**2
    for key, selected in [("flip_to_myopic", (sv_result.defocus_d[joint] >= 0) & (result.defocus_d[joint] < 0)),
                          ("flip_to_hyperopic", (sv_result.defocus_d[joint] < 0) & (result.defocus_d[joint] >= 0))]:
        result.metrics[key] = float(np.sum(energy[selected])/np.sum(energy)) if np.sum(energy) else float("nan")
