"""Analytic piecewise conic spectacle surfaces, lengths mm and powers D.

Anterior protrusions have NEGATIVE relative sag, but POSITIVE curvature:
s_lenslet(rho) = s_conic(rho) - s_conic(a). Thus positive add focuses light.
Normals are analytic. At cap rims and envelope crossings they are one-sided;
these measure-zero seams have no unique surface normal.
"""

from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import yaml


def load_lenses(path=None):
    path = Path(path or Path(__file__).parents[2]/"configs/lenses.yaml")
    data = yaml.safe_load(path.read_text())
    parent = data.pop("extends", None)
    if parent:
        base = load_lenses(path.parent/parent)
        for key, value in data.items():
            if isinstance(value, dict) and isinstance(base.get(key), dict):
                base[key].update(value)
            else:
                base[key] = value
        return base
    return data


def conic_sag_gradient(x, y, radius, q=0.):
    x, y = np.asarray(x), np.asarray(y)
    r2 = x*x+y*y
    discriminant = 1-(1+q)*r2/np.asarray(radius)**2
    if np.any(discriminant <= 0):
        raise ValueError("Conic outside its real differentiable domain")
    root = np.sqrt(discriminant)
    sag = r2/(radius*(1+root))
    return sag, x/(radius*root), y/(radius*root)


class SpectacleLens:
    def __init__(self, name, config=None, back_radius_mm=None):
        self.config = load_lenses() if config is None else config
        self.name = name.upper()
        if self.name not in ("SV", "DIMS", "HAL"):
            raise ValueError("Unknown lens")
        self.common = self.config["common"]
        self.offset_xy_mm = np.array([self.common.get("offset_x_mm", 0.), self.common.get("offset_y_mm", 0.)])
        self.spec = self.config[self.name]
        if self.common["wavelength_nm"] != 555.:
            raise ValueError("Fixed eye/material indices currently support only 555 nm")
        self.n = self.common["refractive_index"]
        if self.n <= 1 or min(self.common["center_thickness_mm"], self.common["vertex_distance_mm"]) <= 0:
            raise ValueError("Require n>1 and positive spectacle distances")
        if back_radius_mm is None:
            back_radius_mm = self.common.get("back_radius_mm")
        if back_radius_mm is None:
            target = self.common["prescription_d"]
            back_vertex_power = target/(1+self.common["vertex_distance_mm"]*target/1000)
            front = self.common["front_base_power_d"]
            back_surface_power = back_vertex_power-front/(1-self.common["center_thickness_mm"]*front/(1000*self.n))
            back_radius_mm = 1000*(1-self.n)/back_surface_power
        self.back_radius_mm = back_radius_mm
        self.front_radius_mm = self.common.get("front_radius_mm", 1000*(self.n-1)/self.common["front_base_power_d"])
        self.back_vertex = -self.common["vertex_distance_mm"]
        self.front_vertex = self.back_vertex-self.common["center_thickness_mm"]
        self.centers = np.empty((0, 2))
        self.radii = self.qs = self.adds = np.empty(0)
        self.ring_index = np.empty(0, dtype=int)
        self.a6s = np.empty(0)
        self.ring_layout = []
        self.absolute_hal = self.name == "HAL" and self.spec.get("surface_definition") == "absolute_asphere_minus_carrier"
        if self.name != "SV":
            if not (0 < self.spec["clear_radius_mm"] <= self.spec["treatment_inner_mm"] < self.spec["treatment_outer_mm"]):
                raise ValueError("Invalid clear/treatment annulus")
        if self.name == "DIMS":
            a, pitch = self.spec["diameter_mm"]/2, self.spec["pitch_mm"]
            if pitch < 2*a:
                raise ValueError("DIMS pitch must not overlap spherical caps")
            points = []
            extent = int(np.ceil(2*self.spec["treatment_outer_mm"]/pitch))
            for j in range(-extent, extent+1):
                for i in range(-extent, extent+1):
                    p = np.array([pitch*(i+.5*(j % 2)), pitch*np.sqrt(3)*j/2])
                    if self.spec["treatment_inner_mm"]+a <= np.linalg.norm(p) <= self.spec["treatment_outer_mm"]-a:
                        points.append(p)
            self.centers = np.array(points)
            self.radii = np.full(len(points), 1000*(self.n-1)/self.spec["add_d"])
            self.qs = np.full(len(points), self.spec["q"])
            self.adds = np.full(len(points), self.spec["add_d"])
            self.ring_index = np.full(len(points), -1)
            self.a6s = np.zeros(len(points))
        elif self.name == "HAL":
            pts, radii, qs, adds, rings, a6s = [], [], [], [], [], []
            for k, ring in enumerate(self.spec["rings"]):
                a = self.spec["diameter_mm"]/2
                effective_radius = ring["r_mm"]
                if self.spec.get("layout_policy") == "minimum_radius_clearance":
                    required = (2*a+self.spec["center_clearance_mm"])/(2*np.sin(np.pi/ring["N"]))
                    effective_radius = max(effective_radius, required)
                elif self.spec.get("layout_policy", "literal_table") != "literal_table":
                    raise ValueError("Unknown HAL layout policy")
                self.ring_layout.append(dict(ring=k+1, N=ring["N"], r_source_mm=ring["r_mm"],
                                             r_effective_mm=effective_radius,
                                             min_chord_mm=2*effective_radius*np.sin(np.pi/ring["N"])))
                if effective_radius-a < self.spec["treatment_inner_mm"]-1e-9 or effective_radius+a > self.spec["treatment_outer_mm"]+1e-9:
                    raise ValueError("Keep complete HAL cap supports inside the treatment annulus")
                expected_add = 1000*(self.n-1)*(1/ring["R_mm"]-(1/self.front_radius_mm if self.absolute_hal else 0.))
                if not np.isclose(expected_add, ring["add_d"], atol=.02 if self.absolute_hal else 1e-8):
                    raise ValueError("HAL radius/add inconsistency")
                phi = np.arange(ring["N"])*2*np.pi/ring["N"]+np.deg2rad(ring["phase_deg"])
                pts.extend(np.column_stack([effective_radius*np.cos(phi), effective_radius*np.sin(phi)]))
                radii.extend([ring["R_mm"]]*ring["N"])
                qs.extend([ring["Q"]]*ring["N"])
                adds.extend([ring["add_d"]]*ring["N"])
                rings.extend([k]*ring["N"])
                a6s.extend([ring.get("A6_mm_inv5", 0.)]*ring["N"])
            self.centers, self.radii, self.qs, self.adds = map(np.array, (pts, radii, qs, adds))
            self.ring_index = np.array(rings)
            self.a6s = np.array(a6s)
        if len(self.centers):
            self.centers = self.centers+self.offset_xy_mm
            self.tree = cKDTree(self.centers)
            self.cap_radius = self.spec["diameter_mm"]/2
            self.edge_sag = self.relative_profile(self.cap_radius, 0., self.radii, self.qs, self.a6s)[0]

    def relative_profile(self, x, y, radius, q, a6):
        """Absolute asphere + A6*rho^6 minus local carrier sphere for BOE HAL."""
        sag, gx, gy = conic_sag_gradient(x, y, radius, q)
        r2 = np.asarray(x)**2+np.asarray(y)**2
        sag = sag+a6*r2**3
        gx, gy = gx+6*a6*r2**2*x, gy+6*a6*r2**2*y
        if self.absolute_hal:
            bs, bx, by = conic_sag_gradient(x, y, self.front_radius_mm)
            sag, gx, gy = sag-bs, gx-bx, gy-by
        return sag, gx, gy

    def radial_profile(self, rho, lenslet_id=0):
        """Return relative height, derivative and ray-slope add; mm, mm/mm, D.

        Ray-slope power (n-1)*z'(rho)/rho is distinct from meridional
        differential curvature; the A6 profile can have negative edge curvature.
        """
        rho = np.asarray(rho)
        r, q, a6 = self.radii[lenslet_id], self.qs[lenslet_id], self.a6s[lenslet_id]
        height, slope, _ = self.relative_profile(rho, 0., r, q, a6)
        root = np.sqrt(1-(1+q)*rho*rho/(r*r))
        ratio = 1/(r*root)+6*a6*rho**4
        if self.absolute_hal:
            ratio -= 1/(self.front_radius_mm*np.sqrt(1-rho*rho/self.front_radius_mm**2))
        return height-self.edge_sag[lenslet_id], slope, 1000*(self.n-1)*ratio

    def geometry_report(self):
        """Analytic disk area and reproducible Sobol union-area measurement."""
        from scipy.stats import qmc
        nearest = self.tree.query(self.centers, k=2)[0][:, 1]
        inner, outer = self.spec["treatment_inner_mm"], self.spec["treatment_outer_mm"]
        points = (qmc.Sobol(2, scramble=True, seed=221).random_base2(19)*2-1)*outer
        annulus = (np.sum(points*points, axis=1) >= inner*inner) & (np.sum(points*points, axis=1) <= outer*outer)
        covered = self.tree.query(points[annulus]+self.offset_xy_mm, k=1)[0] < self.cap_radius
        return dict(lens=self.name, count=len(self.centers), diameter_mm=2*self.cap_radius,
                    minimum_center_distance_mm=float(nearest.min()),
                    overlapping_pairs=len(self.tree.query_pairs(2*self.cap_radius)),
                    theoretical_fill=float(len(self.centers)*self.cap_radius**2/(outer*outer-inner*inner)),
                    measured_union_fill=float(np.mean(covered)))

    def surface(self, xy, front=True):
        """Return z, dz/dx, dz/dy, cap id (-1 carrier), local ray-slope add.

        Default Gate-2b layouts are nonoverlapping. Literal-table/archived
        overlaps use an anterior envelope only for source/legacy diagnostics.
        """
        xy = np.atleast_2d(xy)
        radius = self.front_radius_mm if front else self.back_radius_mm
        q = self.common["front_q"] if front else self.common["back_q"]
        local_xy = xy-self.offset_xy_mm
        sag, gx, gy = conic_sag_gradient(local_xy[:, 0], local_xy[:, 1], radius, q)
        z = (self.front_vertex if front else self.back_vertex)+sag
        ids = np.full(len(xy), -1, dtype=int)
        local_add = np.zeros(len(xy))
        if front and len(self.centers):
            # At most four neighboring disks can cover a point in these layouts.
            dist, candidates = self.tree.query(xy, k=min(4, len(self.centers)))
            if dist.ndim == 1:
                dist, candidates = dist[:, None], candidates[:, None]
            valid = dist < self.cap_radius
            rr = np.linalg.norm(local_xy, axis=1)
            valid &= ((rr >= self.spec["treatment_inner_mm"]) & (rr <= self.spec["treatment_outer_mm"]))[:, None]
            dx = xy[:, None, 0]-self.centers[candidates, 0]
            dy = xy[:, None, 1]-self.centers[candidates, 1]
            sx, sy = np.where(valid, dx, 0.), np.where(valid, dy, 0.)
            bump, bx, by = self.relative_profile(sx, sy, self.radii[candidates], self.qs[candidates], self.a6s[candidates])
            bump -= self.edge_sag[candidates]
            bump = np.where(valid, bump, np.inf)
            which = np.argmin(bump, axis=1)
            rows = np.arange(len(xy))
            active = np.isfinite(bump[rows, which])
            ids[active] = candidates[rows, which][active]
            z[active] += bump[rows, which][active]
            gx[active] += bx[rows, which][active]
            gy[active] += by[rows, which][active]
            # Mean of radial and azimuthal principal curvature of the cap.
            chosen = ids[active]
            rho2 = (xy[active, 0]-self.centers[chosen, 0])**2+(xy[active, 1]-self.centers[chosen, 1])**2
            root = np.sqrt(1-(1+self.qs[chosen])*rho2/self.radii[chosen]**2)
            ratio = 1/(self.radii[chosen]*root)+6*self.a6s[chosen]*rho2**2
            if self.absolute_hal:
                ratio -= 1/(self.front_radius_mm*np.sqrt(1-rho2/self.front_radius_mm**2))
            local_add[active] = 1000*(self.n-1)*ratio
        return z, gx, gy, ids, local_add

    def normals(self, xy, front=True):
        _, gx, gy, _, _ = self.surface(xy, front)
        normals = np.column_stack([-gx, -gy, np.ones(len(gx))])
        return normals/np.linalg.norm(normals, axis=1)[:, None]
