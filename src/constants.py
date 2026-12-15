"""MANDATORY conventions shared by all optical modules.

All geometry and ray distances: mm. Optical power: D = inverse metres.
Light propagates along +z; +x is the chosen horizontal retinal coordinate,
+y vertical (nasal/temporal anatomical labels require specifying eye laterality).
Focus anterior to retina => negative refraction (myopic); posterior => positive.
Step 1 powers are incident corrective vergences at the corneal vertex,
in a plane normal to the incident chief ray, NOT image-space vergences.
Gate 2b reports entrance-air equivalent ray-slope/secant longitudinal defocus;
raw image-space secant powers and historical local-Hessian powers are separate.
The sign agrees across stages. A local-Hessian mean is not Zernike defocus;
finite-pupil best-MTF focus and paraxial zero are not interchangeable.
Wavelength is 555 nm; this monochromatic model has no dispersion.
"""

MM_PER_M = 1000.0
WAVELENGTH_NM = 555.0
WAVELENGTH_MM = WAVELENGTH_NM * 1e-6
N_AIR = 1.0
N_VITREOUS = 1.336
