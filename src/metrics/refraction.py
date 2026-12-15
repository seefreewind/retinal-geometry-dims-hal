"""Power-vector convention F=[[M+J0,J45],[J45,M-J0]] in D.

For a sphero-cylinder S,C,axis a: M=S+C/2; J0=-C*cos(2a)/2;
J45=-C*sin(2a)/2. At horizontal field Fxx is tangential, Fyy sagittal.
RPR subtracts the corresponding on-axis power vector from each component.
"""

import numpy as np


def power_vector(matrix):
    f = np.asarray(matrix)
    return np.array([(f[0, 0]+f[1, 1])/2, (f[0, 0]-f[1, 1])/2, f[0, 1]])


def relative_peripheral_refraction(eye, field_deg, azimuth_deg=0., **kwargs):
    return (power_vector(eye.refraction_matrix(field_deg, azimuth_deg, **kwargs))
            - power_vector(eye.refraction_matrix(0., azimuth_deg, **kwargs)))
