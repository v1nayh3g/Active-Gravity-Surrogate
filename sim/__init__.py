"""Constants, parameter domain, and radial profile bins for Active Gravity Surrogate.

Units:
  - Length:   pc
  - Mass:     M_sun
  - Time:     Myr
  - Velocity: pc / Myr (converted to km/s for output profiles)
"""

import numpy as np

G_ASTRO = 4.49850215e-3
PC_MYR_TO_KMS = 0.97779222167
KMS_TO_PC_MYR = 1.0 / PC_MYR_TO_KMS

# Fixed cluster physics defaults
N_STARS = 1000
T_END_MYR = 80.0
DT_MYR = 0.04
EPS_PC = 0.12

# Parameter domain: [Q0, r0 (pc), R_gal (kpc)]
PARAM_NAMES = ["Q0", "r0_pc", "R_gal_kpc"]
PARAM_LABELS = ["Initial Virial Ratio Q0", "Initial Scale Radius r0 (pc)", "Galactic Radius R_gal (kpc)"]
PARAM_LOW = np.array([0.25, 0.6, 4.0], dtype=np.float64)
PARAM_HIGH = np.array([1.50, 4.5, 14.0], dtype=np.float64)

# 8 log-spaced radial shells (pc) for enclosed mass and 1D velocity dispersion profiles
R_BINS_PC = np.array([0.8, 1.4, 2.4, 4.0, 6.5, 10.5, 16.0, 24.0], dtype=np.float64)
N_PROFILE_BINS = len(R_BINS_PC)
N_TARGETS = 2 * N_PROFILE_BINS  # 8 log10(M(<r)+1) + 8 sigma_v(r) [km/s]
