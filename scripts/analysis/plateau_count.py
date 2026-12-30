"""Recompute the numbers on where the count of Fig. 2(b) stops growing (Sec. II A).

The count is the number of eigenvalues of the exact S above the median
||Delta S||_2 (100 noise realizations), as in Fig. 2(b). It is compared with
T_basis * dE_ref / 2 pi, where dE_ref = E_{N-1} - E_0 is the energy range of
the toy-model levels.
"""

import numpy as np
from scipy.linalg import eigvalsh

from cure_qksd.conditioning import (
    autocorrelation,
    build_spectrum,
    median_noise_norm,
    s_from_autocorr,
)

ENERGIES, WEIGHTS = build_spectrum()
RANGE = ENERGIES.max() - ENERGIES.min()


def count_above_noise(basis_time, size, sigma):
    """Number of eigenvalues of the exact S above the median noise norm."""
    tau = basis_time / (size - 1)
    overlap = s_from_autocorr(autocorrelation(ENERGIES, WEIGHTS, size - 1, tau))
    return int(np.sum(eigvalsh(overlap) > median_noise_norm(size, sigma=sigma)))


print(f"dE_ref = {RANGE:.3f}, 2 pi / dE_ref = {2 * np.pi / RANGE:.3f}")

print("\nWhere the count stops growing (sigma = 1e-4, M = 4..25 as in Fig. 2(b)):")
sizes = np.arange(4, 26)
for basis_time in (10.0, 20.0, 40.0):
    counts = np.array([count_above_noise(basis_time, M, 1e-4) for M in sizes])
    first = int(sizes[np.flatnonzero(counts == counts[-1])[0]])
    print(
        f"  T_basis = {basis_time:4.0f}: stops at M = {first:2d}, "
        f"T_basis dE_ref / 2 pi = {basis_time * RANGE / (2 * np.pi):5.2f}, "
        f"tau = {basis_time / (first - 1):.2f}"
    )

print("\nCount at M = 60 versus noise:")
for sigma in (1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-8):
    parts = []
    for basis_time in (20.0, 40.0):
        count = count_above_noise(basis_time, 60, sigma)
        excess = count - basis_time * RANGE / (2 * np.pi)
        parts.append(f"T_basis = {basis_time:2.0f}: {count:2d} (excess {excess:4.1f})")
    print(f"  sigma = {sigma:.0e}: " + ", ".join(parts))
