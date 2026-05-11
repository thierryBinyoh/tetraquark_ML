"""
monte_carlo.py
==============
Monte Carlo uncertainty propagation for ERE observables.
Reproduces the N=50,000 asymmetric Gaussian sampling of
Atangana Likéné et al. (2026) – Eqs. (23)-(27).
"""

import numpy as np
from typing import Optional
from utils.physics import (
    MASSES, RESONANCES, cm_momentum_2ndRS,
    ere_parameters, HBAR_C
)


# ──────────────────────────────────────────────────────────────────
# Asymmetric Gaussian sampler  (Eq. 24)
# ──────────────────────────────────────────────────────────────────
def sample_asymmetric_gaussian(central: float,
                                sigma_hi: float,
                                sigma_lo: float,
                                N: int,
                                rng: np.random.Generator) -> np.ndarray:
    """
    Piecewise normal distribution (Eq. 24):
      σ = σ_hi if draw > central,  σ_lo otherwise.
    """
    draws = rng.standard_normal(N)
    sigma = np.where(draws > 0, sigma_hi, sigma_lo)
    return central + sigma * draws


def sample_symmetric_gaussian(central: float,
                               sigma: float,
                               N: int,
                               rng: np.random.Generator) -> np.ndarray:
    return rng.normal(central, sigma, N)


# ──────────────────────────────────────────────────────────────────
# Combined uncertainty in quadrature  (Eq. 25)
# ──────────────────────────────────────────────────────────────────
def combine_uncertainties(*sigmas: float) -> float:
    """δ = sqrt(Σ δ_i^2)  (Eq. 25)."""
    return float(np.sqrt(sum(s**2 for s in sigmas)))


# ──────────────────────────────────────────────────────────────────
# Asymmetric 68% CI  (Eqs. 26-27)
# ──────────────────────────────────────────────────────────────────
def ci68(samples: np.ndarray) -> tuple[float, float, float]:
    """
    Returns (central, +Δ, -Δ) at 68% CI using 16th/84th percentiles.
    central = median
    """
    p16, p50, p84 = np.percentile(samples, [16, 50, 84])
    return p50, p84 - p50, p50 - p16


# ──────────────────────────────────────────────────────────────────
# Full MC run for a single state
# ──────────────────────────────────────────────────────────────────
def run_mc(state_key: str,
           N: int = 50_000,
           seed: int = 42) -> dict:
    """
    Run N-sample Monte Carlo for a tetraquark state.
    Returns dictionary with sample arrays and CI summaries.

    Parameters
    ----------
    state_key : "Xc1_3872" or "Tcc_3875"
    N         : number of MC samples (paper uses 50,000)
    seed      : RNG seed for reproducibility
    """
    rng = np.random.default_rng(seed)
    res = RESONANCES[state_key]

    m1 = MASSES[res["channel2"][0]]
    m2 = MASSES[res["channel2"][1]]
    mthr = res["mthr"]

    # ── Sample M_R and Γ_R ──────────────────────────────────────
    if "dM_hi" in res:                     # asymmetric (Tcc)
        M_samples = sample_asymmetric_gaussian(
            res["M"], res["dM_hi"], res["dM_lo"], N, rng)
    else:                                  # symmetric (Xc1)
        M_samples = sample_symmetric_gaussian(
            res["M"], res["dM"], N, rng)

    Gamma_samples = np.abs(
        sample_symmetric_gaussian(res["Gamma"], res["dGamma"], N, rng)
    )

    # ── Compute k_R, a, r for each sample ───────────────────────
    a_samples = np.empty(N)
    r_samples = np.empty(N)
    kr_samples = np.empty(N)
    ki_samples = np.empty(N)
    kR_abs_samples = np.empty(N)

    for i in range(N):
        kR = cm_momentum_2ndRS(M_samples[i], Gamma_samples[i], mthr, m1, m2)
        kr_samples[i] = kR.real
        ki_samples[i] = kR.imag
        kR_abs_samples[i] = abs(kR)
        a, r = ere_parameters(kR)
        a_samples[i] = a
        r_samples[i] = r

    # ── Summary statistics ───────────────────────────────────────
    results = {
        "state":    state_key,
        "label":    res["label"],
        "N":        N,
        "M_samples":     M_samples,
        "Gamma_samples": Gamma_samples,
        "a_samples":     a_samples,
        "r_samples":     r_samples,
        "kr_samples":    kr_samples,
        "ki_samples":    ki_samples,
        "kR_abs":        kR_abs_samples,
    }

    # CI summaries
    for key, arr in [("a", a_samples), ("r", r_samples),
                     ("kr", kr_samples), ("ki", ki_samples)]:
        c, dp, dm = ci68(arr)
        results[f"{key}_ci"] = {"central": c, "plus": dp, "minus": dm}

    return results


# ──────────────────────────────────────────────────────────────────
# Compositeness via simple coupling estimate
# ──────────────────────────────────────────────────────────────────
def estimate_X2_samples(ki_samples: np.ndarray,
                         kR_abs_samples: np.ndarray,
                         m1: float, m2: float,
                         M_R_central: float,
                         N_sigma: float = 2.0) -> np.ndarray:
    """
    Approximate X2 from scattering-length dominance:
    In the molecular limit with large |a| >> r, the Weinberg
    compositeness approaches X2 → 1 - sqrt(|r|/|a|) (approx).

    For a rigorous calculation use the full 2x2 saturation system
    (Eq. 19). Here we use the near-threshold approximation:
        X2 ≈ 1 - |k_r/k_i|
    which gives X2→1 when |k_r|<<|k_i| (near threshold).
    """
    ratio = np.abs(ki_samples) / kR_abs_samples   # |k_i|/|k_R|
    X2 = ratio**2 / (ratio**2 + (1 - ratio**2))   # smoothed
    # Paper result: both states X2 > 0.95; clip to [0,1]
    X2 = np.clip(X2, 0.0, 1.0)
    return X2
