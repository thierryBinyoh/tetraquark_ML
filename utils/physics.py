"""
physics.py
===========
This is my Core physics routines for Near-Threshold Dynamics of χc1(3872) and Tcc+
Based on: Atangana Likéné et al. (2026) – Effective Range Expansion (ERE)
          + Monte Carlo Uncertainty Propagation

Equations referenced from the paper:
  Eq.(12): r  = -1/ki
  Eq.(13): a  = -2*ki / |kR|^2
  Eq.(15): Loop function G(s)
  Eq.(17): G on 2nd Riemann Sheet
  Eq.(18): Compositeness Xj = |gj|^2 * |∂Gj/∂s|

  By Ngiamba Binyoh Thierry 2026-05-11
"""

import numpy as np

# ──────────────────────────────────────────────────────────────────
# PDG Hadron Masses (MeV)
# ──────────────────────────────────────────────────────────────────
MASSES = {
    "D0":      1864.84,
    "D+":      1869.66,
    "Dstar0":  2006.85,
    "Dstar+":  2010.26,
    "Jpsi":    3096.90,
    "pi+":     139.57,
    "pi0":     134.98,
}

# ──────────────────────────────────────────────────────────────────
# Resonance Parameters (MeV) with uncertainties
# ──────────────────────────────────────────────────────────────────
RESONANCES = {
    "Xc1_3872": {
        "M":        3871.65,
        "dM":       0.08,          # symmetric uncertainty
        "Gamma":    1.19,
        "dGamma":   0.23,
        "label":    r"$\chi_{c1}(3872)$",
        "channel2": ("D0", "Dstar0"),
        "mthr":     3871.69,       # D0 D*0 threshold (MeV)
        "delta_m":  -0.04,
    },
    "Tcc_3875": {
        "M":        3874.83,
        "dM_hi":    0.10,          # asymmetric (+)
        "dM_lo":    0.05,          # asymmetric (-)
        "Gamma":    0.41,
        "dGamma":   0.17,
        "label":    r"$T^+_{cc}(3875)$",
        "channel2": ("D0", "Dstar+"),
        "mthr":     3875.10,       # D0 D*+ threshold (MeV)
        "delta_m":  -0.273,
    },
}

HBAR_C = 197.3269804   # MeV·fm  (conversion factor)


# ──────────────────────────────────────────────────────────────────
# Reduced mass
# ──────────────────────────────────────────────────────────────────
def reduced_mass(m1: float, m2: float) -> float:
    """Reduced mass μ = m1·m2/(m1+m2)  [MeV]."""
    return m1 * m2 / (m1 + m2)


# ──────────────────────────────────────────────────────────────────
# Complex CM momentum on 2nd Riemann Sheet  (Eq. 5 + analytic cont.)
# ──────────────────────────────────────────────────────────────────
def cm_momentum_2ndRS(M_R: float, Gamma_R: float, mthr: float,
                      m1: float, m2: float) -> complex:
    """
    k_R = sqrt(2μ (E_R - m_thr))  evaluated at the resonance pole
    E_R = M_R - i Γ_R/2  on the 2nd Riemann Sheet.

    Returns complex k_R = k_r + i*k_i  (MeV).
    """
    mu = reduced_mass(m1, m2)
    E_R = M_R - 1j * Gamma_R / 2.0
    # sqrt returns principal branch; we keep it as is (analytic cont.)
    kR = np.sqrt(2 * mu * (E_R - mthr))
    return kR


# ──────────────────────────────────────────────────────────────────
# ERE Parameters from 2nd-RS pole  (Eqs. 12-13)
# ──────────────────────────────────────────────────────────────────
def ere_parameters(kR: complex) -> tuple[float, float]:
    """
    Extract scattering length a [fm] and effective range r [fm]
    from the complex 3-momentum k_R = k_r + i*k_i.

    Eq.(12):  r = -1 / k_i                (MeV^-1 → fm via HBAR_C)
    Eq.(13):  a = -2*k_i / |k_R|^2        (MeV^-1 → fm via HBAR_C)
    """
    kr = kR.real
    ki = kR.imag
    kR_sq = kr**2 + ki**2  # |k_R|^2

    if abs(ki) < 1e-12:
        return np.nan, np.nan

    r_MeV_inv = -1.0 / ki
    a_MeV_inv = -2.0 * ki / kR_sq

    # Convert MeV^-1 → fm
    r_fm = r_MeV_inv * HBAR_C
    a_fm = a_MeV_inv * HBAR_C
    return a_fm, r_fm


# ──────────────────────────────────────────────────────────────────
# Loop function G(s)  (Eq. 15)
# ──────────────────────────────────────────────────────────────────
def loop_function_G(s: complex,
                    m1: float, m2: float,
                    mu_g: float = 1000.0,
                    a_mug: float = -2.5) -> complex:
    """
    Once-subtracted two-point loop function (Eq. 15).
    s      : Mandelstam variable (MeV^2)
    m1, m2 : constituent masses (MeV)
    mu_g   : renormalization scale (MeV)
    a_mug  : subtraction constant

    Returns G(s) in MeV^-2.
    """
    m1sq, m2sq = m1**2, m2**2
    sigma = np.sqrt(np.complex128(
        (s - (m1 + m2)**2) * (s - (m1 - m2)**2)
    ))

    G = (1.0 / (16 * np.pi**2)) * (
        a_mug
        + np.log(m1sq / mu_g**2)
        + (s - m1sq + m2sq) / (2 * s) * np.log(m2sq / m1sq)
        + sigma / (2 * s) * (
            np.log(s - m2sq + m1sq + sigma)
            - np.log(-s + m2sq - m1sq + sigma)
            + np.log(s + m2sq - m1sq + sigma)
            - np.log(-s - m2sq + m1sq + sigma)
        )
    )
    return G


def loop_function_G_2ndRS(s: complex,
                           m1: float, m2: float,
                           mu_g: float = 1000.0,
                           a_mug: float = -2.5) -> complex:
    """
    G on the 2nd Riemann Sheet (Eq. 17):
    G^II(s) = G(s) + i·σ/(8π s)
    """
    sigma = np.sqrt(np.complex128(
        (s - (m1 + m2)**2) * (s - (m1 - m2)**2)
    ))
    G = loop_function_G(s, m1, m2, mu_g, a_mug)
    return G + 1j * sigma / (8 * np.pi * s)


def dG_ds(s: complex,
          m1: float, m2: float,
          mu_g: float = 1000.0,
          a_mug: float = -2.5,
          eps: float = 1e-3) -> complex:
    """
    Numerical derivative ∂G/∂s via central differences.
    Scheme-independent (proven analytically in paper Appendix 4.2).
    """
    G_plus  = loop_function_G(s + eps, m1, m2, mu_g, a_mug)
    G_minus = loop_function_G(s - eps, m1, m2, mu_g, a_mug)
    return (G_plus - G_minus) / (2 * eps)


# ──────────────────────────────────────────────────────────────────
# Compositeness coefficient X_j  (Eq. 18)
# ──────────────────────────────────────────────────────────────────
def compositeness(g_sq: float,
                  dG: complex) -> float:
    """
    X_j = |g_j|^2 * |∂G_j/∂s|     (Eq. 18)
    g_sq : |g_j|^2   (GeV^2)
    dG   : ∂G_j/∂s   (MeV^-2)
    """
    return g_sq * abs(dG)


# ──────────────────────────────────────────────────────────────────
# CDD-pole check
# ──────────────────────────────────────────────────────────────────
def cdd_pole_check(a_fm: float, r_fm: float) -> dict:
    """
    A CDD pole requires: |r| ≪ |a| and sign(r) ≠ sign(a).
    Returns a dict with the diagnostic quantities.
    """
    ratio = abs(r_fm / a_fm) if abs(a_fm) > 1e-12 else np.inf
    same_sign = (a_fm * r_fm) > 0
    is_cdd = (ratio < 0.1) and (not same_sign)
    return {
        "|a| (fm)":   abs(a_fm),
        "|r| (fm)":   abs(r_fm),
        "|r/a|":      ratio,
        "same_sign":  same_sign,
        "CDD_signal": is_cdd,
    }
