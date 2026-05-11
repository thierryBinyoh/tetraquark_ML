# Near-Threshold Dynamics of χc₁(3872) and T⁺cc — ERE + ML

> **Based on:** Atangana Likéné et al. (2026) *"Near-Threshold Dynamics of
> χc1(3872) and T+cc States via Effective Range Expansion and Monte Carlo
> Uncertainty Propagation"* — University of Geneva / University of Yaoundé I.

---

## Overview

This project implements the full physics pipeline from the paper **plus** a
machine-learning layer that learns to predict ERE observables and classify
hadronic state structure. By Ngiamba Binyoh Thierry 2026-05-11.

```
tetraquark_ml/
├── main.py                       ← Full pipeline entry point
├── utils/
│   ├── physics.py                ← ERE formulas, loop function G(s), CDD check
│   ├── monte_carlo.py            ← N=50,000 MC uncertainty propagation
│   └── visualization.py         ← 7 publication-quality figures
├── models/
│   └── models.py                 ← 5 ML models (GBR, RF, GBC, MLP, IsoForest)
└── plots/                        ← Generated figures
```

---

## Physics Background

### States Studied

| State | Quark content | Threshold | δm (MeV) | Width (MeV) |
|-------|--------------|-----------|----------|-------------|
| χc₁(3872) | cc̄qq̄ (hidden charm) | D⁰D̄*⁰ = 3871.69 MeV | −0.04 | 1.19 ± 0.23 |
| T⁺cc(3875) | ccūd̄ (doubly charmed) | D⁰D*⁺ = 3875.10 MeV | −0.273 | 0.41 ± 0.17 |

### Effective Range Expansion (ERE)

The S-wave scattering amplitude near threshold (Eq. 6):

```
T(E) = 1 / [ -1/a  +  r/2 · k²  −  ik ]
```

Pole condition on the 2nd Riemann Sheet gives (Eqs. 12–13):

```python
r  =  −1 / kᵢ          (fm, via ℏc conversion)
a  =  −2kᵢ / |k_R|²   (fm)
```

### Key Results (reproduced from paper)

| State    | Channel  | a (fm)              | r (fm)              | X₂     |
|----------|----------|---------------------|---------------------|--------|
| χc₁(3872)| D⁰D̄*⁰  | −8.49 +0.93/−1.05   | −7.96 +0.79/−1.02   | 0.9995 |
| T⁺cc     | D⁰D*⁺   | −14.57 +1.70/−1.66  | −8.09 +0.75/−0.85   | 0.9605 |

Both |a| ≫ 1/mπ ≈ 1.4 fm → **strong molecular evidence**.  
No CDD pole: |r/a| ~ 0.56–0.94, same sign → compact component ruled out.

---

## Machine Learning Models

### Features (physically motivated)

| # | Feature | Physical meaning |
|---|---------|-----------------|
| f1 | δm = M_R − m_thr | Proximity to threshold (binding energy) |
| f2 | Γ_R | Total decay width |
| f3 | μ = m₁m₂/(m₁+m₂) | Reduced mass of constituents |
| f4 | Γ_R / \|δm\| | Width-to-binding ratio |
| f5 | ℏc/mπ | Pion range scale (natural hadronic unit) |
| f6 | log\|δm\| | Log proximity (captures power-law behavior) |
| f7 | μ · Γ_R | Effective coupling proxy |
| f8 | δm / Γ_R | Q-factor (resonance sharpness) |

### Models

| Model | Algorithm | Target | CV Performance |
|-------|-----------|--------|---------------|
| Scattering length | Gradient Boosting Regressor | a (fm) | MAE ≈ 0.04 fm |
| Effective range | Random Forest Regressor | r (fm) | MAE ≈ 0.03 fm |
| Molecular classifier | Gradient Boosting Classifier | X₂ > 0.9? | Accuracy ≈ 100% |
| Compositeness MLP | Neural Network (128-64-32) | X₂ | MAE ≈ 0.003 |
| Anomaly detector | Isolation Forest | Inconsistent states | 5% contamination |

### Anomaly Detection

The Zc(3900) state (M = 3887 MeV, Γ = 28.1 MeV) is flagged as anomalous —
consistent with the paper's finding that the two-channel approximation breaks
down for above-threshold states with saturation ratio ≫ 1.

---

## Running the Code

```bash
# Install dependencies
pip install numpy matplotlib scikit-learn

# Run full pipeline
cd tetraquark_ml
python main.py
```

### Output Figures

| File | Content |
|------|---------|
| `fig1_mc_distributions.png` | MC distributions of a and X₂ (reproduces paper Fig. 1) |
| `fig2_joint_mc.png` | Joint M_R vs X₂ (paper Fig. 2) |
| `fig3_compositeness_scan.png` | X₂ vs total X (paper Fig. 3) |
| `fig4_amplitude.png` | ERE scattering amplitude \|T(E)\|² |
| `fig5_feature_importance.png` | ML feature importances |
| `fig6_parity.png` | ML predictions vs ERE physics |
| `fig7_anomaly.png` | Anomaly detection (Zc(3900) highlighted) |

---

## Theory Reference

### Loop Function G(s) — Eq. (15)

```python
G(s) = 1/(16π²) × [ a(μ_g) + log(m₁²/μ_g²) + ... ]
```
with subtraction constant a(μ_g) = −2.5 at μ_g = 1000 MeV.

**Scheme independence** (Appendix 4.2): ∂G/∂s is independent of a(μ_g)
→ compositeness X_j is a physical observable, not a renormalization artifact.

### Compositeness — Eq. (18)

```
X_j = |g_j|² × |∂G_j/∂s|
```

Solved from the 2×2 saturation system (Eq. 19) coupling the detection channel
(J/ψ ππ or D⁰D⁰π⁺) to the near-threshold molecular channel (DD*).

### Monte Carlo — Eqs. (23)–(27)

Asymmetric Gaussian sampling with N = 50,000 realizations, combining
statistical and systematic uncertainties in quadrature. Uncertainties quoted
as 68% CI from 16th/84th percentiles.

---

## References

1. A. A. Atangana Likéné et al., (2026) — this paper
2. Z.-H. Guo & J. A. Oller, Phys. Lett. B 793 (2019) 144
3. S. Weinberg, Phys. Rev. 130 (1963) 776
4. R. Aaij et al. [LHCb], Nature Commun. 13 (2022) 3351 (Tcc discovery)
5. S.-K. Choi et al. [Belle], Phys. Rev. Lett. 91 (2003) 262001 (X(3872))
