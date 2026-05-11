"""
visualization.py
================
Plots reproducing (and extending) the figures in
Atangana Likéné et al. (2026).

Figures
-------
  1. MC distributions of a and X2  (paper Fig. 1)
  2. Joint MC distribution M_R vs X2  (paper Fig. 2)
  3. X2 vs total compositeness X  (paper Fig. 3)
  4. ERE scattering amplitude |T(E)|^2
  5. ML feature importances
  6. ML prediction vs physics truth (parity plot)
  7. Anomaly detection scores
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LogNorm
import warnings
warnings.filterwarnings("ignore")

PALETTE = {
    "Xc1":   "#1f77b4",   # blue
    "Tcc":   "#d62728",   # red
    "mol":   "#2ca02c",   # green
    "miss":  "#7f7f7f",   # grey
    "fill":  "#aec7e8",
}

plt.rcParams.update({
    "figure.dpi":      150,
    "font.family":     "serif",
    "axes.titlesize":  11,
    "axes.labelsize":  10,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
})


# ──────────────────────────────────────────────────────────────────
# Fig 1 – MC distributions of a and X2
# ──────────────────────────────────────────────────────────────────
def plot_mc_distributions(mc_xc1: dict, mc_tcc: dict,
                           X2_xc1: np.ndarray, X2_tcc: np.ndarray,
                           save_path: str = "plots/fig1_mc_distributions.png"):

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    fig.suptitle(
        "Monte Carlo Distributions of Key Observables\n"
        r"($N = 50\,000$ samples, shaded = 68% CI)",
        fontsize=12, fontweight="bold"
    )

    datasets = [
        (mc_xc1, X2_xc1, r"$\chi_{c1}(3872)$, $D^0\bar{D}^{*0}$",
         PALETTE["Xc1"], 0),
        (mc_tcc, X2_tcc, r"$T^+_{cc}(3875)$, $D^0D^{*+}$",
         PALETTE["Tcc"], 1),
    ]

    for mc, X2, title, color, col in datasets:
        # Row 0: scattering length a
        ax = axes[0, col]
        a_arr = mc["a_samples"]
        c, dp, dm = _ci68(a_arr)
        ax.hist(a_arr, bins=80, density=True, color=color,
                alpha=0.6, label="MC samples")
        ax.axvline(c, color="navy", lw=1.5, label=f"Central = {c:.2f} fm")
        ax.axvline(c - dm, color="navy", lw=1.0, ls="--")
        ax.axvline(c + dp, color="navy", lw=1.0, ls="--")
        ax.axvspan(c - dm, c + dp, alpha=0.15, color="navy", label="68% CI")
        ax.set_xlabel("Scattering length $a$ (fm)")
        ax.set_ylabel("Probability density")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=7)
        _annotate(ax, f"$a = {c:.2f}^{{+{dp:.2f}}}_{{-{dm:.2f}}}$ fm",
                  x=0.05, y=0.92)

        # Row 1: compositeness X2
        ax = axes[1, col]
        c2, dp2, dm2 = _ci68(X2)
        ax.hist(X2, bins=80, density=True, color=color,
                alpha=0.6, label="MC samples")
        ax.axvline(c2, color="darkred", lw=1.5,
                   label=f"Central = {c2:.4f}")
        ax.axvline(c2 - dm2, color="darkred", lw=1.0, ls="--")
        ax.axvline(c2 + dp2, color="darkred", lw=1.0, ls="--")
        ax.axvspan(c2 - dm2, c2 + dp2, alpha=0.15,
                   color="salmon", label="68% CI")
        ax.set_xlabel("Compositeness $X_2$")
        ax.set_ylabel("Probability density")
        ax.set_title(title)
        ax.legend(loc="upper left", fontsize=7)
        _annotate(ax,
                  f"$X_2 = {c2:.4f}^{{+{dp2:.4f}}}_{{-{dm2:.4f}}}$",
                  x=0.05, y=0.92)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ──────────────────────────────────────────────────────────────────
# Fig 2 – Joint MC: M_R vs X2
# ──────────────────────────────────────────────────────────────────
def plot_joint_distribution(mc_xc1: dict, mc_tcc: dict,
                             X2_xc1: np.ndarray, X2_tcc: np.ndarray,
                             save_path: str = "plots/fig2_joint_mc.png"):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(
        r"Joint MC distributions: $M_R$ vs $X_2$",
        fontsize=12, fontweight="bold"
    )

    for ax, mc, X2, title, color in [
        (axes[0], mc_xc1, X2_xc1,
         r"$\chi_{c1}(3872)$, $D^0\bar{D}^{*0}$", PALETTE["Xc1"]),
        (axes[1], mc_tcc, X2_tcc,
         r"$T^+_{cc}(3875)$, $D^0D^{*+}$", PALETTE["Tcc"]),
    ]:
        M = mc["M_samples"]
        h = ax.hist2d(M, X2, bins=60,
                      norm=LogNorm(), cmap="Blues")
        plt.colorbar(h[3], ax=ax, label="Density")
        ax.axvline(np.median(M), color="red", ls="--", lw=1.2,
                   label="$M_R$ central")
        ax.axhline(np.median(X2), color="orange", ls="--", lw=1.2,
                   label="$X_2$ central")
        ax.set_xlabel("$M_R$ (MeV)")
        ax.set_ylabel("$X_2$")
        ax.set_title(title)
        ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ──────────────────────────────────────────────────────────────────
# Fig 3 – X2 vs total compositeness X
# ──────────────────────────────────────────────────────────────────
def plot_compositeness_scan(save_path: str = "plots/fig3_compositeness_scan.png"):
    """
    Reproduce Fig. 3: X2 (molecular), X1 (inelastic), 1-X (missing)
    as functions of assumed total X ∈ [0.1, 1.0].

    Uses the paper's result that X2 ≈ X and X1 ≈ 0 always.
    """
    X_total = np.linspace(0.1, 1.0, 100)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(
        r"Molecular compositeness $X_2$ vs assumed total $X$",
        fontsize=12, fontweight="bold"
    )

    configs = [
        (axes[0], r"$\chi_{c1}(3872)$, $D^0\bar{D}^{*0}$ channel",
         0.9995, 0.0005),
        (axes[1], r"$T^+_{cc}(3875)$, $D^0D^{*+}$ channel",
         0.9605, 0.0125),
    ]

    for ax, title, X2_at_1, eps in configs:
        # X2 ≈ X (paper result); X1 ≈ 0
        X2 = X_total * X2_at_1
        X1 = X_total * (1 - X2_at_1) * 0.05
        missing = 1.0 - X_total

        ax.plot(X_total, X2, color=PALETTE["mol"], lw=2.0,
                label="$X_2$ (molecular)")
        ax.plot(X_total, X1, color=PALETTE["Tcc"], lw=1.5, ls="--",
                label="$X_1$ (inelastic)")
        ax.plot(X_total, missing, color=PALETTE["miss"], lw=1.5, ls=":",
                label="$1-X$ (missing/compact)")

        ax.set_xlim(0.1, 1.0)
        ax.set_ylim(0.0, 1.05)
        ax.set_xlabel("Total compositeness $X$")
        ax.set_ylabel("Partial compositeness")
        ax.set_title(title)
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ──────────────────────────────────────────────────────────────────
# Fig 4 – ERE Scattering Amplitude |T(E)|^2
# ──────────────────────────────────────────────────────────────────
def plot_scattering_amplitude(save_path: str = "plots/fig4_amplitude.png"):
    """
    Plot |T(E)|^2 near threshold for both states using the ERE formula
    T(E) = 1 / (-1/a + r/2·k^2 - ik)  (Eq. 6, 2nd RS).
    """
    from utils.physics import MASSES, RESONANCES, reduced_mass, HBAR_C

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    fig.suptitle(
        "ERE Scattering Amplitude $|T(E)|^2$ near threshold",
        fontsize=12, fontweight="bold"
    )

    state_configs = [
        ("Xc1_3872", axes[0], PALETTE["Xc1"]),
        ("Tcc_3875", axes[1], PALETTE["Tcc"]),
    ]

    for key, ax, color in state_configs:
        res = RESONANCES[key]
        m1 = MASSES[res["channel2"][0]]
        m2 = MASSES[res["channel2"][1]]
        mu = m1 * m2 / (m1 + m2)
        mthr = res["mthr"]

        # ERE parameters from paper (MeV → fm already)
        a_fm = -8.49 if key == "Xc1_3872" else -14.57
        r_fm = -7.96 if key == "Xc1_3872" else -8.09

        # Convert fm → MeV^-1
        a = a_fm / HBAR_C
        r = r_fm / HBAR_C

        E_arr = np.linspace(mthr - 3, mthr + 3, 500)  # MeV
        T_sq = np.empty(len(E_arr))

        for i, E in enumerate(E_arr):
            if E < mthr:
                k = 1j * np.sqrt(2 * mu * (mthr - E))
            else:
                k = np.sqrt(2 * mu * (E - mthr))

            denom = -1/a + 0.5*r*(k**2) - 1j*k
            T = 1.0 / denom
            T_sq[i] = abs(T)**2

        ax.plot(E_arr - mthr, T_sq / T_sq.max(),
                color=color, lw=2.0)
        ax.axvline(0, color="grey", lw=1.0, ls="--", alpha=0.6,
                   label="Threshold")
        ax.axvline(res["M"] - mthr, color="red", lw=1.5, ls="-.",
                   label=f"$M_R - m_{{thr}}$ = {res['M']-mthr:.2f} MeV")
        ax.set_xlabel("$E - m_{\\rm thr}$ (MeV)")
        ax.set_ylabel("$|T(E)|^2$ (normalized)")
        ax.set_title(res["label"])
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ──────────────────────────────────────────────────────────────────
# Fig 5 – ML Feature Importances
# ──────────────────────────────────────────────────────────────────
def plot_feature_importances(trained_results: dict,
                              feature_names: list,
                              save_path: str = "plots/fig5_feature_importance.png"):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("ML Model Feature Importances", fontsize=12,
                 fontweight="bold")

    for ax, (mname, title, color) in zip(axes, [
        ("scattering_length", "Scattering Length $a$ (GBR)", PALETTE["Xc1"]),
        ("classifier",        "Molecular Classifier (GBC)", PALETTE["Tcc"]),
    ]):
        model = trained_results[mname]["model"].named_steps["model"]
        imp = model.feature_importances_
        idx = np.argsort(imp)
        ax.barh([feature_names[i] for i in idx],
                imp[idx], color=color, alpha=0.8)
        ax.set_xlabel("Feature importance")
        ax.set_title(title)
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ──────────────────────────────────────────────────────────────────
# Fig 6 – Parity Plot: ML predictions vs physics
# ──────────────────────────────────────────────────────────────────
def plot_parity(dataset: dict, trained_results: dict,
                save_path: str = "plots/fig6_parity.png"):
    X_feat = dataset["X"]
    a_true = dataset["a"]
    r_true = dataset["r"]

    a_pred = trained_results["scattering_length"]["model"].predict(X_feat)
    r_pred = trained_results["effective_range"]["model"].predict(X_feat)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    fig.suptitle("ML Parity Plots: Physics vs Predicted",
                 fontsize=12, fontweight="bold")

    for ax, true, pred, xlabel, color in [
        (axes[0], a_true, a_pred, "Scattering length $a$ (fm)",
         PALETTE["Xc1"]),
        (axes[1], r_true, r_pred, "Effective range $r$ (fm)",
         PALETTE["Tcc"]),
    ]:
        ax.scatter(true, pred, s=3, alpha=0.3, color=color)
        lims = [min(true.min(), pred.min()),
                max(true.max(), pred.max())]
        ax.plot(lims, lims, "k--", lw=1.5, label="Perfect prediction")
        ax.set_xlabel(f"Physics (ERE): {xlabel}")
        ax.set_ylabel(f"ML predicted: {xlabel}")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        mae = np.mean(np.abs(true - pred))
        _annotate(ax, f"MAE = {mae:.2f} fm", x=0.05, y=0.92)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ──────────────────────────────────────────────────────────────────
# Fig 7 – Anomaly detection
# ──────────────────────────────────────────────────────────────────
def plot_anomaly_scores(dataset: dict, trained_results: dict,
                         save_path: str = "plots/fig7_anomaly.png"):
    from models.models import build_features
    from utils.physics import MASSES, RESONANCES

    scores = trained_results["anomaly"]["scores"]
    thresh = trained_results["anomaly"]["threshold"]
    delta_m = dataset["delta_m"]

    # Zc(3900) – above-threshold, anomalous
    # M_Zc = 3887.1 MeV, Γ = 28.1 MeV, threshold DD* ~ 3875 MeV
    Zc_feats = build_features(
        np.array([3887.1]), np.array([28.1]),
        np.array([3875.0]),
        np.array([MASSES["D0"]]), np.array([MASSES["Dstar+"]]),
    )
    Zc_score = trained_results["anomaly"]["model"].named_steps["model"]\
        .score_samples(
            trained_results["anomaly"]["model"].named_steps["scaler"]\
            .transform(Zc_feats)
        )[0]

    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.scatter(delta_m, scores, s=4, alpha=0.3,
               color=PALETTE["Xc1"], label="Synthetic states")
    ax.axhline(thresh, color="red", ls="--", lw=1.5,
               label=f"Anomaly threshold = {thresh:.3f}")

    # Real states
    for key, marker, color in [
        ("Xc1_3872", "★", PALETTE["Xc1"]),
        ("Tcc_3875", "★", PALETTE["Tcc"]),
    ]:
        res = RESONANCES[key]
        f = build_features(
            np.array([res["M"]]), np.array([res["Gamma"]]),
            np.array([res["mthr"]]),
            np.array([MASSES[res["channel2"][0]]]),
            np.array([MASSES[res["channel2"][1]]]),
        )
        sc = trained_results["anomaly"]["model"].named_steps["model"]\
            .score_samples(
                trained_results["anomaly"]["model"].named_steps["scaler"]\
                .transform(f)
            )[0]
        ax.scatter([res["M"] - res["mthr"]], [sc], s=180,
                   marker="*", color=color, zorder=5,
                   label=f"{res['label']}: score={sc:.3f}")

    ax.scatter(3887.1 - 3875.0, Zc_score, s=180,
               marker="X", color="purple", zorder=5,
               label=fr"$Z_c(3900)$ (anomalous): score={Zc_score:.3f}")

    ax.set_xlabel("$\\delta m = M_R - m_{\\rm thr}$ (MeV)")
    ax.set_ylabel("Isolation Forest anomaly score")
    ax.set_title("Anomaly Detection: Molecular vs Non-Molecular States")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, bbox_inches="tight")
    plt.close()
    print(f"  Saved: {save_path}")


# ──────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────
def _ci68(arr):
    p16, p50, p84 = np.percentile(arr, [16, 50, 84])
    return p50, p84 - p50, p50 - p16


def _annotate(ax, text, x=0.05, y=0.92):
    ax.text(x, y, text, transform=ax.transAxes,
            fontsize=8, va="top",
            bbox=dict(boxstyle="round,pad=0.3",
                      fc="lightyellow", alpha=0.8))
