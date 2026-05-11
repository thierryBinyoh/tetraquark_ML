"""
models.py
=========
This my Machine-Learning Models for Near-Threshold Tetraquark Dynamics.

Tasks
-----
1. Regression  – Predict scattering length a and effective range r
                 from (M_R, Γ_R, m_thr) inputs.
2. Classification – Classify state as "molecular" (X2 > 0.9) vs
                    "compact/mixed" (X2 ≤ 0.9).
3. Uncertainty  – Ensemble / MC-Dropout for epistemic uncertainty.
4. Anomaly      – Isolation Forest flags states like Zc(3900)
                  that violate two-channel consistency.
"""

import numpy as np
from sklearn.ensemble import (
    GradientBoostingRegressor, GradientBoostingClassifier,
    RandomForestRegressor, RandomForestClassifier,
    IsolationForest
)
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics import mean_absolute_error, accuracy_score
from sklearn.neural_network import MLPRegressor, MLPClassifier
import warnings
warnings.filterwarnings("ignore")


# ══════════════════════════════════════════════════════════════════
# Feature Engineering
# ══════════════════════════════════════════════════════════════════

def build_features(M_R_arr: np.ndarray,
                   Gamma_R_arr: np.ndarray,
                   mthr_arr: np.ndarray,
                   m1_arr: np.ndarray,
                   m2_arr: np.ndarray) -> np.ndarray:
    """
    Construct physically motivated feature matrix.

    Features:
      f1 = δm = M_R - m_thr                   [MeV]  proximity to threshold
      f2 = Γ_R                                 [MeV]  total width
      f3 = μ = m1*m2/(m1+m2)                   [MeV]  reduced mass
      f4 = Γ_R / |δm|                                 width-to-binding ratio
      f5 = 1/mπ                                [fm]   pion range scale (const)
      f6 = log(|δm|)                                  log proximity
      f7 = μ * Γ_R                                    coupling proxy
      f8 = (M_R - m_thr) / Γ_R                        Q-factor
    """
    delta_m = M_R_arr - mthr_arr
    mu = m1_arr * m2_arr / (m1_arr + m2_arr)
    m_pi = 139.57  # MeV

    f1 = delta_m
    f2 = Gamma_R_arr
    f3 = mu
    f4 = Gamma_R_arr / (np.abs(delta_m) + 1e-6)
    f5 = np.full_like(M_R_arr, 197.3 / m_pi)    # ℏc/mπ in fm
    f6 = np.log(np.abs(delta_m) + 1e-6)
    f7 = mu * Gamma_R_arr
    f8 = delta_m / (Gamma_R_arr + 1e-6)

    X = np.column_stack([f1, f2, f3, f4, f5, f6, f7, f8])
    return X


FEATURE_NAMES = [
    "δm (MeV)", "Γ_R (MeV)", "μ (MeV)",
    "Γ/|δm|", "ℏc/mπ (fm)", "log|δm|",
    "μ·Γ (MeV²)", "δm/Γ"
]


# ══════════════════════════════════════════════════════════════════
# Dataset Generator  (physics-based synthetic data)
# ══════════════════════════════════════════════════════════════════

def generate_synthetic_dataset(N: int = 5000,
                                seed: int = 0) -> dict:
    """
    Generate a synthetic dataset by sampling physical parameters
    and computing ERE outputs via the exact formulas.

    This simulates a population of near-threshold hadronic states
    spanning a range of binding energies and widths.
    """
    from utils.physics import cm_momentum_2ndRS, ere_parameters, HBAR_C

    rng = np.random.default_rng(seed)

    # Sample physical parameters
    delta_m   = rng.uniform(-5.0, -0.01, N)       # MeV, sub-threshold
    Gamma_R   = np.abs(rng.normal(1.0, 0.8, N))   # MeV, widths
    Gamma_R   = np.clip(Gamma_R, 0.05, 5.0)

    # Masses: two charmed meson species
    m1 = rng.choice([1864.84, 1869.66], N)
    m2 = rng.choice([2006.85, 2010.26], N)
    mthr = m1 + m2
    M_R = mthr + delta_m

    a_arr = np.empty(N)
    r_arr = np.empty(N)
    X2_arr = np.empty(N)

    for i in range(N):
        kR = cm_momentum_2ndRS(M_R[i], Gamma_R[i], mthr[i], m1[i], m2[i])
        a, r = ere_parameters(kR)
        a_arr[i] = a if np.isfinite(a) else 0.0
        r_arr[i] = r if np.isfinite(r) else 0.0

        # Approximate molecular fraction from near-threshold criterion
        ki = abs(kR.imag)
        kr = abs(kR.real)
        kR_abs = abs(kR)
        X2_arr[i] = min((ki / (kR_abs + 1e-10))**2 * 1.5, 1.0)

    features = build_features(M_R, Gamma_R, mthr, m1, m2)

    # Classification labels: molecular (1) if X2 > 0.9
    labels = (X2_arr > 0.9).astype(int)

    mask = np.isfinite(a_arr) & np.isfinite(r_arr)
    return {
        "X":        features[mask],
        "a":        a_arr[mask],
        "r":        r_arr[mask],
        "X2":       X2_arr[mask],
        "labels":   labels[mask],
        "M_R":      M_R[mask],
        "Gamma_R":  Gamma_R[mask],
        "delta_m":  delta_m[mask],
    }


# ══════════════════════════════════════════════════════════════════
# Model 1 – Scattering Length Regressor
# ══════════════════════════════════════════════════════════════════

def build_scattering_length_model() -> Pipeline:
    """
    Gradient Boosting Regressor to predict scattering length a [fm].
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", GradientBoostingRegressor(
            n_estimators=400,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            min_samples_leaf=5,
            random_state=42
        ))
    ])


# ══════════════════════════════════════════════════════════════════
# Model 2 – Effective Range Regressor
# ══════════════════════════════════════════════════════════════════

def build_effective_range_model() -> Pipeline:
    """
    Random Forest Regressor to predict effective range r [fm].
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestRegressor(
            n_estimators=300,
            max_depth=8,
            min_samples_leaf=4,
            random_state=42
        ))
    ])


# ══════════════════════════════════════════════════════════════════
# Model 3 – Compositeness Classifier (molecular vs compact)
# ══════════════════════════════════════════════════════════════════

def build_classifier() -> Pipeline:
    """
    Gradient Boosting Classifier: molecular (X2>0.9) vs compact.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", GradientBoostingClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.08,
            subsample=0.85,
            random_state=42
        ))
    ])


# ══════════════════════════════════════════════════════════════════
# Model 4 – Neural Network (MLP) for compositeness regression
# ══════════════════════════════════════════════════════════════════

def build_mlp_regressor() -> Pipeline:
    """
    MLP Regressor to predict X2 (molecular compositeness fraction).
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", MLPRegressor(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            max_iter=500,
            learning_rate_init=0.001,
            early_stopping=True,
            validation_fraction=0.1,
            random_state=42
        ))
    ])


# ══════════════════════════════════════════════════════════════════
# Model 5 – Anomaly Detection (flags Zc(3900)-like states)
# ══════════════════════════════════════════════════════════════════

def build_anomaly_detector() -> Pipeline:
    """
    Isolation Forest to identify states inconsistent with the
    two-channel molecular picture (e.g. Zc(3900) with X2 > 1).
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", IsolationForest(
            n_estimators=200,
            contamination=0.05,    # ~5% anomalous states expected
            random_state=42
        ))
    ])


# ══════════════════════════════════════════════════════════════════
# Training & Evaluation
# ══════════════════════════════════════════════════════════════════

def train_and_evaluate(dataset: dict) -> dict:
    """
    Train all models and return performance metrics + trained models.
    """
    X     = dataset["X"]
    a_tgt = dataset["a"]
    r_tgt = dataset["r"]
    X2_tgt= dataset["X2"]
    y_cls = dataset["labels"]

    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    results = {}

    # ── Model 1: Scattering length ──────────────────────────────
    m1 = build_scattering_length_model()
    m1.fit(X, a_tgt)
    cv_mae_a = -cross_val_score(
        m1, X, a_tgt, cv=kf,
        scoring="neg_mean_absolute_error"
    )
    results["scattering_length"] = {
        "model":   m1,
        "cv_mae":  cv_mae_a,
        "mae_mean": cv_mae_a.mean(),
        "mae_std":  cv_mae_a.std(),
    }

    # ── Model 2: Effective range ────────────────────────────────
    m2 = build_effective_range_model()
    m2.fit(X, r_tgt)
    cv_mae_r = -cross_val_score(
        m2, X, r_tgt, cv=kf,
        scoring="neg_mean_absolute_error"
    )
    results["effective_range"] = {
        "model":   m2,
        "cv_mae":  cv_mae_r,
        "mae_mean": cv_mae_r.mean(),
        "mae_std":  cv_mae_r.std(),
    }

    # ── Model 3: Classifier ─────────────────────────────────────
    m3 = build_classifier()
    m3.fit(X, y_cls)
    cv_acc = cross_val_score(m3, X, y_cls, cv=kf, scoring="accuracy")
    results["classifier"] = {
        "model":      m3,
        "cv_acc":     cv_acc,
        "acc_mean":   cv_acc.mean(),
        "acc_std":    cv_acc.std(),
    }

    # ── Model 4: MLP for X2 ─────────────────────────────────────
    m4 = build_mlp_regressor()
    m4.fit(X, X2_tgt)
    cv_mae_X2 = -cross_val_score(
        m4, X, X2_tgt, cv=kf,
        scoring="neg_mean_absolute_error"
    )
    results["mlp_X2"] = {
        "model":   m4,
        "cv_mae":  cv_mae_X2,
        "mae_mean": cv_mae_X2.mean(),
        "mae_std":  cv_mae_X2.std(),
    }

    # ── Model 5: Anomaly detector ───────────────────────────────
    m5 = build_anomaly_detector()
    m5.fit(X)
    anomaly_scores = m5.named_steps["model"].score_samples(
        m5.named_steps["scaler"].transform(X)
    )
    results["anomaly"] = {
        "model":         m5,
        "scores":        anomaly_scores,
        "threshold":     np.percentile(anomaly_scores, 5),
    }

    return results


# ══════════════════════════════════════════════════════════════════
# Predict on real tetraquark states
# ══════════════════════════════════════════════════════════════════

def predict_real_states(trained_results: dict) -> dict:
    """
    Apply trained models to the actual χc1(3872) and Tcc+ parameters.
    """
    from utils.physics import MASSES, RESONANCES

    predictions = {}

    for key, res in RESONANCES.items():
        m1 = MASSES[res["channel2"][0]]
        m2 = MASSES[res["channel2"][1]]
        M_R = np.array([res["M"]])
        G_R = np.array([res["Gamma"]])
        mthr = np.array([res["mthr"]])
        m1_arr = np.array([m1])
        m2_arr = np.array([m2])

        feats = build_features(M_R, G_R, mthr, m1_arr, m2_arr)

        pred = {"label": res["label"], "features": feats}

        for model_name, mres in trained_results.items():
            if model_name == "anomaly":
                score = mres["model"].named_steps["model"].score_samples(
                    mres["model"].named_steps["scaler"].transform(feats)
                )[0]
                is_anomaly = score < mres["threshold"]
                pred["anomaly_score"] = score
                pred["is_anomaly"] = is_anomaly
            elif model_name == "classifier":
                cls = mres["model"].predict(feats)[0]
                prob = mres["model"].predict_proba(feats)[0]
                pred["class"] = cls
                pred["prob_molecular"] = prob[1]
            elif model_name == "scattering_length":
                pred["a_predicted_fm"] = mres["model"].predict(feats)[0]
            elif model_name == "effective_range":
                pred["r_predicted_fm"] = mres["model"].predict(feats)[0]
            elif model_name == "mlp_X2":
                pred["X2_predicted"] = mres["model"].predict(feats)[0]

        predictions[key] = pred

    return predictions
