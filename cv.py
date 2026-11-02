"""
Biomass Pyrolysis Analysis
Target: Liquid phase
Feature Selection: RF, RF-SHAP, XGB, XGB-SHAP, OPTICS, K-means, HVGS, Spearman
SHAP version: 0.48.0

Leakage-free evaluation:
  - Feature selection (Top-6 and the reduced-set Top-5) is performed INSIDE each
    training fold only. The validation fold is never used for selection,
    importance computation, clustering, or SHAP sampling.
  - Reported CV R2 is the mean over repeated K-fold validation scores, with a
    95% CI (t-distribution), 3 decimal places.
  - Final feature lists (for interpretation only) are selected on the full data
    and are NOT used to compute the reported R2.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RepeatedKFold
from sklearn.metrics import r2_score
from sklearn.cluster import OPTICS, KMeans
from scipy.stats import spearmanr, t
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings('ignore')

RANDOM_STATE = 42
N_SPLITS = 5
N_REPEATS = 3
SHAP_SAMPLE_SIZE = 100  # 100
CI_LEVEL = 0.95

print(f"SHAP version: {shap.__version__}")

# ============================================================
# 1. Data loading and preprocessing
# ============================================================
df = pd.read_csv('pyrolysis.csv')

print("\n=== Original data shape ===")
print(f"Shape: {df.shape}")

# Remove rows where the target variable is missing
df = df.dropna(subset=['Liquid phase'])
print("\n=== After removing rows with missing target ===")
print(f"Shape: {df.shape}")

# Drop Solid phase and Gas phase (other target-related outputs; avoids target leakage)
df = df.drop(columns=['Solid phase', 'Gas phase'], errors='ignore')

# Exclude non-numeric columns such as Biomass species and Index from the features
drop_cols = [c for c in ['Index', 'Biomass species'] if c in df.columns]
df_model = df.drop(columns=drop_cols, errors='ignore')

# Convert all columns to numeric (non-convertible values become NaN)
for col in df_model.columns:
    df_model[col] = pd.to_numeric(df_model[col], errors='coerce')

# Fill missing values with the constant 0.
# This is a fixed constant (no statistics learned from data), so it does not leak.
df_model = df_model.fillna(0).reset_index(drop=True)

print("\n=== Final data shape after preprocessing ===")
print(f"Shape: {df_model.shape}")

print("\n=== Target variable (Liquid phase) distribution ===")
print(df_model['Liquid phase'].describe())

# Separate features and target
X = df_model.drop(columns=['Liquid phase'])
y = df_model['Liquid phase']

feature_names_full = X.columns.tolist()
print(f"\n=== All features ({len(feature_names_full)}) ===")
print(feature_names_full)


# ============================================================
# 2. Helper functions
# ============================================================
def get_top_n_features(importance_series, n):
    """Return the names of the top-n features from an importance series."""
    return importance_series.sort_values(ascending=False).head(n).index.tolist()


def get_shap_sample(X_data, sample_size=SHAP_SAMPLE_SIZE, random_state=RANDOM_STATE):
    """Random sampling of the (training) data for SHAP computation."""
    n = min(sample_size, len(X_data))
    return X_data.sample(n=n, random_state=random_state)


def mean_and_ci(scores, ci_level=CI_LEVEL):
    """Mean and t-based confidence interval of a set of fold scores."""
    scores = np.asarray(scores, dtype=float)
    n = len(scores)
    mean_score = scores.mean()
    sem = scores.std(ddof=1) / np.sqrt(n)
    t_crit = t.ppf((1 + ci_level) / 2, df=n - 1)
    return mean_score, mean_score - t_crit * sem, mean_score + t_crit * sem


def format_ci(mean_score, ci_lower, ci_upper):
    """Format as 'mean [lower, upper]' with 3 decimal places."""
    return f"{mean_score:.3f} [{ci_lower:.3f}, {ci_upper:.3f}]"


# ============================================================
# 3. Feature selection algorithms
#    (each function receives ONLY the data it is allowed to see)
# ============================================================

# ---------- 3.1 Random Forest (RF) ----------
def rf_importance(X_data, y_data):
    model = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE)
    model.fit(X_data, y_data)
    return pd.Series(model.feature_importances_, index=X_data.columns)


# ---------- 3.2 RF-SHAP ----------
def rf_shap_importance(X_data, y_data):
    model = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE)
    model.fit(X_data, y_data)

    X_sample = get_shap_sample(X_data)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)  # SHAP 0.48.0 API
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    return pd.Series(mean_abs_shap, index=X_data.columns)


# ---------- 3.3 XGBoost (XGB) ----------
def xgb_importance(X_data, y_data):
    model = xgb.XGBRegressor(n_estimators=200, random_state=RANDOM_STATE, verbosity=0)
    model.fit(X_data, y_data)
    return pd.Series(model.feature_importances_, index=X_data.columns)


# ---------- 3.4 XGB-SHAP ----------
def xgb_shap_importance(X_data, y_data):
    model = xgb.XGBRegressor(n_estimators=200, random_state=RANDOM_STATE, verbosity=0)
    model.fit(X_data, y_data)

    X_sample = get_shap_sample(X_data)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)  # SHAP 0.48.0 API
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    return pd.Series(mean_abs_shap, index=X_data.columns)


# ---------- 3.5 OPTICS (cluster-based variance) ----------
def optics_importance(X_data, y_data):
    """
    1-D OPTICS clustering per feature; the between-cluster variance ratio of the
    target is the importance score. Computed on training data only.
    """
    importance = {}
    y_vals = y_data.values
    overall_mean = y_vals.mean()
    ss_total = ((y_vals - overall_mean) ** 2).sum()

    for col in X_data.columns:
        feature_vals = X_data[[col]].values
        try:
            clustering = OPTICS(min_samples=5).fit(feature_vals)
            labels = clustering.labels_
            valid_mask = labels != -1

            if valid_mask.sum() > 1 and len(set(labels[valid_mask])) > 1:
                unique_labels = set(labels[valid_mask])
                groups = [y_vals[labels == lab] for lab in unique_labels]
                groups = [g for g in groups if len(g) > 0]

                if len(groups) > 1 and ss_total > 0:
                    ss_between = sum(
                        len(g) * (g.mean() - overall_mean) ** 2 for g in groups
                    )
                    score = ss_between / ss_total
                else:
                    score = 0
            else:
                score = 0
        except Exception:
            score = 0
        importance[col] = score
    return pd.Series(importance)


# ---------- 3.6 K-means (cluster-based variance) ----------
def kmeans_importance(X_data, y_data, n_clusters=3):
    """
    1-D K-means clustering (k=3) per feature; the between-cluster variance ratio
    of the target is the importance score. Computed on training data only.
    """
    importance = {}
    y_vals = y_data.values
    overall_mean = y_vals.mean()
    ss_total = ((y_vals - overall_mean) ** 2).sum()

    for col in X_data.columns:
        feature_vals = X_data[[col]].values
        try:
            k = min(n_clusters, len(np.unique(feature_vals)))
            if k < 2:
                score = 0
            else:
                clustering = KMeans(n_clusters=k, random_state=RANDOM_STATE,
                                    n_init=10).fit(feature_vals)
                labels = clustering.labels_
                unique_labels = set(labels)
                groups = [y_vals[labels == lab] for lab in unique_labels]
                groups = [g for g in groups if len(g) > 0]

                if len(groups) > 1 and ss_total > 0:
                    ss_between = sum(
                        len(g) * (g.mean() - overall_mean) ** 2 for g in groups
                    )
                    score = ss_between / ss_total
                else:
                    score = 0
        except Exception:
            score = 0
        importance[col] = score
    return pd.Series(importance)


# ---------- 3.7 Highly Variable Gene Selection (HVGS, variance-based) ----------
def hvgs_importance(X_data, y_data):
    """HVGS: variance of each feature (training data only)."""
    return X_data.var()


# ---------- 3.8 Spearman correlation ----------
def spearman_importance(X_data, y_data):
    importance = {}
    for col in X_data.columns:
        corr, _ = spearmanr(X_data[col], y_data)
        importance[col] = abs(corr) if not np.isnan(corr) else 0
    return pd.Series(importance)


# ============================================================
# 4. Leakage-free cross-validation
# ============================================================
def select_features(importance_func, X_tr, y_tr, n_top, remove_top1=False):
    """
    Feature selection using TRAINING data only.
      remove_top1=False: Top-n from the full training feature set.
      remove_top1=True : remove the top-1 feature first, then Top-n from the rest.
    Returns (selected_features, removed_feature_or_None).
    """
    imp_full = importance_func(X_tr, y_tr)
    if not remove_top1:
        return get_top_n_features(imp_full, n_top), None

    highest = get_top_n_features(imp_full, 1)[0]
    X_reduced = X_tr.drop(columns=[highest])
    imp_reduced = importance_func(X_reduced, y_tr)
    return get_top_n_features(imp_reduced, n_top), highest


def nested_cv_scores(importance_func, X_data, y_data, n_top, remove_top1):
    """
    For every outer fold:
      1) select features using the training portion only,
      2) fit the RF regressor on the training portion with those features,
      3) score R2 on the untouched validation portion.
    Returns the list of per-fold R2 scores.
    """
    rkf = RepeatedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                        random_state=RANDOM_STATE)
    scores = []
    for train_idx, val_idx in rkf.split(X_data):
        X_tr, X_val = X_data.iloc[train_idx], X_data.iloc[val_idx]
        y_tr, y_val = y_data.iloc[train_idx], y_data.iloc[val_idx]

        # Feature selection on training data only
        feats, _ = select_features(importance_func, X_tr, y_tr, n_top, remove_top1)

        # Model fit on training data only
        model = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE)
        model.fit(X_tr[feats], y_tr)

        # Evaluation on the held-out validation fold
        scores.append(r2_score(y_val, model.predict(X_val[feats])))
    return scores


# ============================================================
# 5. Main analysis loop
# ============================================================
methods = {
    'RF': rf_importance,
    'RF-SHAP': rf_shap_importance,
    'XGB': xgb_importance,
    'XGB-SHAP': xgb_shap_importance,
    'OPTICS': optics_importance,
    'K-means': kmeans_importance,
    'HVGS': hvgs_importance,
    'Spearman': spearman_importance,
}

results = []

for method_name, importance_func in methods.items():
    print(f"\n{'='*60}")
    print(f"Method: {method_name}")
    print(f"{'='*60}")

    # ---- Leakage-free CV: Top 6 features selected inside each training fold ----
    scores6 = nested_cv_scores(importance_func, X, y, n_top=6, remove_top1=False)
    cv6_mean, cv6_lo, cv6_hi = mean_and_ci(scores6)
    print(f"CV R2 (Top 6, nested): {format_ci(cv6_mean, cv6_lo, cv6_hi)} (95% CI)")

    # ---- Leakage-free CV: reduced set (top-1 removed) -> Top 5, inside each fold ----
    scores5 = nested_cv_scores(importance_func, X, y, n_top=5, remove_top1=True)
    cv5_mean, cv5_lo, cv5_hi = mean_and_ci(scores5)
    print(f"CV R2 (Top 5, reduced, nested): {format_ci(cv5_mean, cv5_lo, cv5_hi)} (95% CI)")

    # ---- Final feature lists on the FULL data (interpretation only, NOT used for R2) ----
    top6_final, _ = select_features(importance_func, X, y, 6, remove_top1=False)
    top5_final, removed_final = select_features(importance_func, X, y, 5, remove_top1=True)
    print(f"[Interpretation only] Top 6 features (full data): {top6_final}")
    print(f"[Interpretation only] Removed highest feature: {removed_final}")
    print(f"[Interpretation only] Top 5 features (reduced, full data): {top5_final}")

    results.append({
        'Method': method_name,
        'CV6_R2': f"{cv6_mean:.3f}",
        'CV6_CI95_Lower': f"{cv6_lo:.3f}",
        'CV6_CI95_Upper': f"{cv6_hi:.3f}",
        'CV6_R2_95CI': format_ci(cv6_mean, cv6_lo, cv6_hi),
        'Top6_Features': ', '.join(top6_final),
        'CV5_Reduced_R2': f"{cv5_mean:.3f}",
        'CV5_Reduced_CI95_Lower': f"{cv5_lo:.3f}",
        'CV5_Reduced_CI95_Upper': f"{cv5_hi:.3f}",
        'CV5_Reduced_R2_95CI': format_ci(cv5_mean, cv5_lo, cv5_hi),
        'Removed_Highest_Feature': removed_final,
        'Top5_Features_Reduced': ', '.join(top5_final),
    })


# ============================================================
# 6. Summary table creation and saving
# ============================================================
summary_df = pd.DataFrame(results)
summary_df = summary_df[[
    'Method',
    'CV6_R2', 'CV6_CI95_Lower', 'CV6_CI95_Upper', 'CV6_R2_95CI', 'Top6_Features',
    'CV5_Reduced_R2', 'CV5_Reduced_CI95_Lower', 'CV5_Reduced_CI95_Upper',
    'CV5_Reduced_R2_95CI', 'Removed_Highest_Feature', 'Top5_Features_Reduced'
]]

print("\n\n=== Summary Table (leakage-free CV R2 with 95% CI, 3 decimal places) ===")
print(summary_df[['Method', 'CV6_R2_95CI', 'Top6_Features',
                  'CV5_Reduced_R2_95CI', 'Top5_Features_Reduced']].to_string(index=False))

summary_df.to_csv('result.csv', index=False)
print("\nResults saved to 'result.csv'.")
