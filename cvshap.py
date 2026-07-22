"""
Biomass Pyrolysis Analysis
Target: Liquid phase
Feature Selection: RF, RF-SHAP, XGB, XGB-SHAP, OPTICS, K-means, HVGS, Spearman
SHAP version: 0.48.0
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold, cross_val_score
from sklearn.cluster import OPTICS, KMeans
from scipy.stats import spearmanr
import xgboost as xgb
import shap
import warnings
warnings.filterwarnings('ignore')

RANDOM_STATE = 42
N_SPLITS = 5
SHAP_SAMPLE_SIZE = 100

print(f"SHAP version: {shap.__version__}")

# ============================================================
# 1. データ読み込みと前処理
# ============================================================
df = pd.read_csv('pyrolysis.csv')

print("\n=== 元データの形状 ===")
print(f"Shape: {df.shape}")

# ターゲット変数が空の行を削除
df = df.dropna(subset=['Liquid phase'])
print(f"\n=== ターゲット空欄削除後 ===")
print(f"Shape: {df.shape}")

# Solid phase, Gas phase を削除
df = df.drop(columns=['Solid phase', 'Gas phase'], errors='ignore')

# Biomass species や Index のような非数値列は特徴から除外
drop_cols = [c for c in ['Index', 'Biomass species'] if c in df.columns]
df_model = df.drop(columns=drop_cols, errors='ignore')

# 全列を数値化（変換不能はNaN）
for col in df_model.columns:
    df_model[col] = pd.to_numeric(df_model[col], errors='coerce')

# 空欄(NaN)を0で埋める
df_model = df_model.fillna(0)

print("\n=== 前処理後の最終データ形状 ===")
print(f"Shape: {df_model.shape}")

print("\n=== ターゲット変数 (Liquid phase) の分布 ===")
print(df_model['Liquid phase'].describe())

# 特徴量とターゲットの分離
X = df_model.drop(columns=['Liquid phase'])
y = df_model['Liquid phase']

feature_names_full = X.columns.tolist()
print(f"\n=== 全特徴量 ({len(feature_names_full)}個) ===")
print(feature_names_full)


# ============================================================
# 2. 補助関数
# ============================================================
def cv_r2(X_data, y_data, n_splits=N_SPLITS, random_state=RANDOM_STATE):
    """指定特徴量セットでのRF回帰によるCV R2スコア"""
    model = RandomForestRegressor(n_estimators=200, random_state=random_state)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)
    scores = cross_val_score(model, X_data, y_data, cv=kf, scoring='r2')
    return scores.mean()


def get_top_n_features(importance_series, n):
    """importance_seriesから上位n個の特徴量名を返す"""
    return importance_series.sort_values(ascending=False).head(n).index.tolist()


def get_shap_sample(X_data, y_data, sample_size=SHAP_SAMPLE_SIZE, random_state=RANDOM_STATE):
    """SHAP計算用にランダムサンプリング(最大100件)"""
    n = min(sample_size, len(X_data))
    X_sample = X_data.sample(n=n, random_state=random_state)
    y_sample = y_data.loc[X_sample.index]
    return X_sample, y_sample


# ============================================================
# 3. 各特徴選択アルゴリズムの実装
# ============================================================

# ---------- 3.1 Random Forest (RF) ----------
def rf_importance(X_data, y_data):
    model = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE)
    model.fit(X_data, y_data)
    return pd.Series(model.feature_importances_, index=X_data.columns)


# ---------- 3.2 RF-SHAP (100サンプルランダム抽出) ----------
def rf_shap_importance(X_data, y_data):
    model = RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE)
    model.fit(X_data, y_data)

    X_sample, _ = get_shap_sample(X_data, y_data)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)  # SHAP 0.48.0 API
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    return pd.Series(mean_abs_shap, index=X_data.columns)


# ---------- 3.3 XGBoost (XGB) ----------
def xgb_importance(X_data, y_data):
    model = xgb.XGBRegressor(n_estimators=200, random_state=RANDOM_STATE, verbosity=0)
    model.fit(X_data, y_data)
    return pd.Series(model.feature_importances_, index=X_data.columns)


# ---------- 3.4 XGB-SHAP (100サンプルランダム抽出) ----------
def xgb_shap_importance(X_data, y_data):
    model = xgb.XGBRegressor(n_estimators=200, random_state=RANDOM_STATE, verbosity=0)
    model.fit(X_data, y_data)

    X_sample, _ = get_shap_sample(X_data, y_data)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_sample)  # SHAP 0.48.0 API
    mean_abs_shap = np.abs(shap_values.values).mean(axis=0)
    return pd.Series(mean_abs_shap, index=X_data.columns)


# ---------- 3.5 OPTICS (クラスタベース分散) ----------
def optics_importance(X_data, y_data):
    """
    各特徴量ごとに1次元OPTICSクラスタリングを実施し、
    クラスタ間分散(Between-cluster variance)を重要度スコアとする。
    スコアが高い = その特徴でクラスタリングした際にターゲットの
    グループ間分散が大きい = 重要な特徴、と解釈。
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


# ---------- 3.6 K-means (クラスタベース分散) ----------
def kmeans_importance(X_data, y_data, n_clusters=3):
    """
    各特徴量ごとに1次元K-meansクラスタリング(k=3)を実施し、
    クラスタ間分散(Between-cluster variance)を重要度スコアとする。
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
                clustering = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit(feature_vals)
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


# ---------- 3.7 Highly Variable Gene Selection (HVGS, 分散ベース) ----------
def hvgs_importance(X_data, y_data):
    """
    HVGS: 各特徴量の分散(Variance)そのものを重要度スコアとする。
    """
    variance = X_data.var()
    return variance


# ---------- 3.8 Spearman correlation ----------
def spearman_importance(X_data, y_data):
    importance = {}
    for col in X_data.columns:
        corr, _ = spearmanr(X_data[col], y_data)
        importance[col] = abs(corr) if not np.isnan(corr) else 0
    return pd.Series(importance)


# ============================================================
# 4. メイン分析ループ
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

    # ---- Step 1: フルセットで重要度計算 → Top6選択 ----
    importance_full = importance_func(X, y)
    top6_features = get_top_n_features(importance_full, 6)
    print(f"Top 6 features: {top6_features}")

    # ---- Step 2: Top6特徴でCV R2評価 ----
    X_top6 = X[top6_features]
    cv6_score = cv_r2(X_top6, y)
    print(f"CV R2 (Top6): {cv6_score:.3f}")

    # ---- Step 3: フルセットから最重要特徴を除外 → reduced dataset ----
    highest_feature = get_top_n_features(importance_full, 1)[0]
    X_reduced = X.drop(columns=[highest_feature])
    print(f"Removed highest feature: {highest_feature}")

    # ---- Step 4: reduced datasetで再計算 → Top5選択 ----
    importance_reduced = importance_func(X_reduced, y)
    top5_features = get_top_n_features(importance_reduced, 5)
    print(f"Top 5 features (from reduced set): {top5_features}")

    results.append({
        'Method': method_name,
        'CV6': round(cv6_score, 3),
        'Top6_Features': ', '.join(top6_features),
        'Top5_Features_Reduced': ', '.join(top5_features)
    })


# ============================================================
# 5. サマリーテーブル作成と保存
# ============================================================
summary_df = pd.DataFrame(results)
summary_df = summary_df[['Method', 'CV6', 'Top6_Features', 'Top5_Features_Reduced']]

print("\n\n=== Summary Table ===")
print(summary_df.to_string(index=False))

summary_df.to_csv('result.csv', index=False)
print("\n'result.csv' に保存しました。")