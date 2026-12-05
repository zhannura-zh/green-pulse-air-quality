
import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    adjusted_rand_score,
)
from sklearn.neighbors import NearestNeighbors

try:
    import umap
    HAS_UMAP = True
except ImportError:
    from sklearn.manifold import TSNE
    HAS_UMAP = False

from src.data_loader import download_and_prepare_beijing

SEEDS = [42, 100, 2026, 777, 999]  # 5 прогонов по общим правилам проекта

CLUSTER_FEATURES = [
    "PM25_mean", "PM10_mean", "SO2_mean", "NO2_mean", "CO_mean", "O3_mean",
    "TEMP_mean", "PRES_mean", "WSPM_mean", "TEMP_DEWP_spread", "SO2_NO2_ratio"
]


def run_eda(df: pd.DataFrame, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    summary = df[CLUSTER_FEATURES].describe().T[["mean", "std", "50%", "min", "max"]]
    summary.to_csv(os.path.join(out_dir, "eda_summary.csv"))

    # Корреляционная матрица
    plt.figure(figsize=(10, 8))
    sns.heatmap(df[CLUSTER_FEATURES].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("EDA: Correlation Matrix of Pollutants & Meteorology (Beijing)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig1_eda_corr.png"), dpi=150)
    plt.close()

    # Распределение PM2.5 по зонам (задел под тезис Stage 3)
    plt.figure(figsize=(9, 5))
    sns.boxplot(data=df, x="zone", y="PM25_mean", showfliers=False)
    plt.xticks(rotation=20)
    plt.title("PM2.5 Distribution Across District Types (Before Sensor Masking)")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig1_eda_zones.png"), dpi=150)
    plt.close()


def select_optimal_k(X_scaled: np.ndarray, k_range=range(2, 8)):
    """Выбор числа кластеров по 4 критериям (Silhouette, Calinski-Harabasz, Davies-Bouldin, GMM BIC)."""
    records = []
    for k in k_range:
        sil_runs, ch_runs, db_runs, bic_runs = [], [], [], []
        for seed in SEEDS:
            km = KMeans(n_clusters=k, n_init=10, random_state=seed)
            labels = km.fit_predict(X_scaled)
            sil_runs.append(silhouette_score(X_scaled, labels, sample_size=5000, random_state=seed))
            ch_runs.append(calinski_harabasz_score(X_scaled, labels))
            db_runs.append(davies_bouldin_score(X_scaled, labels))

            gmm = GaussianMixture(n_components=k, covariance_type="full", random_state=seed)
            gmm.fit(X_scaled)
            bic_runs.append(gmm.bic(X_scaled))

        records.append({
            "k": k,
            "silhouette_mean": np.mean(sil_runs),
            "silhouette_std": np.std(sil_runs),
            "calinski_harabasz_mean": np.mean(ch_runs),
            "davies_bouldin_mean": np.mean(db_runs),
            "gmm_bic_mean": np.mean(bic_runs),
        })
    return pd.DataFrame(records)


def bootstrap_stability(X_scaled: np.ndarray, k: int = 4, n_bootstraps: int = 20):
    """Оценка стабильности кластеров по 20 бутстрэп-выборкам с помощью Adjusted Rand Index (ARI)."""
    rng = np.random.default_rng(42)
    base_km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    base_gmm = GaussianMixture(n_components=k, random_state=42).fit(X_scaled)

    km_aris, gmm_aris = [], []
    n_samples = len(X_scaled)

    for b in range(n_bootstraps):
        idx = rng.choice(n_samples, size=n_samples, replace=True)
        X_boot = X_scaled[idx]

        km_b = KMeans(n_clusters=k, n_init=10, random_state=b).fit(X_boot)
        # Сравниваем предсказания бутстрэп-модели и базовой модели на исходных данных
        ari_km = adjusted_rand_score(base_km.labels_, km_b.predict(X_scaled))
        km_aris.append(ari_km)

        gmm_b = GaussianMixture(n_components=k, random_state=b).fit(X_boot)
        ari_gmm = adjusted_rand_score(base_gmm.predict(X_scaled), gmm_b.predict(X_scaled))
        gmm_aris.append(ari_gmm)

    return {
        "kmeans_ari_mean": float(np.mean(km_aris)),
        "kmeans_ari_std": float(np.std(km_aris)),
        "gmm_ari_mean": float(np.mean(gmm_aris)),
        "gmm_ari_std": float(np.std(gmm_aris)),
    }


def null_model_experiment(X_scaled: np.ndarray, k: int = 4):
    """
    ЛОВУШКА (One Trap): Нулевая модель без кластерной структуры.
    Генерируем унимодальное многомерное нормальное распределение с той же ковариационной матрицей
    и проверяем, что K-Means все равно находит 'красивые' кластеры с высоким Silhouette Score.
    """
    rng = np.random.default_rng(42)
    mean_vec = np.mean(X_scaled, axis=0)
    cov_mat = np.cov(X_scaled, rowvar=False)

    sil_null_runs, db_null_runs = [], []
    for seed in SEEDS:
        X_null = rng.multivariate_normal(mean_vec, cov_mat, size=len(X_scaled))
        km_null = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels_null = km_null.fit_predict(X_null)
        sil_null_runs.append(silhouette_score(X_null, labels_null, sample_size=5000, random_state=seed))
        db_null_runs.append(davies_bouldin_score(X_null, labels_null))

    return {
        "null_silhouette_mean": float(np.mean(sil_null_runs)),
        "null_silhouette_std": float(np.std(sil_null_runs)),
        "null_davies_bouldin_mean": float(np.mean(db_null_runs)),
    }


def dimensionality_reduction_and_plots(X_scaled: np.ndarray, labels_km: np.ndarray, labels_gmm: np.ndarray, out_dir: str):
    """2 метода снижения размерности: PCA и UMAP (или t-SNE)."""
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    var_ratio = pca.explained_variance_ratio_

    # Для нелинейной проекции берем подвыборку 4000 точек для скорости и читаемости графика
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(X_scaled), size=min(4000, len(X_scaled)), replace=False)

    if HAS_UMAP:
        reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=42)
        X_emb = reducer.fit_transform(X_scaled[sub_idx])
        emb_name = "UMAP"
    else:
        reducer = TSNE(n_components=2, perplexity=40, random_state=42)
        X_emb = reducer.fit_transform(X_scaled[sub_idx])
        emb_name = "t-SNE"

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sc1 = axes[0].scatter(X_pca[sub_idx, 0], X_pca[sub_idx, 1], c=labels_km[sub_idx], cmap="viridis", s=10, alpha=0.6)
    axes[0].set_title(f"PCA (Explained Var: {var_ratio[0]:.1%} + {var_ratio[1]:.1%}) — K-Means")
    axes[0].set_xlabel("PC1 (Overall Pollution Load)")
    axes[0].set_ylabel("PC2 (Seasonal / Temperature Gradient)")
    plt.colorbar(sc1, ax=axes[0], label="Cluster")

    sc2 = axes[1].scatter(X_emb[:, 0], X_emb[:, 1], c=labels_gmm[sub_idx], cmap="plasma", s=10, alpha=0.6)
    axes[1].set_title(f"{emb_name} Projection — GMM Clusters")
    axes[1].set_xlabel(f"{emb_name}-1")
    axes[1].set_ylabel(f"{emb_name}-2")
    plt.colorbar(sc2, ax=axes[1], label="Cluster")

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig2_dim_reduction_clusters.png"), dpi=150)
    plt.close()


def run_stage1(out_dir: str = "artifacts/stage1"):
    os.makedirs(out_dir, exist_ok=True)
    df = download_and_prepare_beijing()
    run_eda(df, out_dir)

    # Масштабируем устойчивым к выбросам RobustScaler (так как в смоге бывают экстремальные пики)
    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(df[CLUSTER_FEATURES].values)

    # 1. Выбор числа кластеров k по 4 критериям
    k_metrics = select_optimal_k(X_scaled, k_range=range(2, 8))
    k_metrics.to_csv(os.path.join(out_dir, "k_selection_metrics.csv"), index=False)
    print("\n--- Выбор числа кластеров k ---")
    print(k_metrics.to_string(index=False))

    # Выбираем k = 4 (физически соответствует 4 режимам: чистый ветреный, теплый озоновый, отопительный угольный, застойная инверсия)
    OPTIMAL_K = 4
    km_final = KMeans(n_clusters=OPTIMAL_K, n_init=20, random_state=42).fit(X_scaled)
    gmm_final = GaussianMixture(n_components=OPTIMAL_K, covariance_type="full", random_state=42).fit(X_scaled)

    df["cluster_km"] = km_final.labels_
    df["cluster_gmm"] = gmm_final.predict(X_scaled)

    # Сравнение согласованности двух методов кластеризации (K-Means vs GMM)
    cross_method_ari = adjusted_rand_score(df["cluster_km"], df["cluster_gmm"])

    # 2. Стабильность на 20 бутстрэп-выборках
    stability = bootstrap_stability(X_scaled, k=OPTIMAL_K, n_bootstraps=20)

    # 3. Ловушка: Null-model эксперимент
    null_res = null_model_experiment(X_scaled, k=OPTIMAL_K)

    # 4. Снижение размерности (PCA + UMAP/t-SNE)
    dimensionality_reduction_and_plots(X_scaled, df["cluster_km"].values, df["cluster_gmm"].values, out_dir)

    # 5. Профили кластеров в исходных единицах измерения (мкг/м³, °C, м/с)
    profiles = df.groupby("cluster_km")[CLUSTER_FEATURES + ["is_heating_season"]].mean().round(2)
    profiles["share_pct"] = (df["cluster_km"].value_counts(normalize=True) * 100).round(1)
    profiles.to_csv(os.path.join(out_dir, "cluster_profiles.csv"))
    print("\n--- Профили кластеров (K-Means, k=4) ---")
    print(profiles.to_string())

    # Сохраняем сводный JSON-отчет для воспроизводимости в отчете и защите
    report = {
        "optimal_k": OPTIMAL_K,
        "cross_method_ari_km_vs_gmm": round(float(cross_method_ari), 4),
        "bootstrap_stability_20_runs": stability,
        "null_model_trap": null_res,
    }
    with open(os.path.join(out_dir, "stage1_summary.json"), "w") as f:
        json.dump(report, f, indent=2)

    # Сохраняем размеченный датасет для Stage 2 и Stage 3
    df.to_parquet("data/beijing_clustered.parquet", index=False)
    print("\n--- Сводка Stage 1 ---")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    run_stage1()
