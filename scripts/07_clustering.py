"""
07_clustering.py
================
Performs K-Means spatio-temporal hotspot clustering on the Chicago Crimes
dataset. Following the project proposal, clustering uses FOUR features:
  Latitude, Longitude, Hour, and SeverityTierIndex
(all standardised) — so clusters capture *where + when + how severe*, not
just coarse geographic halves of the city.

Includes:
  - Elbow (WSSSE) + Silhouette analysis over K in {3..8} (proposal range)
  - Optimal K chosen by best Silhouette within that range
  - Final K-Means on the full dataset
  - Cluster analysis (size, centroid, dominant crime type, arrest rate)
  - Exports for Tableau visualisation

Author : Bibek Paudyal
Module : STW7082CEM - Big Data Analytics
"""

import os
import json
import shutil
import glob
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator

import sys
sys.stdout.reconfigure(encoding='utf-8')


# ------------------------------------------------------------------ #
# Paths
# ------------------------------------------------------------------ #
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_PARQUET = os.path.join(BASE_DIR, "outputs", "featured_data.parquet")
MODELS_DIR = os.path.join(BASE_DIR, "outputs", "models")
PLOTS_DIR = os.path.join(BASE_DIR, "outputs", "plots")
TABLEAU_DIR = os.path.join(BASE_DIR, "outputs", "tableau_data")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(TABLEAU_DIR, exist_ok=True)

# Feature order is fixed; geo features stay at indices 0 (Lat) and 1 (Lon)
# so centroid un-scaling for the map plot is unambiguous.
CLUSTER_FEATURES = ["Latitude", "Longitude", "Hour", "SeverityTierIndex"]


def create_spark_session(app_name="Clustering"):
    """Create and return a configured SparkSession."""
    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .getOrCreate()
    )


def run_clustering():
    """Execute K-Means clustering for spatio-temporal hotspot detection."""
    spark = create_spark_session("07_Clustering")

    print("=" * 70)
    print("  CLUSTERING — Spatio-Temporal Hotspot Detection")
    print("=" * 70)

    # ------------------------------------------------------------------ #
    # 1. Load feature-engineered data
    # ------------------------------------------------------------------ #
    print("\n[1] Loading feature-engineered data...")
    df = spark.read.parquet(FEATURES_PARQUET)

    df_cluster = df.select(
        "Latitude", "Longitude", "Hour", "SeverityTierIndex",
        "Primary Type", "Arrest_Label", "DayOfWeek", "Month", "Year",
        "SeverityTier", "District"
    ).dropna(subset=CLUSTER_FEATURES)

    total_rows = df_cluster.count()
    print(f"    Total rows: {total_rows:,}")
    print(f"    Clustering features: {', '.join(CLUSTER_FEATURES)}")

    # ------------------------------------------------------------------ #
    # 2. Assemble and Scale Features
    # ------------------------------------------------------------------ #
    print("\n[2] Assembling and scaling features...")

    assembler = VectorAssembler(
        inputCols=CLUSTER_FEATURES,
        outputCol="cluster_features",
        handleInvalid="skip"
    )
    df_cluster = assembler.transform(df_cluster)

    scaler = StandardScaler(
        inputCol="cluster_features",
        outputCol="scaled_features",
        withStd=True,
        withMean=True
    )
    scaler_model = scaler.fit(df_cluster)
    df_cluster = scaler_model.transform(df_cluster)
    print("    ✓ Features assembled and standardised (mean=0, std=1)")

    # ------------------------------------------------------------------ #
    # 3. Elbow & Silhouette Analysis (on 10% sample), K in {3..8}
    # ------------------------------------------------------------------ #
    print("\n[3] Running Elbow & Silhouette Analysis on 10% sample (K = 3..8)...")
    sample_df = df_cluster.sample(fraction=0.1, seed=42)
    sample_df.cache()
    sample_count = sample_df.count()
    print(f"    Sample size: {sample_count:,}")

    k_range = range(3, 9)  # K in {3,4,5,6,7,8} — matches proposal
    wssse_values = []
    silhouette_values = []

    evaluator = ClusteringEvaluator(
        featuresCol="scaled_features",
        predictionCol="cluster",
        metricName="silhouette"
    )

    for k in k_range:
        kmeans = KMeans(
            featuresCol="scaled_features",
            predictionCol="cluster",
            k=k,
            seed=42,
            maxIter=20
        )
        model = kmeans.fit(sample_df)
        wssse = model.summary.trainingCost
        wssse_values.append(wssse)

        predictions = model.transform(sample_df)
        silhouette = evaluator.evaluate(predictions)
        silhouette_values.append(silhouette)

        print(f"    K={k:2d}  WSSSE={wssse:,.2f}  Silhouette={silhouette:.4f}")

    # Dual-axis Elbow + Silhouette plot
    fig, ax1 = plt.subplots(figsize=(12, 6))
    color = '#E74C3C'
    ax1.set_xlabel('Number of Clusters (K)', fontweight='bold')
    ax1.set_ylabel('WSSSE (Elbow)', color=color, fontweight='bold')
    ax1.plot(list(k_range), wssse_values, marker='o', color=color, linewidth=2, label='WSSSE')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.set_xticks(list(k_range))

    ax2 = ax1.twinx()
    color = '#2ECC71'
    ax2.set_ylabel('Silhouette Score', color=color, fontweight='bold')
    ax2.plot(list(k_range), silhouette_values, marker='s', color=color, linewidth=2, label='Silhouette')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title("K-Means Evaluation: Elbow Method & Silhouette Score (K = 3..8)",
              fontweight="bold", fontsize=14)
    fig.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "14_elbow_method.png"), dpi=150)
    plt.close()
    print("    ✓ Saved 14_elbow_method.png with dual axes")

    sample_df.unpersist()

    # ------------------------------------------------------------------ #
    # 4. Determine Optimal K (best Silhouette within {3..8})
    # ------------------------------------------------------------------ #
    max_silhouette_idx = silhouette_values.index(max(silhouette_values))
    optimal_k = list(k_range)[max_silhouette_idx]
    print(f"\n[4] Optimal K (best Silhouette in 3..8): {optimal_k} "
          f"(Silhouette={silhouette_values[max_silhouette_idx]:.4f})")

    # ------------------------------------------------------------------ #
    # 5. Train Final K-Means on Full Dataset
    # ------------------------------------------------------------------ #
    print(f"\n[5] Training K-Means with K={optimal_k} on full dataset...")
    kmeans_final = KMeans(
        featuresCol="scaled_features",
        predictionCol="cluster",
        k=optimal_k,
        seed=42,
        maxIter=30
    )
    kmeans_model = kmeans_final.fit(df_cluster)
    df_clustered = kmeans_model.transform(df_cluster)
    df_clustered.cache()
    print(f"    ✓ K-Means model trained")
    print(f"    Final WSSSE: {kmeans_model.summary.trainingCost:,.2f}")

    # ------------------------------------------------------------------ #
    # 6. Silhouette Score (on 5% sample — expensive on full data)
    # ------------------------------------------------------------------ #
    print("\n[6] Computing Silhouette Score (5% sample)...")
    silhouette_sample = df_clustered.sample(fraction=0.05, seed=42)
    silhouette_score = evaluator.evaluate(silhouette_sample)
    print(f"    Silhouette Score: {silhouette_score:.4f}")

    # ------------------------------------------------------------------ #
    # 7. Cluster Analysis
    # ------------------------------------------------------------------ #
    print(f"\n[7] Cluster Analysis (K={optimal_k}):")
    cluster_sizes = (
        df_clustered.groupBy("cluster")
        .agg(
            F.count("*").alias("count"),
            F.mean("Latitude").alias("avg_latitude"),
            F.mean("Longitude").alias("avg_longitude"),
            F.mean("Hour").alias("avg_hour"),
            F.mean("Arrest_Label").alias("arrest_rate"),
        )
        .orderBy("cluster")
        .collect()
    )

    print(f"\n    {'Cluster':>8s} {'Size':>10s} {'Lat':>10s} {'Lng':>11s} {'AvgHr':>6s} {'Arrest%':>8s}")
    print(f"    {'-'*8} {'-'*10} {'-'*10} {'-'*11} {'-'*6} {'-'*8}")
    for row in cluster_sizes:
        print(f"    {row['cluster']:>8d} {row['count']:>10,} "
              f"{row['avg_latitude']:>10.6f} {row['avg_longitude']:>11.6f} "
              f"{row['avg_hour']:>6.1f} {row['arrest_rate']*100:>7.1f}%")

    print(f"\n    Dominant Crime Type per Cluster:")
    for i in range(optimal_k):
        top_crime = (
            df_clustered.filter(F.col("cluster") == i)
            .groupBy("Primary Type")
            .count()
            .orderBy(F.desc("count"))
            .first()
        )
        print(f"    Cluster {i}: {top_crime['Primary Type']} ({top_crime['count']:,})")

    # ------------------------------------------------------------------ #
    # 8. Cluster Visualisation (geographic scatter; colour = cluster)
    # ------------------------------------------------------------------ #
    print("\n[8] Generating cluster scatter plot...")
    plot_sample = (
        df_clustered
        .select("Latitude", "Longitude", "cluster")
        .sample(fraction=0.01, seed=42)
        .toPandas()
    )

    fig, ax = plt.subplots(figsize=(12, 10))
    scatter = ax.scatter(
        plot_sample["Longitude"], plot_sample["Latitude"],
        c=plot_sample["cluster"], cmap="tab10",
        alpha=0.3, s=1
    )
    plt.colorbar(scatter, label="Cluster ID")

    # Un-scale centroids for plotting. Features are [Lat, Lon, Hour, Severity];
    # geo dims are indices 0 (Lat) and 1 (Lon).
    centers = kmeans_model.clusterCenters()
    std_vec = scaler_model.std.toArray()
    mean_vec = scaler_model.mean.toArray()
    for i, center in enumerate(centers):
        lat = center[0] * std_vec[0] + mean_vec[0]
        lng = center[1] * std_vec[1] + mean_vec[1]
        ax.plot(lng, lat, "r*", markersize=15, markeredgecolor="black")
        ax.annotate(f"C{i}", (lng, lat), fontsize=10, fontweight="bold",
                    ha="center", va="bottom", color="red")

    ax.set_title(f"Spatio-Temporal Crime Clusters (K={optimal_k})", fontweight="bold")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "15_crime_clusters.png"), dpi=150)
    plt.close()
    print("    ✓ Saved 15_crime_clusters.png")

    # ------------------------------------------------------------------ #
    # 9. Save Results
    # ------------------------------------------------------------------ #
    print("\n[9] Saving clustering results...")
    cluster_summary = {
        "optimal_k": optimal_k,
        "features": CLUSTER_FEATURES,
        "silhouette_score": round(silhouette_score, 4),
        "wssse": round(kmeans_model.summary.trainingCost, 2),
        "clusters": [],
    }
    for row in cluster_sizes:
        cluster_summary["clusters"].append({
            "cluster_id": row["cluster"],
            "size": row["count"],
            "avg_latitude": round(row["avg_latitude"], 6),
            "avg_longitude": round(row["avg_longitude"], 6),
            "avg_hour": round(row["avg_hour"], 2),
            "arrest_rate": round(row["arrest_rate"] * 100, 2),
        })

    summary_path = os.path.join(MODELS_DIR, "clustering_summary.json")
    with open(summary_path, "w") as f:
        json.dump(cluster_summary, f, indent=2)
    print(f"    ✓ Summary saved to {summary_path}")

    # Clustered sample for Tableau (5% ~ representative, performs well)
    tableau_cluster = (
        df_clustered
        .select("Latitude", "Longitude", "cluster", "Primary Type",
                "Arrest_Label", "Hour", "DayOfWeek", "SeverityTier", "District")
        .sample(fraction=0.05, seed=42)
    )

    old_export_dir = os.path.join(TABLEAU_DIR, "cluster_results")
    if os.path.exists(old_export_dir):
        shutil.rmtree(old_export_dir, ignore_errors=True)

    temp_path = os.path.join(TABLEAU_DIR, "_temp_cluster_results")
    final_csv_path = os.path.join(TABLEAU_DIR, "cluster_results.csv")
    tableau_cluster.coalesce(1).write.mode("overwrite").csv(temp_path, header=True)
    part_files = glob.glob(os.path.join(temp_path, "part-*.csv"))
    if part_files:
        shutil.move(part_files[0], final_csv_path)
    shutil.rmtree(temp_path, ignore_errors=True)
    print(f"    ✓ Cluster results exported to {final_csv_path}")

    # Cluster centres (lat/long un-scaled) for the Tableau map
    import pandas as pd
    center_data = []
    for i, center in enumerate(centers):
        lat = center[0] * std_vec[0] + mean_vec[0]
        lng = center[1] * std_vec[1] + mean_vec[1]
        hour = center[2] * std_vec[2] + mean_vec[2]
        center_data.append({
            "cluster_id": i, "latitude": lat, "longitude": lng,
            "avg_hour_centroid": round(hour, 2),
        })
    centers_df = pd.DataFrame(center_data)
    centers_path = os.path.join(TABLEAU_DIR, "cluster_centers.csv")
    centers_df.to_csv(centers_path, index=False)
    print(f"    ✓ Cluster centers saved to {centers_path}")

    # ------------------------------------------------------------------ #
    # Summary
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 70)
    print(f"  CLUSTERING SUMMARY")
    print(f"  Features        : {', '.join(CLUSTER_FEATURES)}")
    print(f"  Optimal K       : {optimal_k}")
    print(f"  Silhouette Score: {silhouette_score:.4f}")
    print(f"  WSSSE           : {kmeans_model.summary.trainingCost:,.2f}")
    print("=" * 70)

    df_clustered.unpersist()
    spark.stop()


if __name__ == "__main__":
    run_clustering()
