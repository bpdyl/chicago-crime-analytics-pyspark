"""
06_classification.py
====================
Builds binary classification models to predict whether an arrest will be
made for a given crime incident. Uses PySpark ML with:
  - Logistic Regression (baseline, interpretable)
  - Random Forest Classifier (non-linear, feature importance)
  - Random Forest (Geo-Temporal Only) — a leakage-control comparison model

Methodology notes:
  - A stratified 70/30 train/test split is used (preserves the ~26% arrest
    base rate in both partitions).
  - Class imbalance is handled with balanced class weights computed on the
    TRAINING set only (no test-set leakage).
  - Models are NOT artificially constrained. Hyperparameters are chosen for
    reasonable capacity; overfitting is *checked* by reporting BOTH train and
    test metrics and confirming the gap is small — rather than by crippling
    the model.
  - Crime-type features (PrimaryTypeIndex, SeverityTierIndex) carry partial
    target leakage: for several offences an "arrest" is near-definitional, so
    these columns largely encode per-crime-type base arrest rates. To quantify
    this, a third Random Forest is trained on geo-temporal features ONLY; the
    AUC drop measures how much predictive signal came from crime type.

Author : Bibek Paudyal
Module : STW7082CEM - Big Data Analytics
"""

import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)

import sys
sys.stdout.reconfigure(encoding='utf-8')


# ------------------------------------------------------------------ #
# Paths
# ------------------------------------------------------------------ #
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_PARQUET = os.path.join(BASE_DIR, "outputs", "featured_data.parquet")
MODELS_DIR = os.path.join(BASE_DIR, "outputs", "models")
PLOTS_DIR = os.path.join(BASE_DIR, "outputs", "plots")
os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)


def create_spark_session(app_name="Classification"):
    """Create and return a configured SparkSession."""
    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .getOrCreate()
    )


def evaluate_split(model, df, label_col="Arrest_Label"):
    """Evaluate a fitted model on a DataFrame, returning a metrics dict."""
    preds = model.transform(df)
    binary_eval = BinaryClassificationEvaluator(
        labelCol=label_col, rawPredictionCol="rawPrediction", metricName="areaUnderROC"
    )
    acc_eval = MulticlassClassificationEvaluator(
        labelCol=label_col, predictionCol="prediction", metricName="accuracy"
    )
    prec_eval = MulticlassClassificationEvaluator(
        labelCol=label_col, predictionCol="prediction", metricName="weightedPrecision"
    )
    rec_eval = MulticlassClassificationEvaluator(
        labelCol=label_col, predictionCol="prediction", metricName="weightedRecall"
    )
    f1_eval = MulticlassClassificationEvaluator(
        labelCol=label_col, predictionCol="prediction", metricName="f1"
    )
    metrics = {
        "AUC-ROC": round(binary_eval.evaluate(preds), 4),
        "Accuracy": round(acc_eval.evaluate(preds), 4),
        "Precision": round(prec_eval.evaluate(preds), 4),
        "Recall": round(rec_eval.evaluate(preds), 4),
        "F1-Score": round(f1_eval.evaluate(preds), 4),
    }
    return metrics, preds


def stratified_split(df, label_col="Arrest_Label", train_frac=0.7, seed=42):
    """
    Exact stratified train/test split: split each class independently and
    union. Preserves the class ratio in both partitions without an expensive
    subtract/anti-join.
    """
    c0_train, c0_test = df.filter(F.col(label_col) == 0).randomSplit(
        [train_frac, 1 - train_frac], seed=seed
    )
    c1_train, c1_test = df.filter(F.col(label_col) == 1).randomSplit(
        [train_frac, 1 - train_frac], seed=seed
    )
    train_df = c0_train.unionByName(c1_train)
    test_df = c0_test.unionByName(c1_test)
    return train_df, test_df


def add_class_weights(df, label_col="Arrest_Label"):
    """Compute balanced class weights (total / (n_classes * count)) and attach."""
    label_counts = df.groupBy(label_col).count().collect()
    label_dict = {row[label_col]: row["count"] for row in label_counts}
    total = sum(label_dict.values())
    n_classes = len(label_dict)
    weights = {k: total / (n_classes * v) for k, v in label_dict.items()}
    df = df.withColumn(
        "classWeight",
        F.when(F.col(label_col) == 1, weights.get(1, 1.0)).otherwise(weights.get(0, 1.0))
    )
    return df, label_dict, weights


def confusion_matrix_pd(predictions, label_col="Arrest_Label"):
    """Return an ordered pandas confusion-matrix table."""
    return (
        predictions
        .groupBy(label_col, "prediction")
        .count()
        .orderBy(label_col, "prediction")
        .toPandas()
    )


def run_classification():
    """Train and evaluate classification models for arrest prediction."""
    spark = create_spark_session("06_Classification")

    print("=" * 70)
    print("  CLASSIFICATION — Arrest Prediction")
    print("=" * 70)

    # ------------------------------------------------------------------ #
    # 1. Load feature-engineered data
    # ------------------------------------------------------------------ #
    print("\n[1] Loading feature-engineered data...")
    df = spark.read.parquet(FEATURES_PARQUET)
    total_rows = df.count()
    print(f"    Total rows: {total_rows:,}")

    # ------------------------------------------------------------------ #
    # 2. Feature sets
    # ------------------------------------------------------------------ #
    # FULL feature set. We intentionally exclude IUCR and Description (which
    # are essentially aliases of the target for many offences). PrimaryType /
    # SeverityTier are retained but flagged as partially leaky — see the
    # geo-temporal-only model below for the leakage-controlled comparison.
    full_features = [
        "Hour", "DayOfWeek", "Month", "IsWeekend",
        "Domestic_Int", "District",
        "Latitude", "Longitude",
        "SeverityTierIndex",
        "PrimaryTypeIndex",
    ]

    # GEO-TEMPORAL ONLY: removes the two crime-type features that carry
    # target leakage. The AUC gap vs the full model quantifies that leakage.
    geo_temporal_features = [
        "Hour", "DayOfWeek", "Month", "IsWeekend",
        "Domestic_Int", "District",
        "Latitude", "Longitude",
    ]

    print(f"\n[2] Full feature set ({len(full_features)}): {', '.join(full_features)}")
    print(f"    Geo-temporal-only set ({len(geo_temporal_features)}): "
          f"{', '.join(geo_temporal_features)}")

    # Keep the union of columns needed (full set is a superset) + target
    df_ml = df.select(list(set(full_features)) + ["Arrest_Label"]).dropna()
    df_ml = df_ml.cache()
    ml_rows = df_ml.count()
    print(f"    Rows after dropping nulls: {ml_rows:,}")

    # ------------------------------------------------------------------ #
    # 3. Stratified 70/30 split (preserves arrest base rate)
    # ------------------------------------------------------------------ #
    print("\n[3] Stratified 70% train / 30% test split (seed=42)...")
    train_df, test_df = stratified_split(df_ml, "Arrest_Label", 0.7, 42)
    train_df = train_df.cache()
    test_df = test_df.cache()
    train_count = train_df.count()
    test_count = test_df.count()
    train_pos = train_df.filter(F.col("Arrest_Label") == 1).count()
    test_pos = test_df.filter(F.col("Arrest_Label") == 1).count()
    print(f"    Train: {train_count:,}  (arrest rate {train_pos/train_count*100:.2f}%)")
    print(f"    Test : {test_count:,}  (arrest rate {test_pos/test_count*100:.2f}%)")

    # ------------------------------------------------------------------ #
    # 4. Class weights — computed on the TRAINING set only
    # ------------------------------------------------------------------ #
    print("\n[4] Computing balanced class weights (train set only)...")
    train_df, label_dict, weights = add_class_weights(train_df, "Arrest_Label")
    test_df = test_df.withColumn(
        "classWeight",
        F.when(F.col("Arrest_Label") == 1, weights.get(1, 1.0)).otherwise(weights.get(0, 1.0))
    )
    print(f"    Class 0 (No Arrest): {label_dict.get(0, 0):,} — weight {weights.get(0, 0):.4f}")
    print(f"    Class 1 (Arrest)   : {label_dict.get(1, 0):,} — weight {weights.get(1, 0):.4f}")

    results = {}

    # ================================================================ #
    # MODEL A: Logistic Regression (baseline)
    # ================================================================ #
    print("\n[5a] Training Logistic Regression (baseline)...")
    print("     (maxIter=20, regParam=0.01, elasticNetParam=0.5)")

    lr_assembler = VectorAssembler(
        inputCols=full_features, outputCol="features", handleInvalid="skip"
    )
    lr_train = lr_assembler.transform(train_df)
    lr_test = lr_assembler.transform(test_df)

    lr = LogisticRegression(
        featuresCol="features",
        labelCol="Arrest_Label",
        weightCol="classWeight",
        maxIter=20,
        regParam=0.01,
        elasticNetParam=0.5,
    )
    lr_model = lr.fit(lr_train)

    lr_train_metrics, _ = evaluate_split(lr_model, lr_train)
    lr_test_metrics, lr_predictions = evaluate_split(lr_model, lr_test)
    results["Logistic Regression"] = {"train": lr_train_metrics, "test": lr_test_metrics}

    print(f"    TRAIN  AUC={lr_train_metrics['AUC-ROC']:.4f}  Acc={lr_train_metrics['Accuracy']:.4f}  F1={lr_train_metrics['F1-Score']:.4f}")
    print(f"    TEST   AUC={lr_test_metrics['AUC-ROC']:.4f}  Acc={lr_test_metrics['Accuracy']:.4f}  F1={lr_test_metrics['F1-Score']:.4f}")
    lr_cm = confusion_matrix_pd(lr_predictions)
    print("\n    Confusion Matrix (LR, test):")
    print(f"    {lr_cm.to_string(index=False)}")

    # ================================================================ #
    # MODEL B: Random Forest (full features) — honestly tuned
    # ================================================================ #
    print("\n[5b] Training Random Forest — full features...")
    print("     (numTrees=50, maxDepth=10, maxBins=64 — tuned for capacity; "
          "overfit checked via train vs test)")

    rf_assembler = VectorAssembler(
        inputCols=full_features, outputCol="features", handleInvalid="skip"
    )
    rf_train = rf_assembler.transform(train_df)
    rf_test = rf_assembler.transform(test_df)

    rf = RandomForestClassifier(
        featuresCol="features",
        labelCol="Arrest_Label",
        weightCol="classWeight",
        numTrees=50,
        maxDepth=10,
        maxBins=64,
        seed=42,
    )
    rf_model = rf.fit(rf_train)

    rf_train_metrics, _ = evaluate_split(rf_model, rf_train)
    rf_test_metrics, rf_predictions = evaluate_split(rf_model, rf_test)
    results["Random Forest"] = {"train": rf_train_metrics, "test": rf_test_metrics}

    print(f"    TRAIN  AUC={rf_train_metrics['AUC-ROC']:.4f}  Acc={rf_train_metrics['Accuracy']:.4f}  F1={rf_train_metrics['F1-Score']:.4f}")
    print(f"    TEST   AUC={rf_test_metrics['AUC-ROC']:.4f}  Acc={rf_test_metrics['Accuracy']:.4f}  F1={rf_test_metrics['F1-Score']:.4f}")
    auc_gap = rf_train_metrics["AUC-ROC"] - rf_test_metrics["AUC-ROC"]
    print(f"    Overfit check: train-test AUC gap = {auc_gap:.4f} "
          f"({'small — no significant overfit' if auc_gap < 0.05 else 'investigate'})")
    rf_cm = confusion_matrix_pd(rf_predictions)
    print("\n    Confusion Matrix (RF full, test):")
    print(f"    {rf_cm.to_string(index=False)}")

    # ================================================================ #
    # MODEL C: Random Forest (geo-temporal only) — leakage control
    # ================================================================ #
    print("\n[5c] Training Random Forest — GEO-TEMPORAL ONLY (leakage control)...")
    print("     Excludes PrimaryTypeIndex / SeverityTierIndex. The AUC drop vs")
    print("     the full model quantifies crime-type target leakage.")

    gt_assembler = VectorAssembler(
        inputCols=geo_temporal_features, outputCol="features", handleInvalid="skip"
    )
    gt_train = gt_assembler.transform(train_df)
    gt_test = gt_assembler.transform(test_df)

    rf_gt = RandomForestClassifier(
        featuresCol="features",
        labelCol="Arrest_Label",
        weightCol="classWeight",
        numTrees=50,
        maxDepth=10,
        maxBins=64,
        seed=42,
    )
    rf_gt_model = rf_gt.fit(gt_train)

    gt_train_metrics, _ = evaluate_split(rf_gt_model, gt_train)
    gt_test_metrics, _ = evaluate_split(rf_gt_model, gt_test)
    results["Random Forest (Geo-Temporal Only)"] = {
        "train": gt_train_metrics, "test": gt_test_metrics
    }

    print(f"    TRAIN  AUC={gt_train_metrics['AUC-ROC']:.4f}  Acc={gt_train_metrics['Accuracy']:.4f}  F1={gt_train_metrics['F1-Score']:.4f}")
    print(f"    TEST   AUC={gt_test_metrics['AUC-ROC']:.4f}  Acc={gt_test_metrics['Accuracy']:.4f}  F1={gt_test_metrics['F1-Score']:.4f}")
    leakage_gap = rf_test_metrics["AUC-ROC"] - gt_test_metrics["AUC-ROC"]
    print(f"\n    >>> LEAKAGE QUANTIFIED: full-model test AUC ({rf_test_metrics['AUC-ROC']:.4f}) "
          f"− geo-temporal AUC ({gt_test_metrics['AUC-ROC']:.4f}) = {leakage_gap:.4f}")
    print(f"        ~{leakage_gap:.4f} of AUC is attributable to crime-type features, which")
    print(f"        partly encode per-offence base arrest rates rather than independent signal.")

    # ------------------------------------------------------------------ #
    # 6. Feature Importance (full Random Forest)
    # ------------------------------------------------------------------ #
    print("\n[6] Random Forest (full) Feature Importance:")
    importances = rf_model.featureImportances.toArray()
    feat_imp = sorted(zip(full_features, importances), key=lambda x: x[1], reverse=True)
    for name, imp in feat_imp:
        print(f"    {name:<30s} {imp:.4f}")

    fig, ax = plt.subplots(figsize=(10, 6))
    names = [f[0] for f in feat_imp]
    values = [f[1] for f in feat_imp]
    colors = sns.color_palette("viridis", len(names))
    ax.barh(names[::-1], values[::-1], color=colors)
    ax.set_title("Random Forest — Feature Importance (full model)", fontweight="bold")
    ax.set_xlabel("Importance Score")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "11_feature_importance.png"), dpi=150)
    plt.close()
    print("    ✓ Saved 11_feature_importance.png")

    # ------------------------------------------------------------------ #
    # 7. Confusion Matrix Plots (LR + full RF, test set)
    # ------------------------------------------------------------------ #
    print("\n[7] Generating confusion matrix plots...")
    for model_name, cm_data in [
        ("Logistic Regression", lr_cm),
        ("Random Forest", rf_cm),
    ]:
        matrix = np.zeros((2, 2))
        for _, row in cm_data.iterrows():
            actual = int(row["Arrest_Label"])
            predicted = int(row["prediction"])
            matrix[actual][predicted] = row["count"]

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(
            matrix, annot=True, fmt=",.0f", cmap="Blues",
            xticklabels=["No Arrest", "Arrest"],
            yticklabels=["No Arrest", "Arrest"],
            ax=ax
        )
        ax.set_title(f"Confusion Matrix — {model_name} (test)", fontweight="bold")
        ax.set_ylabel("Actual")
        ax.set_xlabel("Predicted")
        plt.tight_layout()
        filename = f"12_confusion_matrix_{'lr' if 'Logistic' in model_name else 'rf'}.png"
        plt.savefig(os.path.join(PLOTS_DIR, filename), dpi=150)
        plt.close()
        print(f"    ✓ Saved {filename}")

    # ------------------------------------------------------------------ #
    # 8. Model Comparison Bar Chart (test metrics, all 3 models)
    # ------------------------------------------------------------------ #
    print("\n[8] Generating model comparison chart...")
    metrics_names = ["AUC-ROC", "Accuracy", "Precision", "Recall", "F1-Score"]
    model_order = ["Logistic Regression", "Random Forest", "Random Forest (Geo-Temporal Only)"]
    short_labels = ["Logistic Regression", "Random Forest (full)", "RF (geo-temporal only)"]
    palette = ["#3498DB", "#E74C3C", "#95A5A6"]

    fig, ax = plt.subplots(figsize=(13, 6))
    x = np.arange(len(metrics_names))
    width = 0.26
    for i, model_name in enumerate(model_order):
        vals = [results[model_name]["test"][m] for m in metrics_names]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, vals, width, label=short_labels[i],
                      color=palette[i], edgecolor="none")
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.01,
                    f"{bar.get_height():.3f}", ha="center", va="bottom", fontsize=8)

    ax.set_ylabel("Score (test set)")
    ax.set_title("Model Comparison (Test Metrics)", fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(metrics_names)
    ax.legend()
    ax.set_ylim(0, 1.05)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "13_model_comparison.png"), dpi=150)
    plt.close()
    print("    ✓ Saved 13_model_comparison.png")

    # ------------------------------------------------------------------ #
    # 9. Save Results
    # ------------------------------------------------------------------ #
    print("\n[9] Saving classification results...")

    metrics_path = os.path.join(MODELS_DIR, "classification_metrics.json")
    payload = {
        "models": results,
        "leakage_analysis": {
            "full_model_test_auc": rf_test_metrics["AUC-ROC"],
            "geo_temporal_test_auc": gt_test_metrics["AUC-ROC"],
            "auc_attributable_to_crime_type": round(leakage_gap, 4),
            "note": ("Crime-type features (PrimaryType/Severity) partly encode "
                     "per-offence base arrest rates; the AUC gap measures that leakage."),
        },
        "split": {"method": "stratified", "train_frac": 0.7, "seed": 42},
    }
    with open(metrics_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"    ✓ Metrics saved to {metrics_path}")

    import pandas as pd
    fi_df = pd.DataFrame(feat_imp, columns=["Feature", "Importance"])
    fi_path = os.path.join(MODELS_DIR, "feature_importance.csv")
    fi_df.to_csv(fi_path, index=False)
    print(f"    ✓ Feature importance saved to {fi_path}")

    # Sample of full-RF predictions for Tableau
    sample_preds = (
        rf_predictions
        .select("Hour", "DayOfWeek", "Month", "IsWeekend", "Domestic_Int",
                "District", "Latitude", "Longitude", "SeverityTierIndex",
                "PrimaryTypeIndex",
                "Arrest_Label", "prediction", "probability")
        .limit(10000)
    )
    sample_path = os.path.join(MODELS_DIR, "prediction_sample.parquet")
    sample_preds.write.mode("overwrite").parquet(sample_path)
    print(f"    ✓ Prediction sample saved to {sample_path}")

    # ------------------------------------------------------------------ #
    # Summary
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 70)
    print("  CLASSIFICATION RESULTS SUMMARY (test set)")
    print("-" * 70)
    print(f"  {'Model':<35s} {'AUC':>7s} {'Acc':>7s} {'Prec':>7s} {'Rec':>7s} {'F1':>7s}")
    print(f"  {'-'*35} {'-'*7} {'-'*7} {'-'*7} {'-'*7} {'-'*7}")
    for model_name in model_order:
        m = results[model_name]["test"]
        print(f"  {model_name:<35s} "
              f"{m['AUC-ROC']:>7.4f} {m['Accuracy']:>7.4f} {m['Precision']:>7.4f} "
              f"{m['Recall']:>7.4f} {m['F1-Score']:>7.4f}")
    print("-" * 70)
    print(f"  Leakage (full − geo-temporal test AUC): {leakage_gap:.4f}")
    print("=" * 70)

    df_ml.unpersist()
    train_df.unpersist()
    test_df.unpersist()
    spark.stop()


if __name__ == "__main__":
    run_classification()
