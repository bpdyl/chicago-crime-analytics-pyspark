"""
08_tableau_export.py
====================
Generates all Tableau-ready CSV files from the cleaned and feature-engineered
Chicago Crimes dataset. Each export is a single CSV file (via coalesce(1))
suitable for direct import into Tableau.

Author : Bibek Paudyal
Module : STW7082CEM - Big Data Analytics
"""

import os
import json
import shutil
import glob
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

import sys
sys.stdout.reconfigure(encoding='utf-8')


# ------------------------------------------------------------------ #
# Paths
# ------------------------------------------------------------------ #
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_PARQUET = os.path.join(BASE_DIR, "outputs", "featured_data.parquet")
MODELS_DIR = os.path.join(BASE_DIR, "outputs", "models")
TABLEAU_DIR = os.path.join(BASE_DIR, "outputs", "tableau_data")
os.makedirs(TABLEAU_DIR, exist_ok=True)


def create_spark_session(app_name="TableauExport"):
    """Create and return a configured SparkSession."""
    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .getOrCreate()
    )


def save_single_csv(df, name, tableau_dir):
    """
    Save a PySpark DataFrame as a single CSV file with headers.
    PySpark writes to a directory; this function extracts the single
    part file and renames it.
    """
    temp_path = os.path.join(tableau_dir, f"_temp_{name}")
    final_path = os.path.join(tableau_dir, f"{name}.csv")

    df.coalesce(1).write.mode("overwrite").csv(temp_path, header=True)

    # Find the part file and move it
    part_files = glob.glob(os.path.join(temp_path, "part-*.csv"))
    if part_files:
        shutil.move(part_files[0], final_path)
    shutil.rmtree(temp_path, ignore_errors=True)

    row_count = df.count()
    print(f"    ✓ {name}.csv — {row_count:,} rows")
    return final_path


def run_tableau_export():
    """Generate all Tableau-ready CSV exports."""
    spark = create_spark_session("08_TableauExport")

    print("=" * 70)
    print("  TABLEAU DATA EXPORT")
    print("=" * 70)

    # ------------------------------------------------------------------ #
    # 1. Load data
    # ------------------------------------------------------------------ #
    print("\n[1] Loading feature-engineered data...")
    df = spark.read.parquet(FEATURES_PARQUET)
    print(f"    Total rows: {df.count():,}")

    # ================================================================== #
    # EXPORT 1: Crime Trends (Year, Month)
    # ================================================================== #
    print("\n[2] Exporting crime_trends.csv...")
    crime_trends = (
        df.groupBy("Year", "Month")
        .agg(
            F.count("*").alias("crime_count"),
            F.sum(F.col("Arrest_Label").cast("int")).alias("arrest_count"),
            F.mean(F.col("Arrest_Label").cast("int")).alias("arrest_rate"),
        )
        .withColumn(
            "data_note",
            F.when(F.col("Year") == 2023, "Partial Year (Jan-Apr only)").otherwise("Full Year")
        )
        .orderBy("Year", "Month")
    )
    save_single_csv(crime_trends, "crime_trends", TABLEAU_DIR)

    # ================================================================== #
    # EXPORT 2: Crime by Type
    # ================================================================== #
    print("\n[3] Exporting crime_by_type.csv...")
    crime_by_type = (
        df.groupBy("Primary Type")
        .agg(
            F.count("*").alias("total_count"),
            F.sum(F.col("Arrest_Label").cast("int")).alias("arrest_count"),
            F.mean(F.col("Arrest_Label").cast("int")).alias("arrest_rate"),
        )
        .orderBy(F.desc("total_count"))
    )
    save_single_csv(crime_by_type, "crime_by_type", TABLEAU_DIR)

    # ================================================================== #
    # EXPORT 3: Crime by Location
    # ================================================================== #
    print("\n[4] Exporting crime_by_location.csv...")
    crime_by_location = (
        df.groupBy("Location Description")
        .agg(
            F.count("*").alias("total_count"),
            F.mean(F.col("Arrest_Label").cast("int")).alias("arrest_rate"),
        )
        .orderBy(F.desc("total_count"))
    )
    save_single_csv(crime_by_location, "crime_by_location", TABLEAU_DIR)

    # ================================================================== #
    # EXPORT 4: Crime by District
    # ================================================================== #
    print("\n[5] Exporting crime_by_district.csv...")
    crime_by_district = (
        df.filter(F.col("District").isNotNull())
        .groupBy("District")
        .agg(
            F.count("*").alias("crime_count"),
            F.sum(F.col("Arrest_Label").cast("int")).alias("arrest_count"),
            F.mean(F.col("Arrest_Label").cast("int")).alias("arrest_rate"),
            F.mean("Latitude").alias("avg_latitude"),
            F.mean("Longitude").alias("avg_longitude"),
        )
        .orderBy("District")
    )
    save_single_csv(crime_by_district, "crime_by_district", TABLEAU_DIR)

    # ================================================================== #
    # EXPORT 5: Hourly Patterns (Heatmap data)
    # ================================================================== #
    print("\n[6] Exporting hourly_patterns.csv...")
    hourly_patterns = (
        df.groupBy("Hour", "DayOfWeek")
        .agg(
            F.count("*").alias("crime_count"),
            F.mean(F.col("Arrest_Label").cast("int")).alias("arrest_rate"),
        )
        .orderBy("DayOfWeek", "Hour")
    )
    save_single_csv(hourly_patterns, "hourly_patterns", TABLEAU_DIR)

    # ================================================================== #
    # EXPORT 6: Severity Distribution
    # ================================================================== #
    print("\n[7] Exporting severity_distribution.csv...")
    severity_dist = (
        df.groupBy("SeverityTier", "Year")
        .agg(
            F.count("*").alias("crime_count"),
            F.mean(F.col("Arrest_Label").cast("int")).alias("arrest_rate"),
        )
        .withColumn(
            "data_note",
            F.when(F.col("Year") == 2023, "Partial Year (Jan-Apr only)").otherwise("Full Year")
        )
        .orderBy("Year", "SeverityTier")
    )
    save_single_csv(severity_dist, "severity_distribution", TABLEAU_DIR)

    # ================================================================== #
    # EXPORT 7: Classification Metrics
    # ================================================================== #
    print("\n[8] Exporting classification_metrics.csv...")
    metrics_path = os.path.join(MODELS_DIR, "classification_metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, "r") as f:
            metrics = json.load(f)

        import pandas as pd
        rows = []
        # New schema: {"models": {name: {"train": {...}, "test": {...}}}, ...}
        # Export TEST metrics (one row per model) for Tableau.
        model_block = metrics.get("models", metrics)
        for model_name, values in model_block.items():
            test_vals = values.get("test", values)  # fall back to flat schema
            row = {"Model": model_name}
            row.update(test_vals)
            rows.append(row)
        metrics_df = pd.DataFrame(rows)
        final_path = os.path.join(TABLEAU_DIR, "classification_metrics.csv")
        metrics_df.to_csv(final_path, index=False)
        print(f"    ✓ classification_metrics.csv — {len(rows)} rows (test metrics)")
    else:
        print("    ⚠ classification_metrics.json not found. Run 06_classification.py first.")

    # ================================================================== #
    # EXPORT 8: Feature Importance
    # ================================================================== #
    print("\n[9] Exporting feature_importance.csv...")
    fi_path = os.path.join(MODELS_DIR, "feature_importance.csv")
    if os.path.exists(fi_path):
        shutil.copy(fi_path, os.path.join(TABLEAU_DIR, "feature_importance.csv"))
        print(f"    ✓ feature_importance.csv — copied")
    else:
        print("    ⚠ feature_importance.csv not found. Run 06_classification.py first.")

    # ================================================================== #
    # EXPORT 9: Domestic Crime Analysis
    # ================================================================== #
    print("\n[10] Exporting domestic_analysis.csv...")
    domestic = (
        df.groupBy("Domestic", "Year")
        .agg(
            F.count("*").alias("crime_count"),
            F.mean(F.col("Arrest_Label").cast("int")).alias("arrest_rate"),
        )
        .withColumn(
            "data_note",
            F.when(F.col("Year") == 2023, "Partial Year (Jan-Apr only)").otherwise("Full Year")
        )
        .orderBy("Year", "Domestic")
    )
    # Convert boolean to readable string
    domestic = domestic.withColumn(
        "Domestic_Label",
        F.when(F.col("Domestic") == True, "Domestic").otherwise("Non-Domestic")
    )
    save_single_csv(domestic, "domestic_analysis", TABLEAU_DIR)

    # ------------------------------------------------------------------ #
    # Summary
    # ------------------------------------------------------------------ #
    # List all files in tableau_data
    print("\n" + "=" * 70)
    print("  TABLEAU EXPORT SUMMARY")
    print("-" * 70)
    all_files = [f for f in os.listdir(TABLEAU_DIR) if f.endswith(".csv")]
    for f in sorted(all_files):
        size_mb = os.path.getsize(os.path.join(TABLEAU_DIR, f)) / (1024 * 1024)
        print(f"    {f:<40s} {size_mb:>8.2f} MB")
    print(f"\n  Total files: {len(all_files)}")
    print(f"  Output dir : {TABLEAU_DIR}")
    print("=" * 70)

    spark.stop()


if __name__ == "__main__":
    run_tableau_export()
