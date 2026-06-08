"""
05_feature_engineering.py
=========================
Engineers features from the cleaned Chicago Crimes dataset for downstream
ML tasks (classification and clustering):
  - Temporal features: Hour, DayOfWeek, Month, IsWeekend, TimeOfDay
  - Severity Tier mapping from FBI Code
  - Categorical encoding via StringIndexer
  - VectorAssembler for classification feature vector
  - StandardScaler for clustering feature vector
  - Saves feature-engineered DataFrame as Parquet

Author : Bibek Paudyal
Module : STW7082CEM - Big Data Analytics
"""

import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType

import sys
sys.stdout.reconfigure(encoding='utf-8')


# ------------------------------------------------------------------ #
# Paths
# ------------------------------------------------------------------ #
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PARQUET = os.path.join(BASE_DIR, "outputs", "cleaned_data.parquet")
FEATURES_PARQUET = os.path.join(BASE_DIR, "outputs", "featured_data.parquet")


def create_spark_session(app_name="FeatureEngineering"):
    """Create and return a configured SparkSession."""
    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .getOrCreate()
    )


def engineer_features():
    """Execute the full feature engineering pipeline."""
    spark = create_spark_session("05_FeatureEngineering")

    print("=" * 70)
    print("  FEATURE ENGINEERING")
    print("=" * 70)

    # ------------------------------------------------------------------ #
    # 1. Load cleaned data
    # ------------------------------------------------------------------ #
    print("\n[1] Loading cleaned Parquet data...")
    df = spark.read.parquet(CLEAN_PARQUET)
    print(f"    Loaded {df.count():,} rows")

    # ------------------------------------------------------------------ #
    # 2. Temporal Features
    # ------------------------------------------------------------------ #
    print("\n[2] Extracting temporal features...")

    df = df.withColumn("Hour", F.hour("Date"))
    df = df.withColumn("DayOfWeek", F.dayofweek("Date"))  # 1=Sunday, 7=Saturday
    df = df.withColumn("Month", F.month("Date"))

    # IsWeekend: Saturday (7) or Sunday (1)
    df = df.withColumn(
        "IsWeekend",
        F.when(F.col("DayOfWeek").isin(1, 7), 1).otherwise(0).cast(IntegerType())
    )

    # TimeOfDay: categorical
    df = df.withColumn(
        "TimeOfDay",
        F.when((F.col("Hour") >= 6) & (F.col("Hour") < 12), "Morning")
        .when((F.col("Hour") >= 12) & (F.col("Hour") < 18), "Afternoon")
        .when((F.col("Hour") >= 18) & (F.col("Hour") < 22), "Evening")
        .otherwise("Night")
    )

    print("    ✓ Hour, DayOfWeek, Month, IsWeekend, TimeOfDay")

    # ------------------------------------------------------------------ #
    # 3. Severity Tier from FBI Code
    # ------------------------------------------------------------------ #
    print("\n[3] Mapping FBI Code to Severity Tier...")

    # Tier 1 (Violent): Homicide (01A, 01B), Sexual Assault (02),
    #   Robbery (03), Agg Assault/Battery (04A, 04B)
    tier1_codes = ["01A", "01B", "02", "03", "04A", "04B"]

    # Tier 2 (Property): Burglary (05), Theft (06), Motor Vehicle Theft (07),
    #   Arson (09)
    tier2_codes = ["05", "06", "07", "09"]

    # Tier 3 (Other): Everything else
    df = df.withColumn(
        "SeverityTier",
        F.when(F.col("FBI Code").isin(tier1_codes), "Tier1_Violent")
        .when(F.col("FBI Code").isin(tier2_codes), "Tier2_Property")
        .otherwise("Tier3_Other")
    )

    # Print distribution
    tier_dist = df.groupBy("SeverityTier").count().orderBy("SeverityTier").collect()
    for row in tier_dist:
        print(f"    {row['SeverityTier']}: {row['count']:,}")

    # ------------------------------------------------------------------ #
    # 4. Categorical Encoding with StringIndexer
    # ------------------------------------------------------------------ #
    print("\n[4] Encoding categorical features with StringIndexer...")

    from pyspark.ml.feature import StringIndexer

    categorical_cols = ["Primary Type", "Location Description", "FBI Code",
                        "TimeOfDay", "SeverityTier"]
    indexed_cols = []

    for col_name in categorical_cols:
        output_col = col_name.replace(" ", "") + "Index"
        indexer = StringIndexer(
            inputCol=col_name,
            outputCol=output_col,
            handleInvalid="keep"
        )
        df = indexer.fit(df).transform(df)
        indexed_cols.append(output_col)
        n_categories = df.select(output_col).distinct().count()
        print(f"    ✓ {col_name} → {output_col} ({n_categories} categories)")

    # ------------------------------------------------------------------ #
    # 5. Convert Arrest and Domestic to integer labels
    # ------------------------------------------------------------------ #
    print("\n[5] Converting target variable (Arrest) to integer...")
    df = df.withColumn("Arrest_Label", F.col("Arrest").cast("int"))
    df = df.withColumn("Domestic_Int", F.col("Domestic").cast("int"))

    arrest_dist = df.groupBy("Arrest_Label").count().collect()
    for row in arrest_dist:
        print(f"    Arrest={row['Arrest_Label']}: {row['count']:,}")

    # ------------------------------------------------------------------ #
    # 6. Display final feature set
    # ------------------------------------------------------------------ #
    print("\n[6] Final feature columns available for ML:")
    feature_cols = [
        "Hour", "DayOfWeek", "Month", "Year", "IsWeekend",
        "Domestic_Int", "District", "Ward", "Community Area",
        "Latitude", "Longitude",
        "PrimaryTypeIndex", "LocationDescriptionIndex",
        "FBICodeIndex", "TimeOfDayIndex", "SeverityTierIndex"
    ]
    for i, col_name in enumerate(feature_cols, 1):
        print(f"    {i:2d}. {col_name}")

    # ------------------------------------------------------------------ #
    # 7. Save as Parquet
    # ------------------------------------------------------------------ #
    print(f"\n[7] Saving feature-engineered data as Parquet...")
    print(f"    Path: {FEATURES_PARQUET}")
    df.write.mode("overwrite").parquet(FEATURES_PARQUET)
    print(f"    ✓ Saved successfully")

    # ------------------------------------------------------------------ #
    # 8. Schema Summary
    # ------------------------------------------------------------------ #
    print("\n[8] Final Schema:")
    df.printSchema()

    print("\n" + "=" * 70)
    print(f"  ✓ Feature engineering complete")
    print(f"  ✓ {len(feature_cols)} ML features + 1 target (Arrest_Label)")
    print("=" * 70)

    spark.stop()


if __name__ == "__main__":
    engineer_features()
