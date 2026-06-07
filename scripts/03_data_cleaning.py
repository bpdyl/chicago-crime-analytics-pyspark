"""
03_data_cleaning.py
===================
Cleans the raw Chicago Crimes dataset:
  - Analyses and reports null values per column
  - Drops rows with null Latitude/Longitude
  - Parses Date and Updated On strings to TimestampType
  - Casts boolean and numeric columns to proper types
  - Removes duplicate records by ID
  - Saves the cleaned DataFrame as Parquet for downstream efficiency

Author : Bibek Paudyal
Module : STW7082CEM - Big Data Analytics
"""

import os
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import BooleanType, IntegerType

import sys
sys.stdout.reconfigure(encoding='utf-8')

# Reuse the single explicit schema defined in phase 02 (avoids duplication
# and the double-read cost of inferSchema).
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from importlib import import_module
CRIME_SCHEMA = import_module("02_data_loading_and_schema").CRIME_SCHEMA


# ------------------------------------------------------------------ #
# Paths
# ------------------------------------------------------------------ #
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "crime_dataset", "Crimes_-_2001_to_Present.csv")
CLEAN_PARQUET = os.path.join(BASE_DIR, "outputs", "cleaned_data.parquet")


def create_spark_session(app_name="DataCleaning"):
    """Create and return a configured SparkSession."""
    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .getOrCreate()
    )


def clean_data():
    """Execute the full data cleaning pipeline."""
    spark = create_spark_session("03_DataCleaning")

    print("=" * 70)
    print("  DATA CLEANING & PREPROCESSING")
    print("=" * 70)

    # ------------------------------------------------------------------ #
    # 1. Load raw data
    # ------------------------------------------------------------------ #
    print(f"\n[1] Loading raw data from CSV (explicit schema)...")
    df = spark.read.csv(DATA_PATH, header=True, schema=CRIME_SCHEMA)
    df = df.cache()
    initial_count = df.count()
    print(f"    Initial row count: {initial_count:,}")

    # ------------------------------------------------------------------ #
    # 2. Null Analysis (single pass: aggregate all columns at once)
    # ------------------------------------------------------------------ #
    print("\n[2] Null Value Analysis:")
    print(f"    {'Column':<25s} {'Nulls':>10s} {'Percentage':>10s}")
    print(f"    {'-'*25} {'-'*10} {'-'*10}")

    null_row = df.select([
        F.count(F.when(F.col(c).isNull(), c)).alias(c) for c in df.columns
    ]).collect()[0]

    total_nulls = 0
    for col_name in df.columns:
        null_count = null_row[col_name]
        total_nulls += null_count
        if null_count > 0:
            pct = (null_count / initial_count) * 100
            print(f"    {col_name:<25s} {null_count:>10,} {pct:>9.2f}%")

    if total_nulls == 0:
        print(f"    No null values found in any column.")

    # ------------------------------------------------------------------ #
    # 3. Drop rows with null Latitude/Longitude and filter outliers
    # ------------------------------------------------------------------ #
    print("\n[3] Dropping rows with null Latitude/Longitude & filtering outliers...")
    df_clean = df.dropna(subset=["Latitude", "Longitude"])
    after_null_drop = df_clean.count()
    dropped_nulls = initial_count - after_null_drop
    print(f"    Rows with null coordinates dropped: {dropped_nulls:,} ({(dropped_nulls/initial_count)*100:.2f}%)")

    # Filter to Chicago bounding box (Lat 41.64 to 42.03, Lon -87.94 to -87.52)
    df_clean = df_clean.filter(
        (F.col("Latitude").between(41.64, 42.03)) &
        (F.col("Longitude").between(-87.94, -87.52))
    )
    after_geo_drop = df_clean.count()
    dropped_outliers = after_null_drop - after_geo_drop
    print(f"    Geographic outliers removed: {dropped_outliers:,}")
    print(f"    Rows remaining: {after_geo_drop:,}")

    # ------------------------------------------------------------------ #
    # 4. Parse Date Columns
    # ------------------------------------------------------------------ #
    print("\n[4] Parsing date columns...")

    # Date format: "09/05/2015 01:30:00 PM"
    date_format = "MM/dd/yyyy hh:mm:ss a"

    df_clean = df_clean.withColumn(
        "Date_Parsed",
        F.to_timestamp(F.col("Date"), date_format)
    )

    df_clean = df_clean.withColumn(
        "Updated_On_Parsed",
        F.to_timestamp(F.col("Updated On"), date_format)
    )

    # Check parsing success
    date_null_count = df_clean.filter(F.col("Date_Parsed").isNull()).count()
    print(f"    Date parsing failures: {date_null_count:,} out of {after_geo_drop:,}")

    # Drop rows where date parsing failed (if any)
    if date_null_count > 0:
        df_clean = df_clean.filter(F.col("Date_Parsed").isNotNull())
        print(f"    Dropped {date_null_count:,} rows with unparseable dates")

    # Drop original string columns, rename parsed columns
    df_clean = (
        df_clean
        .drop("Date", "Updated On")
        .withColumnRenamed("Date_Parsed", "Date")
        .withColumnRenamed("Updated_On_Parsed", "Updated_On")
    )

    print(f"    ✓ Date columns parsed to TimestampType")

    # ------------------------------------------------------------------ #
    # 5. Cast Boolean Columns
    # ------------------------------------------------------------------ #
    print("\n[5] Casting boolean columns...")

    # The CSV may infer Arrest/Domestic as strings ("true"/"false") or booleans
    # Ensure they are proper BooleanType
    for col_name in ["Arrest", "Domestic"]:
        current_type = str(df_clean.schema[col_name].dataType)
        if current_type != "BooleanType":
            df_clean = df_clean.withColumn(
                col_name,
                F.when(F.lower(F.col(col_name).cast("string")) == "true", True)
                .otherwise(False)
                .cast(BooleanType())
            )
            print(f"    ✓ {col_name}: {current_type} → BooleanType")
        else:
            print(f"    ✓ {col_name}: already BooleanType")

    # ------------------------------------------------------------------ #
    # 6. Cast Numeric Columns
    # ------------------------------------------------------------------ #
    print("\n[6] Casting numeric columns to IntegerType...")

    int_columns = ["Beat", "District", "Ward", "Community Area", "Year"]
    for col_name in int_columns:
        current_type = str(df_clean.schema[col_name].dataType)
        if current_type != "IntegerType":
            df_clean = df_clean.withColumn(col_name, F.col(col_name).cast(IntegerType()))
            print(f"    ✓ {col_name}: {current_type} → IntegerType")
        else:
            print(f"    ✓ {col_name}: already IntegerType")

    # ------------------------------------------------------------------ #
    # 7. Remove Duplicates by ID
    # ------------------------------------------------------------------ #
    print("\n[7] Removing duplicate records by ID...")
    before_dedup = df_clean.count()
    df_clean = df_clean.dropDuplicates(["ID"])
    after_dedup = df_clean.count()
    duplicates = before_dedup - after_dedup
    print(f"    Duplicates removed: {duplicates:,}")
    print(f"    Rows remaining: {after_dedup:,}")

    # ------------------------------------------------------------------ #
    # 8. Final Schema
    # ------------------------------------------------------------------ #
    print("\n[8] Cleaned Schema:")
    df_clean.printSchema()

    # ------------------------------------------------------------------ #
    # 9. Save as Parquet
    # ------------------------------------------------------------------ #
    print(f"\n[9] Saving cleaned data as Parquet...")
    print(f"    Path: {CLEAN_PARQUET}")
    df_clean.write.mode("overwrite").parquet(CLEAN_PARQUET)
    print(f"    ✓ Saved successfully")

    # ------------------------------------------------------------------ #
    # 10. Summary
    # ------------------------------------------------------------------ #
    final_count = after_dedup
    retention = (final_count / initial_count) * 100

    print("\n" + "=" * 70)
    print(f"  CLEANING SUMMARY")
    print(f"  Initial rows   : {initial_count:,}")
    print(f"  Final rows     : {final_count:,}")
    print(f"  Retention rate : {retention:.2f}%")
    print(f"  Rows dropped   : {initial_count - final_count:,}")
    print(f"  Output format  : Parquet")
    print("=" * 70)

    df.unpersist()
    spark.stop()


if __name__ == "__main__":
    clean_data()
