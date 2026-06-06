"""
02_data_loading_and_schema.py
=============================
Loads the raw Chicago Crimes CSV into a PySpark DataFrame, inspects the
schema, data types, row/column counts, and prints sample rows with basic
descriptive statistics.

Author : Bibek Paudyal
Module : STW7082CEM - Big Data Analytics
"""

import os
import sys
from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType, StructField, IntegerType, DoubleType, BooleanType, StringType
)

# Fix Windows console encoding for Unicode symbols
sys.stdout.reconfigure(encoding='utf-8')


# ------------------------------------------------------------------ #
# Paths
# ------------------------------------------------------------------ #
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "crime_dataset", "Crimes_-_2001_to_Present.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")


# ------------------------------------------------------------------ #
# Explicit schema (22 columns, verified header order).
# Defining types up front makes ingestion a single deterministic pass
# (inferSchema reads the file twice) and guarantees reproducible types.
# Date / Updated On are kept as String here and parsed to Timestamp in
# the cleaning phase.
# ------------------------------------------------------------------ #
CRIME_SCHEMA = StructType([
    StructField("ID", IntegerType(), True),
    StructField("Case Number", StringType(), True),
    StructField("Date", StringType(), True),
    StructField("Block", StringType(), True),
    StructField("IUCR", StringType(), True),
    StructField("Primary Type", StringType(), True),
    StructField("Description", StringType(), True),
    StructField("Location Description", StringType(), True),
    StructField("Arrest", BooleanType(), True),
    StructField("Domestic", BooleanType(), True),
    StructField("Beat", IntegerType(), True),
    StructField("District", IntegerType(), True),
    StructField("Ward", IntegerType(), True),
    StructField("Community Area", IntegerType(), True),
    StructField("FBI Code", StringType(), True),
    StructField("X Coordinate", IntegerType(), True),
    StructField("Y Coordinate", IntegerType(), True),
    StructField("Year", IntegerType(), True),
    StructField("Updated On", StringType(), True),
    StructField("Latitude", DoubleType(), True),
    StructField("Longitude", DoubleType(), True),
    StructField("Location", StringType(), True),
])


def create_spark_session(app_name="DataLoading"):
    """Create and return a configured SparkSession."""
    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .getOrCreate()
    )


def load_and_inspect():
    """Load CSV, inspect schema, and print summary statistics."""
    spark = create_spark_session("02_DataLoadingAndSchema")

    print("=" * 70)
    print("  DATA LOADING & SCHEMA INSPECTION")
    print("=" * 70)

    # ------------------------------------------------------------------ #
    # 1. Load CSV
    # ------------------------------------------------------------------ #
    print(f"\n[1] Loading data from:\n    {DATA_PATH}")

    df = spark.read.csv(DATA_PATH, header=True, schema=CRIME_SCHEMA)

    print(f"    ✓ Data loaded successfully (explicit schema, single pass)")

    # ------------------------------------------------------------------ #
    # 2. Schema
    # ------------------------------------------------------------------ #
    print("\n[2] Schema (printSchema):")
    df.printSchema()

    # ------------------------------------------------------------------ #
    # 3. Dimensions
    # ------------------------------------------------------------------ #
    row_count = df.count()
    col_count = len(df.columns)
    print(f"\n[3] Dimensions:")
    print(f"    Rows   : {row_count:,}")
    print(f"    Columns: {col_count}")

    # ------------------------------------------------------------------ #
    # 4. Column Details
    # ------------------------------------------------------------------ #
    print("\n[4] Column Details:")
    print(f"    {'Column Name':<25s} {'Data Type':<15s}")
    print(f"    {'-'*25} {'-'*15}")
    for field in df.schema.fields:
        print(f"    {field.name:<25s} {str(field.dataType):<15s}")

    # ------------------------------------------------------------------ #
    # 5. Data Type Diversity
    # ------------------------------------------------------------------ #
    type_set = set(str(f.dataType) for f in df.schema.fields)
    print(f"\n[5] Unique Data Types ({len(type_set)}):")
    for t in sorted(type_set):
        cols = [f.name for f in df.schema.fields if str(f.dataType) == t]
        print(f"    • {t}: {', '.join(cols)}")

    # ------------------------------------------------------------------ #
    # 6. Sample Rows
    # ------------------------------------------------------------------ #
    print("\n[6] Sample Rows (first 5):")
    df.show(5, truncate=False)

    # ------------------------------------------------------------------ #
    # 7. Descriptive Statistics
    # ------------------------------------------------------------------ #
    print("\n[7] Descriptive Statistics:")
    df.describe().show()

    # ------------------------------------------------------------------ #
    # 8. Summary
    # ------------------------------------------------------------------ #
    print("\n" + "=" * 70)
    print(f"  ✓ Dataset loaded: {row_count:,} rows × {col_count} columns")
    print(f"  ✓ Data types present: {', '.join(sorted(type_set))}")
    print("=" * 70)

    spark.stop()
    return df


if __name__ == "__main__":
    load_and_inspect()
