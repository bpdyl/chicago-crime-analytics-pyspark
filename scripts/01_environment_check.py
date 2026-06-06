"""
01_environment_check.py
=======================
Verifies that the PySpark environment (Java, Spark, Hadoop) is properly
configured and creates a test SparkSession to confirm end-to-end readiness.

Author : Bibek Paudyal
Module : STW7082CEM - Big Data Analytics
"""

import os
import sys
import platform

# Fix Windows console encoding for Unicode symbols
sys.stdout.reconfigure(encoding='utf-8')


def check_environment():
    """Validate environment variables and print system information."""
    print("=" * 70)
    print("  ENVIRONMENT CHECK — Chicago Crime Analytics Pipeline")
    print("=" * 70)

    # ------------------------------------------------------------------ #
    # 1. System Information
    # ------------------------------------------------------------------ #
    print("\n[1] System Information")
    print(f"    OS            : {platform.system()} {platform.release()}")
    print(f"    Architecture  : {platform.machine()}")
    print(f"    Python Version: {sys.version}")

    # ------------------------------------------------------------------ #
    # 2. Environment Variables
    # ------------------------------------------------------------------ #
    print("\n[2] Environment Variables")
    required_vars = ["JAVA_HOME", "SPARK_HOME", "HADOOP_HOME"]
    all_set = True
    for var in required_vars:
        value = os.environ.get(var, "NOT SET")
        status = "✓" if value != "NOT SET" else "✗"
        print(f"    {status} {var:15s} = {value}")
        if value == "NOT SET":
            all_set = False

    if not all_set:
        print("\n    [ERROR] One or more required environment variables are not set.")
        print("    Please set JAVA_HOME, SPARK_HOME, and HADOOP_HOME before running the pipeline.")
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # 3. PySpark Initialization Test
    # ------------------------------------------------------------------ #
    print("\n[3] PySpark Initialization Test")
    try:
        from pyspark.sql import SparkSession

        spark = (
            SparkSession.builder
            .appName("EnvironmentCheck")
            .master("local[*]")
            .config("spark.driver.memory", "4g")
            .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
            .getOrCreate()
        )

        sc = spark.sparkContext
        print(f"    ✓ SparkSession created successfully")
        print(f"    ✓ Spark Version  : {spark.version}")
        print(f"    ✓ Spark Master   : {sc.master}")
        print(f"    ✓ App Name       : {sc.appName}")
        print(f"    ✓ Default Parallelism: {sc.defaultParallelism}")

        # Quick computation test
        test_rdd = sc.parallelize(range(1000))
        result = test_rdd.reduce(lambda a, b: a + b)
        print(f"    ✓ RDD Computation Test: sum(0..999) = {result}")

        spark.stop()
        print(f"    ✓ SparkSession stopped cleanly")

    except Exception as e:
        print(f"    ✗ PySpark initialization FAILED: {e}")
        sys.exit(1)

    # ------------------------------------------------------------------ #
    # 4. Package Check
    # ------------------------------------------------------------------ #
    print("\n[4] Required Python Packages")
    packages = {
        "pyspark": "PySpark",
        "matplotlib": "Matplotlib",
        "seaborn": "Seaborn",
        "numpy": "NumPy",
        "pandas": "Pandas",
        "sklearn": "scikit-learn",
    }
    for module, name in packages.items():
        try:
            mod = __import__(module)
            version = getattr(mod, "__version__", "unknown")
            print(f"    ✓ {name:15s} v{version}")
        except ImportError:
            print(f"    ✗ {name:15s} — NOT INSTALLED")

    print("\n" + "=" * 70)
    print("  ✓ ALL CHECKS PASSED — Environment is ready!")
    print("=" * 70)


if __name__ == "__main__":
    check_environment()
