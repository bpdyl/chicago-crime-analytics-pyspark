"""
04_eda.py
=========
Performs Exploratory Data Analysis on the cleaned Chicago Crimes dataset
using PySpark SQL/DataFrame API. Generates 10 visualizations saved as
PNG files for use in the report and as evidence of analysis.

Author : Bibek Paudyal
Module : STW7082CEM - Big Data Analytics
"""

import os
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

import sys
sys.stdout.reconfigure(encoding='utf-8')


# ------------------------------------------------------------------ #
# Paths
# ------------------------------------------------------------------ #
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLEAN_PARQUET = os.path.join(BASE_DIR, "outputs", "cleaned_data.parquet")
PLOTS_DIR = os.path.join(BASE_DIR, "outputs", "plots")
os.makedirs(PLOTS_DIR, exist_ok=True)

# ------------------------------------------------------------------ #
# Plot Styling
# ------------------------------------------------------------------ #
sns.set_theme(style="whitegrid", palette="deep")
plt.rcParams.update({
    "figure.figsize": (12, 6),
    "font.size": 12,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
})


def create_spark_session(app_name="EDA"):
    """Create and return a configured SparkSession."""
    return (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        .getOrCreate()
    )


def run_eda():
    """Execute all EDA analyses and generate plots."""
    spark = create_spark_session("04_EDA")

    print("=" * 70)
    print("  EXPLORATORY DATA ANALYSIS")
    print("=" * 70)

    # Load cleaned data
    print("\n[0] Loading cleaned Parquet data...")
    df = spark.read.parquet(CLEAN_PARQUET)

    # Extract temporal features for EDA
    df = df.withColumn("Hour", F.hour("Date"))
    df = df.withColumn("DayOfWeek", F.dayofweek("Date"))  # 1=Sunday, 7=Saturday
    df = df.withColumn("Month", F.month("Date"))

    row_count = df.count()
    print(f"    Loaded {row_count:,} rows")

    # ================================================================== #
    # ANALYSIS 1: Crime Count by Year
    # ================================================================== #
    print("\n[1] Crime count by year...")
    yearly = (
        df.groupBy("Year")
        .count()
        .orderBy("Year")
        .toPandas()
    )

    fig, ax = plt.subplots(figsize=(14, 6))
    ax.bar(yearly["Year"], yearly["count"], color=sns.color_palette("viridis", len(yearly)), edgecolor="none")
    ax.set_title("Total Crimes by Year in Chicago (2001–Present)", fontweight="bold")
    ax.set_xlabel("Year")
    ax.set_ylabel("Number of Crimes")
    ax.ticklabel_format(style="plain", axis="y")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "01_crimes_by_year.png"), dpi=150)
    plt.close()
    print("    ✓ Saved 01_crimes_by_year.png")

    # ================================================================== #
    # ANALYSIS 2: Top 10 Crime Types
    # ================================================================== #
    print("\n[2] Top 10 crime types...")
    crime_types = (
        df.groupBy("Primary Type")
        .count()
        .orderBy(F.desc("count"))
        .limit(10)
        .toPandas()
    )

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = sns.color_palette("magma", len(crime_types))
    ax.barh(crime_types["Primary Type"][::-1], crime_types["count"][::-1], color=colors)
    ax.set_title("Top 10 Crime Types in Chicago", fontweight="bold")
    ax.set_xlabel("Number of Incidents")
    ax.ticklabel_format(style="plain", axis="x")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "02_top10_crime_types.png"), dpi=150)
    plt.close()
    print("    ✓ Saved 02_top10_crime_types.png")

    # ================================================================== #
    # ANALYSIS 3: Arrest Rate by Crime Type (Top 10)
    # ================================================================== #
    print("\n[3] Arrest rate by crime type...")
    arrest_rate = (
        df.withColumn("Arrest_Int", F.col("Arrest").cast("int"))
        .groupBy("Primary Type")
        .agg(
            F.count("*").alias("total"),
            F.mean("Arrest_Int").alias("arrest_rate")
        )
        .orderBy(F.desc("total"))
        .limit(10)
        .toPandas()
    )

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = sns.color_palette("RdYlGn", len(arrest_rate))
    bars = ax.barh(
        arrest_rate["Primary Type"][::-1],
        arrest_rate["arrest_rate"][::-1] * 100,
        color=colors
    )
    ax.set_title("Arrest Rate by Crime Type (Top 10 Most Common)", fontweight="bold")
    ax.set_xlabel("Arrest Rate (%)")
    for bar, val in zip(bars, arrest_rate["arrest_rate"][::-1] * 100):
        ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2,
                f"{val:.1f}%", va="center", fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "03_arrest_rate_by_type.png"), dpi=150)
    plt.close()
    print("    ✓ Saved 03_arrest_rate_by_type.png")

    # ================================================================== #
    # ANALYSIS 4: Crimes by Hour of Day
    # ================================================================== #
    print("\n[4] Crimes by hour of day...")
    hourly = (
        df.groupBy("Hour")
        .count()
        .orderBy("Hour")
        .toPandas()
    )

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(hourly["Hour"], hourly["count"], marker="o", linewidth=2,
            color="#E74C3C", markersize=6)
    ax.fill_between(hourly["Hour"], hourly["count"], alpha=0.2, color="#E74C3C")
    ax.set_title("Crime Distribution by Hour of Day", fontweight="bold")
    ax.set_xlabel("Hour of Day (0–23)")
    ax.set_ylabel("Number of Crimes")
    ax.set_xticks(range(0, 24))
    ax.ticklabel_format(style="plain", axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "04_crimes_by_hour.png"), dpi=150)
    plt.close()
    print("    ✓ Saved 04_crimes_by_hour.png")

    # ================================================================== #
    # ANALYSIS 5: Crimes by Day of Week
    # ================================================================== #
    print("\n[5] Crimes by day of week...")
    daily = (
        df.groupBy("DayOfWeek")
        .count()
        .orderBy("DayOfWeek")
        .toPandas()
    )
    day_labels = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]
    daily["DayName"] = [day_labels[d - 1] for d in daily["DayOfWeek"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(daily["DayName"], daily["count"],
           color=sns.color_palette("coolwarm", len(daily)), edgecolor="none")
    ax.set_title("Crime Distribution by Day of Week", fontweight="bold")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Number of Crimes")
    ax.ticklabel_format(style="plain", axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "05_crimes_by_day.png"), dpi=150)
    plt.close()
    print("    ✓ Saved 05_crimes_by_day.png")

    # ================================================================== #
    # ANALYSIS 6: Crimes by Month
    # ================================================================== #
    print("\n[6] Crimes by month...")
    monthly = (
        df.groupBy("Month")
        .count()
        .orderBy("Month")
        .toPandas()
    )
    month_labels = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
                    "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    monthly["MonthName"] = [month_labels[m - 1] for m in monthly["Month"]]

    fig, ax = plt.subplots(figsize=(12, 6))
    ax.plot(monthly["MonthName"], monthly["count"], marker="s", linewidth=2,
            color="#2ECC71", markersize=8)
    ax.fill_between(range(len(monthly)), monthly["count"], alpha=0.15, color="#2ECC71")
    ax.set_title("Crime Seasonality by Month", fontweight="bold")
    ax.set_xlabel("Month")
    ax.set_ylabel("Number of Crimes")
    ax.ticklabel_format(style="plain", axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "06_crimes_by_month.png"), dpi=150)
    plt.close()
    print("    ✓ Saved 06_crimes_by_month.png")

    # ================================================================== #
    # ANALYSIS 7: Top 10 Location Descriptions
    # ================================================================== #
    print("\n[7] Top 10 locations...")
    locations = (
        df.groupBy("Location Description")
        .count()
        .orderBy(F.desc("count"))
        .limit(10)
        .toPandas()
    )

    fig, ax = plt.subplots(figsize=(12, 7))
    colors = sns.color_palette("crest", len(locations))
    ax.barh(locations["Location Description"][::-1], locations["count"][::-1], color=colors)
    ax.set_title("Top 10 Crime Locations", fontweight="bold")
    ax.set_xlabel("Number of Incidents")
    ax.ticklabel_format(style="plain", axis="x")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "07_top10_locations.png"), dpi=150)
    plt.close()
    print("    ✓ Saved 07_top10_locations.png")

    # ================================================================== #
    # ANALYSIS 8: Arrest Distribution (Pie Chart)
    # ================================================================== #
    print("\n[8] Arrest distribution...")
    arrest_dist = (
        df.groupBy("Arrest")
        .count()
        .toPandas()
    )
    arrest_dist["label"] = arrest_dist["Arrest"].map({True: "Arrested", False: "Not Arrested"})

    fig, ax = plt.subplots(figsize=(8, 8))
    colors = ["#E74C3C", "#3498DB"]
    wedges, texts, autotexts = ax.pie(
        arrest_dist["count"], labels=arrest_dist["label"],
        autopct="%1.1f%%", colors=colors, startangle=90,
        textprops={"fontsize": 13}, pctdistance=0.85
    )
    centre_circle = plt.Circle((0, 0), 0.60, fc="white")
    ax.add_artist(centre_circle)
    ax.set_title("Arrest vs Non-Arrest Distribution", fontweight="bold", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "08_arrest_distribution.png"), dpi=150)
    plt.close()
    print("    ✓ Saved 08_arrest_distribution.png")

    # ================================================================== #
    # ANALYSIS 9: Domestic vs Non-Domestic (Pie Chart)
    # ================================================================== #
    print("\n[9] Domestic vs non-domestic...")
    domestic_dist = (
        df.groupBy("Domestic")
        .count()
        .toPandas()
    )
    domestic_dist["label"] = domestic_dist["Domestic"].map(
        {True: "Domestic", False: "Non-Domestic"}
    )

    fig, ax = plt.subplots(figsize=(8, 8))
    colors = ["#F39C12", "#9B59B6"]
    wedges, texts, autotexts = ax.pie(
        domestic_dist["count"], labels=domestic_dist["label"],
        autopct="%1.1f%%", colors=colors, startangle=90,
        textprops={"fontsize": 13}, pctdistance=0.85
    )
    centre_circle = plt.Circle((0, 0), 0.60, fc="white")
    ax.add_artist(centre_circle)
    ax.set_title("Domestic vs Non-Domestic Crimes", fontweight="bold", fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "09_domestic_distribution.png"), dpi=150)
    plt.close()
    print("    ✓ Saved 09_domestic_distribution.png")

    # ================================================================== #
    # ANALYSIS 10: District-level Crime Density
    # ================================================================== #
    print("\n[10] Crime density by district...")
    district = (
        df.filter(F.col("District").isNotNull())
        .groupBy("District")
        .agg(
            F.count("*").alias("crime_count"),
            F.mean(F.col("Arrest").cast("int")).alias("arrest_rate")
        )
        .orderBy("District")
        .toPandas()
    )

    fig, ax1 = plt.subplots(figsize=(14, 6))
    x = range(len(district))
    bars = ax1.bar(x, district["crime_count"],
                   color=sns.color_palette("flare", len(district)), edgecolor="none")
    ax1.set_xlabel("District")
    ax1.set_ylabel("Crime Count", color="#E74C3C")
    ax1.set_title("Crime Count and Arrest Rate by District", fontweight="bold")
    ax1.set_xticks(list(x))
    ax1.set_xticklabels(district["District"].astype(int), rotation=45)
    ax1.ticklabel_format(style="plain", axis="y")

    ax2 = ax1.twinx()
    ax2.plot(x, district["arrest_rate"] * 100, color="#2ECC71",
             marker="o", linewidth=2, markersize=5)
    ax2.set_ylabel("Arrest Rate (%)", color="#2ECC71")

    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_DIR, "10_crime_by_district.png"), dpi=150)
    plt.close()
    print("    ✓ Saved 10_crime_by_district.png")

    # ================================================================== #
    # Summary
    # ================================================================== #
    print("\n" + "=" * 70)
    print(f"  ✓ All 10 EDA visualizations saved to: {PLOTS_DIR}")
    print("=" * 70)

    spark.stop()


if __name__ == "__main__":
    run_eda()
