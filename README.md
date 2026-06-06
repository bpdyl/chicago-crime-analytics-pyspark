# Big Data Analytics of Chicago Crime Patterns

**Arrest Prediction and Hotspot Clustering Using PySpark and Tableau**

A distributed big-data analytics pipeline over the City of Chicago *Crimes – 2001 to Present*
dataset (~7.8M incident records, 22 attributes). The project ingests, cleans, explores, models
and visualises the data with **Apache Spark (PySpark)** and **Tableau**, running end-to-end on a
single Windows workstation.

| | |
|---|---|
| **Module** | STW7082CEM – Big Data Management |
| **Author** | Bibek Paudyal — Softwarica ID 250288 / Coventry ID 17108876 |
| **Institution** | Softwarica College of IT & E-commerce, in collaboration with Coventry University |
| **Stack** | PySpark 3.5.8, Python 3.11, Java 17, Tableau Desktop Professional 2026.2.0 |

---

## 1. Overview

The pipeline runs as **eight idempotent stages**. Each stage reads a typed Parquet artefact from
its predecessor and writes the next, so the workflow is restartable and reproducible:

1. **Environment check** – validate Java/Spark/Hadoop and the SparkSession.
2. **Data loading & schema** – explicit 22-field `StructType` (single deterministic pass).
3. **Cleaning** – single-pass null analysis, coordinate/outlier filtering, type casting, dedup → Parquet.
4. **EDA** – 10 Spark aggregations rendered with Matplotlib/Seaborn.
5. **Feature engineering** – temporal features, FBI-code severity tiers, `StringIndexer` encoding.
6. **Classification** – stratified 70/30 split, class weights, 3 models with target-leakage control.
7. **Clustering** – K-Means hotspot detection with elbow + silhouette selection.
8. **Tableau export** – 9 analyst-ready CSVs + a clustered sample.

A lightweight orchestrator (`scripts/run_pipeline.py`) runs all stages and logs per-stage timings.

---

## 2. Key Results

- **Cleaning:** 7,784,664 raw rows → **7,697,698 retained (98.88%)** after dropping 86,848
  null-coordinate rows (1.12%) and 118 geographic outliers.
- **Class balance:** 26.18% arrest rate (2,015,119 arrests vs 5,682,579 non-arrests).
- **Arrest prediction (test AUC):** Logistic Regression 0.7107 · Random Forest (10 features)
  **0.8481** · Random Forest (geo-temporal, 8 features) 0.6563.
- **Target leakage:** the 0.8481 − 0.6563 = **0.1918 AUC** gap, plus the fact that crime-type
  features hold **~92%** of Random Forest importance (PrimaryType 74.3%, Severity 17.9%), shows how
  much "accuracy" comes from features that encode per-offence base arrest rates.
- **Clustering:** K-Means **K=5** (silhouette 0.4106); five spatial hotspots with arrest rates
  ranging from **11.5% to 40.2%**.
- **Runtime:** full pipeline ≈ **46.5 minutes** (2,792.5 s), dominated by classification.

---

## 3. Repository Structure

```
Assignment/
├── crime_dataset/
│   └── Crimes_-_2001_to_Present.csv         # raw input (~7.8M rows)
├── notebooks/
│   └── chicago_crime_analysis.ipynb         # full pipeline as a single notebook
├── scripts/
│   ├── 01_environment_check.py
│   ├── 02_data_loading_and_schema.py
│   ├── 03_data_cleaning.py
│   ├── 04_eda.py
│   ├── 05_feature_engineering.py
│   ├── 06_classification.py
│   ├── 07_clustering.py
│   ├── 08_tableau_export.py
│   ├── generate_twb.py / generate_twb_rich.py   # build the Tableau workbook
│   └── run_pipeline.py                       # orchestrator (runs 01–08)
├── outputs/
│   ├── cleaned_data.parquet                  # stage 3 output
│   ├── featured_data.parquet                 # stage 5 output
│   ├── plots/                                # 16 generated charts (.png)
│   ├── models/                               # metrics JSON + feature_importance.csv
│   ├── tableau_data/                         # 9 analyst CSVs + clustered sample
│   └── logs/                                 # per-stage execution logs
├── report/
│   ├── Bibek_Paudyal_250288.tex              # final report (LaTeX)
│   ├── screenshots/                          # 36 evidence screenshots
│   └── ...
├── Chicago_Crime_Analytics.twb               # final Tableau workbook
├── BibekPaudyal_250288_big_data_proposal.pdf # approved project proposal
└── Bibek_Paudyal_250288.pdf                  # compiled report
```

---

## 4. Environment Setup (Windows)

Spark on Windows requires careful version pinning and Hadoop native binaries.

| Component | Version | Notes |
|---|---|---|
| OS | Windows 10 | |
| Java (JDK) | Adoptium 17.0.19.10-hotspot | **Pin to 17** — Spark 3.5.x fails on newer JDKs |
| Python | 3.11.0 | **Pin to 3.11** — PySpark 3.5.8 incompatible with 3.12+ |
| Apache Spark | 3.5.8 (Hadoop 3) | run in `local[*]`, 4 GB driver |
| Tableau Desktop | Professional 2026.2.0 | for the workbook |

**Steps**

1. Install **Java 17 (Adoptium)** and set `JAVA_HOME`.
2. Install **Spark 3.5.8 (Hadoop 3)**; set `SPARK_HOME` and add `%SPARK_HOME%\bin` to `PATH`.
3. Install Hadoop's Windows binaries (`winutils.exe`, `hadoop.dll`) into `%HADOOP_HOME%\bin`.
4. Create a Python 3.11 virtual environment and install dependencies:

   ```powershell
   py -3.11 -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

5. Verify the setup:

   ```powershell
   python scripts\01_environment_check.py
   ```

---

## 5. How to Run

**Place the dataset** at `crime_dataset/Crimes_-_2001_to_Present.csv`
([Kaggle: utkarshx27/crimes-2001-to-present](https://www.kaggle.com/datasets/utkarshx27/crimes-2001-to-present)).

**Option A — full pipeline (recommended):**

```powershell
python scripts\run_pipeline.py
```

**Option B — stage by stage:**

```powershell
python scripts\02_data_loading_and_schema.py
python scripts\03_data_cleaning.py
python scripts\04_eda.py
python scripts\05_feature_engineering.py
python scripts\06_classification.py
python scripts\07_clustering.py
python scripts\08_tableau_export.py
```

**Option C — notebook:** open `notebooks/chicago_crime_analysis.ipynb` and run all cells (same logic).

Outputs are written to `outputs/` (Parquet, plots, model metrics, Tableau CSVs, logs).

---

## 6. Visualisation (Tableau)

Open `Chicago_Crime_Analytics.twb` in Tableau Desktop. It reads the CSVs from
`outputs/tableau_data/` and presents four themed dashboards plus a Master Dashboard:

1. **Executive Overview** – KPIs and incident/arrest-rate trends (2023 annotated as partial).
2. **Crime Composition** – top types, locations, severity tiers, domestic split.
3. **Geographic Intelligence** – district choropleth and the K-Means cluster map.
4. **ML Performance** – model comparison, feature importance, cluster arrest rates.

---

## 7. Report

The full academic report is in `report/Bibek_Paudyal_250288.tex` (compiled PDF:
`Bibek_Paudyal_250288.pdf`). Compile with:

```powershell
pdflatex Bibek_Paudyal_250288.tex
pdflatex Bibek_Paudyal_250288.tex
```

(Citations use a manual `thebibliography`, so no `biber`/`bibtex` pass is required. Figures resolve
from `report/screenshots/` and `../outputs/plots/`.)

---

## 8. Notes & Limitations

- The data records **reported** crime and arrests, reflecting reporting/enforcement behaviour
  rather than true offence rates; arrest-prediction models risk encoding historical bias.
- **2023 is partial** (January–April only) — read every time series accordingly.
- The midnight/noon spikes in the hourly chart are a **timestamp artefact** (incidents of unknown
  exact time logged at 00:00 or 12:00), not behavioural peaks.
- Run in `local[*]` mode; a distributed cluster would reduce runtime and allow wider tuning.
