"""
run_pipeline.py
===============
Orchestrator script that runs the entire Chicago Crime Analytics pipeline
end-to-end. Each phase is executed as a subprocess to ensure clean
SparkSession lifecycle management.

Author : Bibek Paudyal
Module : STW7082CEM - Big Data Analytics

Usage:
    python run_pipeline.py          # Run all phases
    python run_pipeline.py 3 5 6    # Run only phases 3, 5, and 6
"""

import os
import sys
import time
import subprocess
import datetime

# Reconfigure stdout and stderr for UTF-8 encoding (resolves Windows command prompt encoding issues)
sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')


# ------------------------------------------------------------------ #
# Configuration
# ------------------------------------------------------------------ #
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

SCRIPTS = {
    1: ("01_environment_check.py", "Environment Check"),
    2: ("02_data_loading_and_schema.py", "Data Loading & Schema"),
    3: ("03_data_cleaning.py", "Data Cleaning"),
    4: ("04_eda.py", "Exploratory Data Analysis"),
    5: ("05_feature_engineering.py", "Feature Engineering"),
    6: ("06_classification.py", "Classification"),
    7: ("07_clustering.py", "Clustering"),
    8: ("08_tableau_export.py", "Tableau Export"),
}

# Python executable — use the same interpreter that launched this script
PYTHON = sys.executable


class Tee:
    """A wrapper that duplicates write operations to stdout/stderr and a file."""
    def __init__(self, original_stream, log_file):
        self.original_stream = original_stream
        self.log_file = log_file

    def write(self, data):
        self.original_stream.write(data)
        self.original_stream.flush()
        if self.log_file:
            self.log_file.write(data)
            self.log_file.flush()

    def flush(self):
        self.original_stream.flush()
        if self.log_file:
            self.log_file.flush()


def run_script(script_num, script_file, description):
    """Run a single pipeline script as a subprocess and stream output in real-time."""
    script_path = os.path.join(BASE_DIR, script_file)

    print("\n" + "█" * 70)
    print(f"  PHASE {script_num}: {description}")
    print(f"  Script: {script_file}")
    print("█" * 70)

    start_time = time.time()

    try:
        process = subprocess.Popen(
            [PYTHON, script_path],
            cwd=BASE_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            errors='replace'
        )

        # Stream output line by line in real-time
        for line in process.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()

        process.wait()
        elapsed = time.time() - start_time

        if process.returncode == 0:
            print(f"\n  ✓ Phase {script_num} completed in {elapsed:.1f}s")
            return True, elapsed
        else:
            raise subprocess.CalledProcessError(process.returncode, [PYTHON, script_path])

    except Exception as e:
        elapsed = time.time() - start_time
        ret_code = e.returncode if isinstance(e, subprocess.CalledProcessError) else -1
        print(f"\n  ✗ Phase {script_num} FAILED after {elapsed:.1f}s")
        print(f"  Return code: {ret_code}")
        return False, elapsed


def main():
    """Run the full pipeline or selected phases."""
    # Create logs directory if it doesn't exist
    logs_dir = os.path.abspath(os.path.join(BASE_DIR, "..", "outputs", "logs"))
    os.makedirs(logs_dir, exist_ok=True)

    # Generate timestamped log filename
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"pipeline_run_{timestamp}.log"
    log_path = os.path.join(logs_dir, log_filename)

    # Open log file
    log_file = open(log_path, "w", encoding="utf-8")
    
    # Save original streams and redirect
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    sys.stdout = Tee(original_stdout, log_file)
    sys.stderr = Tee(original_stderr, log_file)

    try:
        print("=" * 70)
        print("  CHICAGO CRIME ANALYTICS PIPELINE — ORCHESTRATOR")
        print("=" * 70)

        # Determine which phases to run
        if len(sys.argv) > 1:
            phases = [int(arg) for arg in sys.argv[1:]]
            print(f"\n  Running selected phases: {phases}")
        else:
            phases = list(SCRIPTS.keys())
            print(f"\n  Running ALL phases (1-{len(SCRIPTS)})")

        # Validate phases
        for p in phases:
            if p not in SCRIPTS:
                print(f"\n  ✗ Invalid phase number: {p}. Valid: {list(SCRIPTS.keys())}")
                sys.exit(1)

        total_start = time.time()
        results = []

        for phase_num in phases:
            script_file, description = SCRIPTS[phase_num]
            success, elapsed = run_script(phase_num, script_file, description)
            results.append((phase_num, description, success, elapsed))

            if not success:
                print(f"\n  ⚠ Pipeline halted at Phase {phase_num}.")
                print(f"  Fix the issue and re-run: python run_pipeline.py {phase_num}")
                break

        # ------------------------------------------------------------------ #
        # Final Summary
        # ------------------------------------------------------------------ #
        total_elapsed = time.time() - total_start

        print("\n\n" + "=" * 70)
        print("  PIPELINE EXECUTION SUMMARY")
        print("=" * 70)
        print(f"\n  {'Phase':>6s}  {'Description':<30s} {'Status':>8s} {'Time':>10s}")
        print(f"  {'-'*6}  {'-'*30} {'-'*8} {'-'*10}")

        for phase_num, description, success, elapsed in results:
            status = "✓ PASS" if success else "✗ FAIL"
            print(f"  {phase_num:>6d}  {description:<30s} {status:>8s} {elapsed:>9.1f}s")

        print(f"\n  Total elapsed time: {total_elapsed:.1f}s ({total_elapsed/60:.1f} minutes)")

        all_passed = all(s for _, _, s, _ in results)
        if all_passed:
            print("\n  ✓ ALL PHASES COMPLETED SUCCESSFULLY!")
        else:
            print("\n  ✗ SOME PHASES FAILED — check output above")
            sys.exit(1)

        print("=" * 70)

    finally:
        # Restore original streams
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        log_file.close()
        print(f"\n[Capture] Log file saved to: {log_path}")


if __name__ == "__main__":
    main()
