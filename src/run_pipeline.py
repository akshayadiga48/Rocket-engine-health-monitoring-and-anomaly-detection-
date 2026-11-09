"""
One-Click Master Pipeline Runner for Rocket Engine Anomaly Detection.
Executes:
1. Dataset split verification (split_dataset.py)
2. Method 1: Fixed Threshold Monitoring (monitor_fixed_threshold.py)
3. Method 2: Standard Isolation Forest (monitor_standard_isolation.py)
4. Method 3: Phase-Aware Isolation Forest (monitor_phase_aware_isolation.py)
5. Verifies benchmark_metrics.json and prints comparative summary
6. Optionally launches the Streamlit Dashboard
"""

import os
import sys
import json
import subprocess
import pandas as pd

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

def run_step(script_name, description):
    print("\n" + "=" * 65)
    print(f"STEP: {description}")
    print("=" * 65)
    script_path = os.path.join(SCRIPT_DIR, script_name)
    if not os.path.exists(script_path):
        print(f"[ERROR] Script not found: {script_path}")
        sys.exit(1)
        
    cmd = [sys.executable, script_path]
    result = subprocess.run(cmd, cwd=PROJECT_ROOT)
    if result.returncode != 0:
        print(f"[ERROR] {script_name} failed with exit code {result.returncode}")
        sys.exit(result.returncode)

def main():
    print("=" * 70)
    print("  ROCKET ENGINE HEALTH MONITORING (ISHM) - MASTER PIPELINE")
    print("=" * 70)
    
    # Check data files
    train_path = os.path.join(DATA_DIR, "train_data.csv")
    test_path = os.path.join(DATA_DIR, "test_data.csv")
    master_path = os.path.join(DATA_DIR, "rocket_engine_anomaly_dataset.csv")
    
    if not os.path.exists(master_path):
        run_step("generate_dataset.py", "Generating Master Telemetry Dataset (25 hot-fire runs)")
        
    if not os.path.exists(train_path) or not os.path.exists(test_path):
        run_step("split_dataset.py", "Partitioning into Leak-Free Train & Test Datasets")
        
    # Execute 3 monitoring algorithms
    run_step("monitor_fixed_threshold.py", "Running Method 1: Fixed Threshold Monitoring")
    run_step("monitor_standard_isolation.py", "Running Method 2: Standard Isolation Forest")
    run_step("monitor_phase_aware_isolation.py", "Running Method 3: Phase-Aware Isolation Forest")
    
    # Print Benchmark Summary
    metrics_file = os.path.join(RESULTS_DIR, "benchmark.json")
    if not os.path.exists(metrics_file):
        metrics_file = os.path.join(RESULTS_DIR, "benchmark_metrics.json")
    if os.path.exists(metrics_file):
        print("\n" + "=" * 70)
        print("  FINAL QUANTITATIVE BENCHMARK EVALUATION (Unseen test_data.csv)")
        print("=" * 70)
        with open(metrics_file, "r") as f:
            data = json.load(f)
            
        rows = []
        for k, v in data.items():
            rows.append({
                "Method": v.get("method_name"),
                "Precision": f"{v.get('precision', 0)*100:.1f}%",
                "Recall": f"{v.get('recall', 0)*100:.1f}%",
                "F1-Score": f"{v.get('f1_score', 0)*100:.1f}%",
                "Throttling FAR": f"{v.get('throttle_far', 0)*100:.2f}%",
                "Detection Delay": f"{v.get('mean_detection_delay_sec', 0):.2f} s",
                "Execution Time": f"{v.get('execution_time_sec', 0):.3f} s"
            })
        df_summary = pd.DataFrame(rows)
        print(df_summary.to_string(index=False))
        print("=" * 70)
        
    print("\n[SUCCESS] Pipeline completed successfully!")
    print("\nTo launch the Mission Control Dashboard, run:")
    print("  python -m streamlit run src/app.py\n")

if __name__ == "__main__":
    main()
