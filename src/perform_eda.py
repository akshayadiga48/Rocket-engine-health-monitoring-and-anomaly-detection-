"""
Comprehensive Exploratory Data Analysis (EDA) for Rocket Engine Telemetry.
Generates publication-quality figures, statistical distributions, and correlation matrices
grounded in NASA RS-25 staged-combustion physics.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Configure paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
DATA_PATH = os.path.join(PROJECT_ROOT, "data", "rocket_engine_anomaly_dataset.csv")
EDA_DIR = os.path.join(PROJECT_ROOT, "results", "eda")

os.makedirs(EDA_DIR, exist_ok=True)

# Set clean aesthetic styling
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['figure.dpi'] = 300

def load_data():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    print(f"[EDA] Loaded master dataset: {df.shape[0]:,} rows, {df.shape[1]} columns")
    return df

def generate_summary_statistics(df):
    print("[EDA] Generating statistical summary tables...")
    sensor_cols = [
        'p_mcc_bar', 'throttle_pct', 'm_ox_kg_s', 'm_fuel_kg_s', 'of_mixture_ratio',
        'p_hpotp_disch_bar', 't_hpotp_turb_k', 'rpm_hpotp', 'vib_hpotp_radial_g',
        'p_hpftp_disch_bar', 't_hpftp_turb_k', 'rpm_hpftp', 'vib_hpftp_radial_g',
        'coolant_dp_bar', 'coolant_jacket_temp_k'
    ]
    
    # 1. Overall stats
    stats_df = df[sensor_cols].describe().T
    stats_df['skewness'] = df[sensor_cols].skew()
    stats_df['kurtosis'] = df[sensor_cols].kurtosis()
    stats_df.to_csv(os.path.join(EDA_DIR, "overall_sensor_statistics.csv"))
    
    # 2. Phase-wise stats
    phase_stats = df.groupby('operational_phase')[sensor_cols].agg(['mean', 'std']).T
    phase_stats.to_csv(os.path.join(EDA_DIR, "phase_wise_sensor_statistics.csv"))
    print("[EDA] Saved statistical summaries to CSV.")

def plot_correlation_matrix(df):
    print("[EDA] Generating Sensor Correlation Heatmap...")
    sensor_cols = [
        'p_mcc_bar', 'throttle_pct', 'm_ox_kg_s', 'm_fuel_kg_s', 'of_mixture_ratio',
        'p_hpotp_disch_bar', 't_hpotp_turb_k', 'rpm_hpotp', 'vib_hpotp_radial_g',
        'p_hpftp_disch_bar', 't_hpftp_turb_k', 'rpm_hpftp', 'vib_hpftp_radial_g',
        'coolant_dp_bar', 'coolant_jacket_temp_k'
    ]
    
    corr = df[sensor_cols].corr()
    
    fig, ax = plt.subplots(figsize=(12, 10))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(230, 20, as_cmap=True)
    
    sns.heatmap(
        corr, mask=mask, cmap=cmap, vmin=-1.0, vmax=1.0, center=0,
        square=True, linewidths=.5, cbar_kws={"shrink": .8},
        annot=True, fmt=".2f", annot_kws={"size": 8}, ax=ax
    )
    ax.set_title("NASA RS-25 Telemetry: Inter-Sensor Pearson Correlation Matrix\nRevealing Tight Hydraulic & Aerothermodynamic Closed-Loop Coupling", fontsize=13, fontweight='bold', pad=15)
    plt.tight_layout()
    fig.savefig(os.path.join(EDA_DIR, "1_sensor_correlation_matrix.png"))
    plt.close()

def plot_bimodal_distributions(df):
    print("[EDA] Generating Multimodal Distribution Plots (Proof why global ML fails)...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Chamber Pressure (Pc)
    sns.histplot(data=df, x='p_mcc_bar', hue='operational_phase', kde=True, ax=axes[0, 0], palette='tab10', bins=40, legend=False)
    axes[0, 0].set_title("A. Bimodal Chamber Pressure Distribution (Pc)", fontweight='bold')
    axes[0, 0].set_xlabel("Chamber Pressure (bar)")
    axes[0, 0].axvline(132, color='blue', linestyle='--', label='Cruise 65% Mode (~132 bar)')
    axes[0, 0].axvline(212, color='red', linestyle='--', label='Mainstage 104% Mode (~212 bar)')
    axes[0, 0].legend(loc='upper left', fontsize=9)
    
    # 2. HPFTP Turbine Discharge Temperature
    sns.histplot(data=df, x='t_hpftp_turb_k', hue='operational_phase', kde=True, ax=axes[0, 1], palette='tab10', bins=40, legend=False)
    axes[0, 1].set_title("B. HPFTP Turbine Gas Temperature", fontweight='bold')
    axes[0, 1].set_xlabel("Temperature (K)")
    axes[0, 1].axvline(1080, color='red', linestyle='-', linewidth=2, label='NASA Abort Redline (1080 K)')
    axes[0, 1].legend(loc='upper right', fontsize=9)
    
    # 3. HPOTP Bearing Radial Vibration
    sns.histplot(data=df, x='vib_hpotp_radial_g', hue='operational_phase', kde=True, ax=axes[1, 0], palette='tab10', bins=40, legend=False)
    axes[1, 0].set_title("C. HPOTP Bearing Vibration Distribution", fontweight='bold')
    axes[1, 0].set_xlabel("Radial Vibration (g_rms)")
    axes[1, 0].axvline(8.5, color='red', linestyle='-', linewidth=2, label='NASA Abort Redline (8.5 g)')
    axes[1, 0].legend(loc='upper right', fontsize=9)
    
    # 4. Commanded Throttle Profile Distribution
    sns.histplot(data=df, x='throttle_pct', hue='operational_phase', ax=axes[1, 1], palette='tab10', bins=30)
    axes[1, 1].set_title("D. Power Level Allocation Across Flight Regimes", fontweight='bold')
    axes[1, 1].set_xlabel("Commanded Throttle (%)")
    
    plt.suptitle("Multimodal Sensor Distributions: Quantitative Proof of Non-Stationary Flight Regimes", fontsize=15, fontweight='bold', y=0.99)
    plt.tight_layout()
    fig.savefig(os.path.join(EDA_DIR, "2_bimodal_sensor_distributions.png"))
    plt.close()

def plot_phase_breakdown(df):
    print("[EDA] Generating Flight Phase & Anomaly Class Breakdown...")
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # Phase observation count
    phase_order = ["Ignition", "Ramp_Up", "Mainstage_104", "Throttle_Down", "Cruising_65", "Throttle_Up", "Mainstage_100", "Shutdown"]
    phase_counts = df['operational_phase'].value_counts().reindex(phase_order)
    
    sns.barplot(x=phase_counts.index, y=phase_counts.values, ax=axes[0], palette='crest')
    axes[0].set_title("A. Observation Distribution Across Operational Phases", fontweight='bold')
    axes[0].set_ylabel("Total Observations (10 Hz steps)")
    axes[0].set_xticklabels(axes[0].get_xticklabels(), rotation=35, ha='right')
    for p in axes[0].patches:
        axes[0].annotate(f"{int(p.get_height()):,}", (p.get_x() + p.get_width() / 2., p.get_height()),
                         ha='center', va='center', xytext=(0, 5), textcoords='offset points', fontsize=9)

    # Anomaly classes
    ano_df = df[df['anomaly_flag'] == 1]['anomaly_class'].value_counts()
    sns.barplot(x=ano_df.values, y=ano_df.index, ax=axes[1], palette='magma')
    axes[1].set_title("B. Representation of Verified Failure Modes in Dataset", fontweight='bold')
    axes[1].set_xlabel("Number of Anomalous Observations")
    for p in axes[1].patches:
        axes[1].annotate(f"{int(p.get_width()):,}", (p.get_width(), p.get_y() + p.get_height() / 2.),
                         ha='left', va='center', xytext=(5, 0), textcoords='offset points', fontsize=9)
                         
    plt.tight_layout()
    fig.savefig(os.path.join(EDA_DIR, "3_phase_and_failure_mode_breakdown.png"))
    plt.close()

def plot_phase_boxplots(df):
    print("[EDA] Generating Phase-Wise Sensor Boxplots...")
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    phase_order = ["Ignition", "Ramp_Up", "Mainstage_104", "Throttle_Down", "Cruising_65", "Throttle_Up", "Mainstage_100", "Shutdown"]
    
    # 1. Pc boxplot
    sns.boxplot(data=df, x='operational_phase', y='p_mcc_bar', order=phase_order, ax=axes[0, 0], palette='Set2')
    axes[0, 0].set_title("A. Chamber Pressure (Pc) by Phase: Demonstrating Step Shift", fontweight='bold')
    axes[0, 0].set_xticklabels(axes[0, 0].get_xticklabels(), rotation=30, ha='right')
    axes[0, 0].axhline(180, color='red', linestyle='--', label='Static Redline (180 bar)')
    axes[0, 0].legend(loc='lower right', fontsize=9)
    
    # 2. HPOTP Vibration
    sns.boxplot(data=df, x='operational_phase', y='vib_hpotp_radial_g', order=phase_order, ax=axes[0, 1], palette='Set2')
    axes[0, 1].set_title("B. HPOTP Radial Bearing Vibration by Phase", fontweight='bold')
    axes[0, 1].set_xticklabels(axes[0, 1].get_xticklabels(), rotation=30, ha='right')
    axes[0, 1].axhline(8.5, color='red', linestyle='--', label='NASA Redline (8.5 g)')
    axes[0, 1].legend(loc='upper right', fontsize=9)
    
    # 3. HPFTP Turbine Temp
    sns.boxplot(data=df, x='operational_phase', y='t_hpftp_turb_k', order=phase_order, ax=axes[1, 0], palette='Set2')
    axes[1, 0].set_title("C. HPFTP Turbine Discharge Temperature by Phase", fontweight='bold')
    axes[1, 0].set_xticklabels(axes[1, 0].get_xticklabels(), rotation=30, ha='right')
    axes[1, 0].axhline(1080, color='red', linestyle='--', label='NASA Redline (1080 K)')
    axes[1, 0].legend(loc='upper right', fontsize=9)
    
    # 4. Regenerative Coolant dP
    sns.boxplot(data=df, x='operational_phase', y='coolant_dp_bar', order=phase_order, ax=axes[1, 1], palette='Set2')
    axes[1, 1].set_title("D. Regenerative Cooling Jacket Delta-P by Phase", fontweight='bold')
    axes[1, 1].set_xticklabels(axes[1, 1].get_xticklabels(), rotation=30, ha='right')
    axes[1, 1].axhline(65, color='red', linestyle='--', label='Jacket Trip Limit (65 bar)')
    axes[1, 1].legend(loc='upper right', fontsize=9)
    
    plt.suptitle("Phase-Conditioned Operational Envelopes: Why Static Envelopes Fail", fontsize=15, fontweight='bold', y=0.99)
    plt.tight_layout()
    fig.savefig(os.path.join(EDA_DIR, "4_phase_sensor_boxplots.png"))
    plt.close()

def plot_physical_coupling(df):
    print("[EDA] Generating Physical Coupling Scatterplots...")
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. Pc vs LOX Mass Flow
    sns.scatterplot(
        data=df, x='m_ox_kg_s', y='p_mcc_bar', hue='operational_phase',
        alpha=0.6, s=15, palette='tab10', ax=axes[0]
    )
    axes[0].set_title("A. Combustion Law: Chamber Pressure vs. LOX Mass Flow Rate", fontweight='bold')
    axes[0].set_xlabel("Oxidizer Mass Flow Rate (kg/s)")
    axes[0].set_ylabel("Chamber Pressure Pc (bar)")
    axes[0].legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    
    # 2. HPOTP RPM vs Discharge Pressure
    sns.scatterplot(
        data=df, x='rpm_hpotp', y='p_hpotp_disch_bar', hue='operational_phase',
        alpha=0.6, s=15, palette='tab10', ax=axes[1]
    )
    axes[1].set_title("B. Turbopump Affinity Law: Discharge Pressure vs. Shaft RPM", fontweight='bold')
    axes[1].set_xlabel("HPOTP Shaft Speed (RPM)")
    axes[1].set_ylabel("Pump Discharge Pressure (bar)")
    axes[1].legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
    
    plt.suptitle("Aerothermodynamic Physics Coupling in RS-25 Staged-Combustion Telemetry", fontsize=14, fontweight='bold')
    plt.tight_layout()
    fig.savefig(os.path.join(EDA_DIR, "5_physical_coupling_scatter.png"))
    plt.close()

def main():
    print("=" * 65)
    print("  EXECUTING EXPLORATORY DATA ANALYSIS (EDA) FOR ROCKET TELEMETRY")
    print("=" * 65)
    df = load_data()
    generate_summary_statistics(df)
    plot_correlation_matrix(df)
    plot_bimodal_distributions(df)
    plot_phase_breakdown(df)
    plot_phase_boxplots(df)
    plot_physical_coupling(df)
    print("=" * 65)
    print(f"[SUCCESS] All EDA artifacts successfully generated in:\n  {EDA_DIR}")
    print("=" * 65)

if __name__ == "__main__":
    main()
