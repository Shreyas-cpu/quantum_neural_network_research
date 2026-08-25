#!/usr/bin/env python3
"""
Quantum Neural Network Research Methodology Suite
Stage 2: Comprehensive Exploratory Data Analysis (EDA) & Statistical Manifold Profiling

Analyzes:
1. Descriptive statistical distributions (skewness, kurtosis, IQR)
2. Quantum physical signatures & phase transition critical behavior
3. Multidimensional correlation networks & collinearity
4. PCA and t-SNE Quantum State Manifold embeddings
5. Generates standardized train/test splits for QNN training
"""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.model_selection import train_test_split

RAW_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/raw"))
PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/processed"))
FIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../results/figures"))
TABLE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../results/tables"))

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(PROCESSED_DIR, exist_ok=True)

# Set high-grade publication plotting style
plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'sans-serif',
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 14,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'figure.autolayout': True
})

def perform_statistical_profiling(df, dataset_name):
    """Calculates comprehensive summary statistics including skewness & kurtosis."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    stats_dict = {}
    
    for col in numeric_cols:
        series = df[col].dropna()
        stats_dict[col] = {
            "mean": float(np.mean(series)),
            "std": float(np.std(series)),
            "median": float(np.median(series)),
            "iqr": float(stats.iqr(series)),
            "min": float(np.min(series)),
            "max": float(np.max(series)),
            "skewness": float(stats.skew(series)),
            "kurtosis": float(stats.kurtosis(series)),
            "shapiro_p_value": float(stats.shapiro(series[:500])[1]) if len(series) >= 3 else 0.0
        }
        
    summary_df = pd.DataFrame(stats_dict).T
    out_table = os.path.join(TABLE_DIR, f"{dataset_name}_summary_stats.csv")
    summary_df.to_csv(out_table)
    print(f"[+] Saved summary statistics -> {out_table}")
    return stats_dict

def plot_quantum_phase_transition_analysis(df):
    """Plots the physical signatures of the quantum phase transition."""
    print("[*] Generating Quantum Critical Behavior & Phase Transition Visualizations...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Order Parameter <sigma_z> vs h/J
    ax = axes[0, 0]
    ax.scatter(df["transverse_field_h"], df["longitudinal_mag_abs"], 
               c=df["quantum_phase_label"], cmap="coolwarm", alpha=0.8, edgecolors="none", s=25)
    ax.axvline(x=1.0, color="crimson", linestyle="--", linewidth=1.8, label="Critical Point $h_c/J = 1.0$")
    ax.set_title("A. Longitudinal Magnetization (Order Parameter $|\langle \sigma^z \\rangle|$)")
    ax.set_xlabel("Transverse Magnetic Field ($h/J$)")
    ax.set_ylabel("$|\langle \sigma^z \\rangle|$")
    ax.legend(loc="upper right")
    
    # 2. Entanglement Entropy S(rho_A) vs h/J
    ax = axes[0, 1]
    ax.scatter(df["transverse_field_h"], df["entanglement_entropy"], 
               c=df["quantum_phase_label"], cmap="viridis", alpha=0.8, edgecolors="none", s=25)
    ax.axvline(x=1.0, color="crimson", linestyle="--", linewidth=1.8, label="Critical Point $h_c/J = 1.0$")
    ax.set_title("B. Bipartite Entanglement Entropy ($S_{vN}$)")
    ax.set_xlabel("Transverse Magnetic Field ($h/J$)")
    ax.set_ylabel("Entanglement Entropy (bits)")
    ax.legend(loc="upper left")
    
    # 3. Energy Gap Delta = E1 - E0 vs h/J
    ax = axes[1, 0]
    ax.plot(df["transverse_field_h"], df["energy_gap"], color="darkmagenta", linewidth=2.0)
    ax.axvline(x=1.0, color="crimson", linestyle="--", linewidth=1.8, label="Spectral Gap Minimum")
    ax.set_title("C. Energy Gap $\Delta E = E_1 - E_0$ (Spectral Closing)")
    ax.set_xlabel("Transverse Magnetic Field ($h/J$)")
    ax.set_ylabel("$\Delta E$ (Gap)")
    ax.legend(loc="upper right")
    
    # 4. Spin Correlations C1 vs C2
    ax = axes[1, 1]
    scatter = ax.scatter(df["nearest_neighbor_corr_c1"], df["next_nearest_corr_c2"], 
                         c=df["transverse_field_h"], cmap="plasma", alpha=0.85, s=30)
    cbar = plt.colorbar(scatter, ax=ax)
    cbar.set_label("Transverse Field $h/J$")
    ax.set_title("D. Nearest vs Next-Nearest Neighbor Spin Correlations")
    ax.set_xlabel("$\langle \sigma_i^z \sigma_{i+1}^z \\rangle$ (Nearest)")
    ax.set_ylabel("$\langle \sigma_i^z \sigma_{i+2}^z \\rangle$ (Next-Nearest)")
    
    fig.suptitle("Quantum Phase Transition & Physical Signatures in Transverse-Field Ising Model", fontsize=15, weight='bold')
    plt.tight_layout()
    out_fig = os.path.join(FIG_DIR, "02_quantum_order_parameter_phase_transition.png")
    plt.savefig(out_fig)
    plt.close()
    print(f"[+] Saved Quantum Phase Transition figure -> {out_fig}")

def plot_correlation_and_distributions(df):
    """Plots correlation heatmap and key distribution density plots."""
    print("[*] Generating Multidimensional Correlation Heatmap & Distributions...")
    
    feature_cols = [
        "transverse_field_h", "ground_state_energy", "energy_gap",
        "longitudinal_mag_abs", "transverse_mag_x", "nearest_neighbor_corr_c1",
        "next_nearest_corr_c2", "entanglement_entropy", "all_spin_up_probability"
    ]
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # Pearson Correlation Matrix
    corr = df[feature_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1,
                linewidths=0.5, ax=axes[0], cbar_kws={"shrink": 0.8})
    axes[0].set_title("A. Feature Correlation Matrix (Pearson $r$)", weight='bold')
    
    # Feature Distributions by Quantum Phase
    ax = axes[1]
    for feat in ["longitudinal_mag_abs", "entanglement_entropy", "nearest_neighbor_corr_c1", "transverse_mag_x"]:
        sns.kdeplot(data=df, x=feat, hue="quantum_phase_name", common_norm=False, fill=True, alpha=0.3, ax=ax)
    ax.set_title("B. Density Distributions Across Quantum Phases", weight='bold')
    ax.set_xlabel("Normalized Feature Magnitude")
    ax.set_ylabel("Probability Density")
    
    fig.suptitle("Statistical Properties & Feature Interaction Landscape", fontsize=15, weight='bold')
    plt.tight_layout()
    out_fig = os.path.join(FIG_DIR, "01_dataset_distribution_and_correlations.png")
    plt.savefig(out_fig)
    plt.close()
    print(f"[+] Saved Correlation & Distribution figure -> {out_fig}")

def plot_pca_tsne_manifold(df):
    """Computes PCA and t-SNE projections of the quantum state space."""
    print("[*] Performing Quantum Manifold Dimensionality Reduction (PCA & t-SNE)...")
    
    features = [
        "longitudinal_mag_abs", "transverse_mag_x", "nearest_neighbor_corr_c1",
        "next_nearest_corr_c2", "entanglement_entropy", "all_spin_up_probability", "energy_gap"
    ]
    X = df[features].values
    y = df["quantum_phase_label"].values
    
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # PCA
    pca = PCA(n_components=3)
    X_pca = pca.fit_transform(X_scaled)
    var_exp = pca.explained_variance_ratio_
    
    # t-SNE
    tsne = TSNE(n_components=2, perplexity=30, random_state=42, n_iter_without_progress=300)
    X_tsne = tsne.fit_transform(X_scaled)
    
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    # PCA 2D Projection
    scatter1 = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], c=y, cmap="coolwarm", s=35, alpha=0.85, edgecolors="k", linewidth=0.3)
    axes[0].set_title(f"A. PCA 2D Quantum Manifold (PC1: {var_exp[0]*100:.1f}%, PC2: {var_exp[1]*100:.1f}%)", weight='bold')
    axes[0].set_xlabel("Principal Component 1")
    axes[0].set_ylabel("Principal Component 2")
    axes[0].grid(True, linestyle=":", alpha=0.6)
    
    # t-SNE 2D Projection
    scatter2 = axes[1].scatter(X_tsne[:, 0], X_tsne[:, 1], c=y, cmap="coolwarm", s=35, alpha=0.85, edgecolors="k", linewidth=0.3)
    axes[1].set_title("B. t-SNE Non-Linear Quantum Manifold Embedding", weight='bold')
    axes[1].set_xlabel("t-SNE Dimension 1")
    axes[1].set_ylabel("t-SNE Dimension 2")
    axes[1].grid(True, linestyle=":", alpha=0.6)
    
    cbar = fig.colorbar(scatter1, ax=axes, orientation="vertical", shrink=0.8, aspect=20)
    cbar.set_ticks([0, 1])
    cbar.set_ticklabels(["Ferromagnetic (0)", "Paramagnetic (1)"])
    
    fig.suptitle("Quantum State Space Manifold Geometry & Phase Separability", fontsize=15, weight='bold')
    plt.tight_layout()
    out_fig = os.path.join(FIG_DIR, "03_pca_tsne_quantum_manifold.png")
    plt.savefig(out_fig)
    plt.close()
    print(f"[+] Saved PCA & t-SNE Quantum Manifold figure -> {out_fig}")

def prepare_and_export_qnn_splits(df):
    """
    Standardizes and scales 4 quantum features into [0, pi] for Angle Embedding
    and exports train/test splits for Pennylane QNN training.
    """
    print("[*] Preparing 4-Qubit Quantum State Angle Encoded Splits...")
    # Select 4 most informative physical features for 4-qubit circuit encoding
    features = ["longitudinal_mag_abs", "transverse_mag_x", "nearest_neighbor_corr_c1", "entanglement_entropy"]
    X = df[features].values
    y = df["quantum_phase_label"].values
    
    # Scale features to [0, pi] so they directly map to Pauli rotation angles (RX, RY, RZ)
    angle_scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_angles = angle_scaler.fit_transform(X)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X_angles, y, test_size=0.25, random_state=42, stratify=y
    )
    
    split_path = os.path.join(PROCESSED_DIR, "qnn_phase_train_test_split.npz")
    np.savez(
        split_path,
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        feature_names=features
    )
    print(f"[+] Exported QNN processed train/test split -> {split_path}")
    print(f"    Train shape: {X_train.shape}, Test shape: {X_test.shape}")
    
    # Also prepare biomedical cancer 4-qubit PCA split for cross-domain validation
    cancer_raw = pd.read_csv(os.path.join(RAW_DIR, "quantum_breast_cancer_qml.csv"))
    X_cancer = cancer_raw.drop(columns=["diagnosis_target", "diagnosis_label"]).values
    y_cancer = cancer_raw["diagnosis_target"].values
    
    # Reduce 30 features to 4 principal components, then scale to [0, pi]
    pca_4 = PCA(n_components=4)
    X_cancer_pca = pca_4.fit_transform(StandardScaler().fit_transform(X_cancer))
    X_cancer_angles = MinMaxScaler(feature_range=(0, np.pi)).fit_transform(X_cancer_pca)
    
    Xc_train, Xc_test, yc_train, yc_test = train_test_split(
        X_cancer_angles, y_cancer, test_size=0.25, random_state=42, stratify=y_cancer
    )
    
    cancer_split_path = os.path.join(PROCESSED_DIR, "qnn_cancer_quantum_encoded.npz")
    np.savez(
        cancer_split_path,
        X_train=Xc_train,
        X_test=Xc_test,
        y_train=yc_train,
        y_test=yc_test,
        explained_variance_ratio=pca_4.explained_variance_ratio_
    )
    print(f"[+] Exported QML Cancer processed split -> {cancer_split_path}")

def main():
    print("=" * 70)
    print("STAGE 2: COMPREHENSIVE EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 70)
    
    df_ising = pd.read_csv(os.path.join(RAW_DIR, "quantum_phase_transition_ising.csv"))
    print(f"[*] Loaded Quantum Phase Transition dataset with {len(df_ising)} rows, {df_ising.shape[1]} columns.")
    
    # 1. Statistical Profiling
    stats_dict = perform_statistical_profiling(df_ising, "quantum_phase_transition")
    
    # 2. Physics & Phase Transition Signatures
    plot_quantum_phase_transition_analysis(df_ising)
    
    # 3. Correlation & Distribution Heatmaps
    plot_correlation_and_distributions(df_ising)
    
    # 4. Manifold PCA & t-SNE
    plot_pca_tsne_manifold(df_ising)
    
    # 5. Export QNN Preprocessed Splits
    prepare_and_export_qnn_splits(df_ising)
    
    # Save overall summary stats json
    summary_path = os.path.join(TABLE_DIR, "eda_summary_statistics.json")
    with open(summary_path, "w") as f:
        json.dump(stats_dict, f, indent=4)
    print(f"[+] Saved summary json -> {summary_path}")
    
    print("\n[SUCCESS] Stage 2 EDA Completed Successfully!")

if __name__ == "__main__":
    main()
