# Quantum Neural Network (QNN) Research Suite

An empirical research methodology and experimental investigation suite for **Quantum Neural Networks (QNNs)**, **Parameterized Quantum Circuits (PQCs)**, **Variational Quantum Classifiers (VQCs)**, and **Hybrid Quantum-Classical Neural Networks (HQNNs)** using PennyLane and PyTorch.

---

## 🔬 Key Features & Research Highlights

- **Physical Quantum State Classification:** Exact Hamiltonian diagonalization of the 1D Transverse-Field Ising Model (TFIM) across quantum phase transitions ($h_c/J = 1.0$).
- **Parameterized Quantum Architectures:** 4-qubit Strongly Entangling Variational Circuits integrated with PyTorch automatic differentiation.
- **Empirical Benchmarking:** Extensive performance comparisons between classical algorithms (Logistic Regression, SVM-RBF, Random Forest, GBDT, Classical MLP) and quantum models (VQC, HQNN).
- **Barren Plateau Phenomenon:** Empirical validation demonstrating exponential gradient variance vanishing ($\text{Var}[\partial_\theta \mathcal{C}] \propto 2^{-N}$) across qubit scaling and circuit depth.
- **Noise Resilience & Shot Scaling:** Depolarizing noise channel simulations and measurement shot budget analysis.

---

## 📂 Project Structure

```
├── data/
│   ├── raw/                 # Raw datasets (TFIM phase transition, biomedical QML benchmarks)
│   └── processed/           # Train/test splits and standardized features
├── notebooks/
│   └── Interactive_QNN_Research_Walkthrough.ipynb  # Interactive analysis walkthrough
├── results/
│   ├── figures/             # High-resolution publication plots (loss curves, ROC, Barren plateaus)
│   ├── models/              # Serialized PyTorch/PennyLane model weights
│   └── tables/              # Benchmark tables and CSV summaries
├── src/
│   ├── dataset_downloader.py              # Generates physical TFIM datasets and benchmarks
│   ├── eda_analyzer.py                    # Statistical profiling, PCA/t-SNE manifold projections
│   ├── quantum_circuits.py                # Parameterized Quantum Circuit ansatzes & PyTorch layers
│   ├── qnn_trainer.py                     # VQC and Hybrid QNN training pipelines
│   ├── comparative_benchmarks.py          # Classical vs quantum benchmarking
│   ├── expressibility_barren_plateaus.py  # Gradient variance scaling experiments
│   ├── noise_resilience_analysis.py       # Quantum depolarizing noise and shot budget evaluation
│   └── generate_notebook.py               # Programmatic generation of interactive walkthrough
├── RESEARCH_METHODOLOGY_REPORT.md         # Comprehensive formal academic research report
├── run_all.sh                             # Full pipeline execution script
└── .gitignore
```

---

## 🚀 Getting Started

### 1. Prerequisites & Virtual Environment

```bash
# Clone the repository
git clone <REPO_URL>
cd quantum_neural_network_research

# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install torch pennylane numpy scipy matplotlib seaborn scikit-learn pandas jupyter
```

### 2. Running the Full Experimental Pipeline

Execute all research pipeline stages end-to-end:

```bash
chmod +x run_all.sh
./run_all.sh
```

---

## 📖 Methodology & Full Report

For in-depth mathematical formulations, circuit diagrams, and experimental findings, see [RESEARCH_METHODOLOGY_REPORT.md](RESEARCH_METHODOLOGY_REPORT.md).
