#!/bin/bash
# ==============================================================================
# Master Automated Research Methodology Pipeline for Quantum Neural Networks
# ==============================================================================
set -e

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

echo "======================================================================"
echo "  QUANTUM NEURAL NETWORK (QNN) EMPIRICAL RESEARCH METHODOLOGY SUITE   "
echo "======================================================================"

# 1. Activate virtual environment
source .venv/bin/activate

# 2. Stage 1: Dataset Acquisition & Generation
echo -e "\n[+] RUNNING STAGE 1: Dataset Acquisition & Quantum State Generation..."
python3 src/dataset_downloader.py

# 3. Stage 2: Exploratory Data Analysis & Statistical Profiling
echo -e "\n[+] RUNNING STAGE 2: Comprehensive Exploratory Data Analysis (EDA)..."
python3 src/eda_analyzer.py

# 4. Stage 3: Quantum Circuits & Model Training
echo -e "\n[+] RUNNING STAGE 3: Quantum Circuit Architectures & QNN Model Training..."
python3 src/quantum_circuits.py
python3 src/qnn_trainer.py

# 5. Stage 4: Advanced Operations (Benchmarks, Barren Plateaus, Noise)
echo -e "\n[+] RUNNING STAGE 4A: Comparative Classical vs Quantum Benchmarking..."
python3 src/comparative_benchmarks.py

echo -e "\n[+] RUNNING STAGE 4B: Barren Plateau Phenomenon & Gradient Variance Decay..."
python3 src/expressibility_barren_plateaus.py

echo -e "\n[+] RUNNING STAGE 4C: Quantum Noise Resilience & Shot Budget Simulation..."
python3 src/noise_resilience_analysis.py

echo -e "\n[+] GENERATING INTERACTIVE WALKTHROUGH NOTEBOOK..."
python3 src/generate_notebook.py

echo -e "\n======================================================================"
echo "  ALL EXPERIMENTS AND METHODOLOGY STAGES COMPLETED SUCCESSFULLY!       "
echo "  Artifacts, Figures, Models, and Tables available in results/ and data/"
echo "======================================================================"
