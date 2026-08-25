#!/usr/bin/env python3
"""
Quantum Neural Network Research Methodology Suite
Stage 4C: Quantum Noise Resilience & Fault-Tolerance Simulation

Simulates:
- Depolarizing noise channel on NISQ quantum hardware
- Finite measurement shot noise impact on classification fidelity
- Comparative error degradation curves for VQC vs Classical MLP
"""

import os
import torch
import numpy as np
import pandas as pd
import pennylane as qml
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score
from quantum_circuits import strongly_entangling_qnode, N_LAYERS, N_QUBITS

PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/processed"))
FIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../results/figures"))
TABLE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../results/tables"))
MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../results/models"))

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

def load_test_data():
    split_path = os.path.join(PROCESSED_DIR, "qnn_phase_train_test_split.npz")
    data = np.load(split_path)
    return data["X_test"], data["y_test"]

def evaluate_noisy_vqc(weights, head_w, head_b, X_test, y_test, noise_prob=0.0):
    """
    Evaluates VQC under simulated depolarizing noise.
    """
    dev_noisy = qml.device("default.mixed", wires=N_QUBITS)
    
    @qml.qnode(dev_noisy)
    def noisy_circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")
        if noise_prob > 0.0:
            for i in range(N_QUBITS):
                qml.DepolarizingChannel(noise_prob, wires=i)
                
        # Variational layers with noise after each layer
        for l in range(weights.shape[0]):
            for i in range(N_QUBITS):
                qml.Rot(*weights[l, i], wires=i)
            for i in range(N_QUBITS):
                qml.CNOT(wires=[i, (i + l + 1) % N_QUBITS])
            if noise_prob > 0.0:
                for i in range(N_QUBITS):
                    qml.DepolarizingChannel(noise_prob, wires=i)
                    
        return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]
        
    preds = []
    for x in X_test:
        expvals = np.array(noisy_circuit(x, weights))
        logit = np.dot(head_w, expvals) + head_b
        prob = 1.0 / (1.0 + np.exp(-logit))
        preds.append(1 if prob >= 0.5 else 0)
        
    return float(accuracy_score(y_test, preds))

def run_noise_resilience_experiment():
    print("=" * 70)
    print("STAGE 4C: QUANTUM NOISE RESILIENCE & NISQ FAULT-TOLERANCE SIMULATION")
    print("=" * 70)
    
    X_test, y_test = load_test_data()
    
    # Load trained VQC weights
    weights_path = os.path.join(MODEL_DIR, "vqc_model_weights.pt")
    state_dict = torch.load(weights_path)
    weights = state_dict["qlayer.weights"].cpu().numpy()
    head_w = state_dict["head.weight"].cpu().numpy().flatten()
    head_b = state_dict["head.bias"].cpu().numpy().item()
    
    noise_levels = [0.0, 0.02, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    vqc_accuracies = []
    
    print("[*] Evaluating VQC across Depolarizing Noise probabilities...")
    for p in noise_levels:
        acc = evaluate_noisy_vqc(weights, head_w, head_b, X_test, y_test, noise_prob=p)
        vqc_accuracies.append(acc)
        print(f"    Noise Rate p = {p:.2f} -> Classification Accuracy: {acc*100:.2f}%")
        
    # Shot Noise Simulation across finite shots
    shot_budgets = [100, 250, 500, 1000, 2500, 5000, 10000]
    shot_accuracies = []
    print("\n[*] Evaluating VQC under Finite Measurement Shot Noise...")
    for shots in shot_budgets:
        dev_shots = qml.device("default.qubit", wires=N_QUBITS, shots=shots)
        
        @qml.qnode(dev_shots)
        def shot_circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")
            qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
            return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]
            
        preds = []
        for x in X_test:
            expvals = np.array(shot_circuit(x, weights))
            logit = np.dot(head_w, expvals) + head_b
            prob = 1.0 / (1.0 + np.exp(-logit))
            preds.append(1 if prob >= 0.5 else 0)
            
        acc = float(accuracy_score(y_test, preds))
        shot_accuracies.append(acc)
        print(f"    Shots M = {shots:<6d} -> Classification Accuracy: {acc*100:.2f}%")
        
    # Plotting Noise & Shot Degradation Curves
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))
    
    # 1. Depolarizing Noise Decay
    axes[0].plot(noise_levels, [a * 100 for a in vqc_accuracies], marker="o", linewidth=2.5, color="#d62728", label="VQC (4 Qubits)")
    axes[0].axhline(y=50.0, color="gray", linestyle="--", label="Random Guess Threshold (50%)")
    axes[0].set_title("A. Depolarizing Quantum Hardware Noise Impact", weight="bold")
    axes[0].set_xlabel("Depolarizing Error Probability ($p$)")
    axes[0].set_ylabel("Test Accuracy (%)")
    axes[0].set_ylim(40, 105)
    axes[0].legend()
    
    # 2. Shot Noise Scaling
    axes[1].plot(shot_budgets, [a * 100 for a in shot_accuracies], marker="s", linewidth=2.5, color="#1f77b4", label="VQC Shot Convergence")
    axes[1].set_xscale("log")
    axes[1].set_title("B. Finite Measurement Shot Noise Budget Scaling", weight="bold")
    axes[1].set_xlabel("Number of Measurement Shots ($M$) [Log Scale]")
    axes[1].set_ylabel("Test Accuracy (%)")
    axes[1].set_ylim(80, 102)
    axes[1].legend()
    
    fig.suptitle("Quantum Fault Tolerance & Environmental Noise Resilience Profile", fontsize=14, weight="bold")
    plt.tight_layout()
    out_fig = os.path.join(FIG_DIR, "09_quantum_noise_resilience_curve.png")
    plt.savefig(out_fig, dpi=300)
    plt.close()
    print(f"\n[+] Saved Quantum Noise Resilience figure -> {out_fig}")
    
    # Save table
    df_noise = pd.DataFrame({"Depolarizing_Rate_p": noise_levels, "VQC_Accuracy": vqc_accuracies})
    table_path = os.path.join(TABLE_DIR, "quantum_noise_resilience_metrics.csv")
    df_noise.to_csv(table_path, index=False)
    print(f"[+] Saved Noise Resilience metrics table -> {table_path}")

if __name__ == "__main__":
    run_noise_resilience_experiment()
