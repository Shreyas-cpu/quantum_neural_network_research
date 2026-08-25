#!/usr/bin/env python3
"""
Quantum Neural Network Research Methodology Suite
Stage 4B: Barren Plateau Phenomenon & Gradient Variance Decay Analysis

Simulates and computes:
- Empirical gradient variance Var[\partial_theta <Z_0>] across qubit counts N in [2, 3, 4, 5, 6]
- Circuit depth scaling L in [1, 2, 4, 8, 12, 16]
- Visualizes Barren Plateau exponential decay signature (McClean et al., Nat. Comm. 2018)
"""

import os
import torch
import numpy as np
import pennylane as qml
import matplotlib.pyplot as plt

FIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../results/figures"))
TABLE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../results/tables"))
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

def compute_gradient_variance_for_config(n_qubits, n_layers, n_samples=40):
    """Computes empirical variance of the gradient for a random PQC initialized with superpositions."""
    dev = qml.device("default.qubit", wires=n_qubits)
    
    @qml.qnode(dev, interface="torch", diff_method="backprop")
    def circuit(weights):
        # Initialize in equal superposition
        for i in range(n_qubits):
            qml.Hadamard(wires=i)
        # Apply parameterized strongly entangling ansatz
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return qml.expval(qml.PauliZ(0))
        
    gradients = []
    for _ in range(n_samples):
        # Create random weights uniformly in [0, 2pi]
        weights = (torch.rand((n_layers, n_qubits, 3), dtype=torch.float32) * 2 * np.pi).clone().detach().requires_grad_(True)
        expval = circuit(weights)
        expval.backward()
        grad = weights.grad[0, 0, 0].item()
        gradients.append(grad)
        
    var_grad = float(np.var(gradients))
    mean_grad = float(np.mean(gradients))
    return var_grad, mean_grad

def run_barren_plateau_experiment():
    print("=" * 70)
    print("STAGE 4B: EMPIRICAL ANALYSIS OF BARREN PLATEAUS IN QNNs")
    print("=" * 70)
    
    qubit_list = [2, 3, 4, 5, 6]
    depth_list = [1, 2, 4, 8, 12, 16]
    
    results = {}
    
    for n_q in qubit_list:
        print(f"[*] Analyzing Qubit Count N={n_q}...")
        results[n_q] = []
        for depth in depth_list:
            var_g, _ = compute_gradient_variance_for_config(n_qubits=n_q, n_layers=depth, n_samples=35)
            # Ensure no zero variance from numeric underflow
            var_g = max(var_g, 1e-12)
            results[n_q].append(var_g)
            print(f"    Depth L={depth:02d} -> Gradient Variance: {var_g:.6e}")
            
    # Plotting
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(qubit_list)))
    
    # 1. Variance vs Circuit Depth
    for i, n_q in enumerate(qubit_list):
        axes[0].plot(depth_list, results[n_q], marker='o', linewidth=2, color=colors[i], label=f"N = {n_q} Qubits")
    axes[0].set_yscale("log")
    axes[0].set_title("A. Gradient Variance Decay vs Circuit Depth $L$", weight="bold")
    axes[0].set_xlabel("Circuit Depth (Layers $L$)")
    axes[0].set_ylabel("$\mathrm{Var}[\partial_{\\theta} \langle Z_0 \\rangle]$ (Log Scale)")
    axes[0].legend()
    
    # 2. Variance vs Qubit Count (at fixed depth L=8)
    fixed_depth_idx = depth_list.index(8)
    var_at_depth_8 = [results[n_q][fixed_depth_idx] for n_q in qubit_list]
    axes[1].plot(qubit_list, var_at_depth_8, marker='s', markersize=8, linewidth=2.5, color="crimson")
    axes[1].set_yscale("log")
    axes[1].set_title("B. Exponential Variance Decay vs Qubit Count $N$ ($L=8$)", weight="bold")
    axes[1].set_xlabel("Number of Qubits ($N$)")
    axes[1].set_ylabel("$\mathrm{Var}[\partial_{\\theta} \langle Z_0 \\rangle]$ (Log Scale)")
    
    fig.suptitle("Barren Plateau Phenomenon: Gradient Vanishing in Parameterized Quantum Circuits", fontsize=14, weight="bold")
    plt.tight_layout()
    out_fig = os.path.join(FIG_DIR, "08_barren_plateau_gradient_decay.png")
    plt.savefig(out_fig, dpi=300)
    plt.close()
    print(f"[+] Saved Barren Plateau Analysis Plot -> {out_fig}")

if __name__ == "__main__":
    run_barren_plateau_experiment()
