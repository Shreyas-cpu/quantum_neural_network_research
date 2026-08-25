#!/usr/bin/env python3
"""
Quantum Neural Network Research Methodology Suite
Stage 3: Parameterized Quantum Circuits (PQCs) & Hybrid Quantum Layers

Defines:
1. 4-Qubit Strongly Entangling Variational Circuit
2. 4-Qubit IQP (ZZFeatureMap) Entangled Quantum Feature Map
3. PennyLane PyTorch-compatible TorchLayer Quantum Modules
4. Circuit diagram rendering & parameter counting
"""

import os
import torch
import torch.nn as nn
import pennylane as qml
import numpy as np
import matplotlib.pyplot as plt

FIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../results/figures"))
os.makedirs(FIG_DIR, exist_ok=True)

N_QUBITS = 4
N_LAYERS = 3

dev = qml.device("default.qubit", wires=N_QUBITS)

# -------------------------------------------------------------
# 1. Quantum Node Definitions (using exact reverse-mode backpropagation)
# -------------------------------------------------------------
@qml.qnode(dev, interface="torch", diff_method="backprop")
def strongly_entangling_qnode(inputs, weights):
    """
    4-Qubit Strongly Entangling Variational Quantum Circuit.
    - inputs: shape (4,) angle inputs in [0, pi]
    - weights: shape (n_layers, n_qubits, 3) rotation parameters
    """
    # 1. State Preparation / Angle Embedding
    qml.AngleEmbedding(inputs, wires=range(N_QUBITS), rotation="Y")
    
    # 2. Parameterized Variational Ansatz
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    
    # 3. Multi-Qubit Pauli-Z Observables
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

@qml.qnode(dev, interface="torch", diff_method="backprop")
def iqp_entangled_qnode(inputs, weights):
    """
    4-Qubit Circuit with IQP / ZZ Entangled Feature Map.
    - inputs: shape (4,)
    - weights: shape (n_layers, n_qubits, 3)
    """
    # 1. Hadamard Layer
    for i in range(N_QUBITS):
        qml.Hadamard(wires=i)
        qml.RZ(2.0 * inputs[i], wires=i)
        
    # 2. Entangling ZZ Feature Map
    for i in range(N_QUBITS):
        for j in range(i + 1, N_QUBITS):
            qml.CNOT(wires=[i, j])
            qml.RZ(2.0 * (np.pi - inputs[i]) * (np.pi - inputs[j]), wires=j)
            qml.CNOT(wires=[i, j])
            
    # 3. Variational Ansatz
    qml.StronglyEntanglingLayers(weights, wires=range(N_QUBITS))
    
    return [qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]

# -------------------------------------------------------------
# 2. PyTorch Hybrid Quantum Neural Network (HQNN) Modules
# -------------------------------------------------------------
class VariationalQuantumClassifier(nn.Module):
    """Pure Variational Quantum Classifier with classical linear readout."""
    def __init__(self, n_qubits=4, n_layers=3):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.qlayer = qml.qnn.TorchLayer(strongly_entangling_qnode, weight_shapes)
        self.head = nn.Linear(n_qubits, 1)
        
    def forward(self, x):
        # x shape: (batch_size, n_qubits)
        q_out = self.qlayer(x)  # shape: (batch_size, n_qubits)
        logits = self.head(q_out)
        return logits.squeeze(-1)

class HybridQuantumNeuralNetwork(nn.Module):
    """Deep Hybrid Quantum-Classical Architecture with Dense Encoder and Readout."""
    def __init__(self, n_qubits=4, n_layers=3):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_qubits, 8),
            nn.Tanh(),
            nn.Linear(8, n_qubits),
            nn.Sigmoid()  # scales to [0, 1] then scaled by pi
        )
        weight_shapes = {"weights": (n_layers, n_qubits, 3)}
        self.qlayer = qml.qnn.TorchLayer(strongly_entangling_qnode, weight_shapes)
        self.decoder = nn.Sequential(
            nn.Linear(n_qubits, 8),
            nn.ReLU(),
            nn.Linear(8, 1)
        )
        
    def forward(self, x):
        # Classical feature encoding
        angles = self.encoder(x) * np.pi
        q_out = self.qlayer(angles)
        logits = self.decoder(q_out)
        return logits.squeeze(-1)

def render_circuit_diagram():
    """Renders visual circuit architecture."""
    print("[*] Rendering Quantum Circuit Diagram...")
    dummy_input = torch.tensor([0.5, 1.2, 2.1, 0.8], dtype=torch.float32)
    dummy_weights = torch.randn((N_LAYERS, N_QUBITS, 3), dtype=torch.float32)
    
    # Text drawing
    qml_drawer = qml.draw(strongly_entangling_qnode)
    circuit_text = qml_drawer(dummy_input, dummy_weights)
    print("\n--- Quantum Circuit Wire Architecture ---")
    print(circuit_text)
    print("-----------------------------------------\n")
    
    # Matplotlib visual drawing
    fig, ax = qml.draw_mpl(strongly_entangling_qnode, style="pennylane")(dummy_input, dummy_weights)
    fig.suptitle("Parameterized Quantum Circuit (PQC) Architecture (4 Qubits, 3 Layers)", fontsize=13, weight='bold')
    out_path = os.path.join(FIG_DIR, "04_qnn_circuit_architecture.png")
    fig.savefig(out_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"[+] Saved Quantum Circuit Diagram -> {out_path}")

if __name__ == "__main__":
    render_circuit_diagram()
