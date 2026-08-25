#!/usr/bin/env python3
"""
Quantum Neural Network Research Methodology Suite
Stage 3: QNN Model Training, Optimization Dynamics & Empirical Evaluation

Trains:
1. Variational Quantum Classifier (VQC) with Parameter-Shift Rule Gradients
2. Hybrid Quantum-Classical Neural Network (HQNN)
Evaluates:
- Loss/Accuracy convergence curves
- ROC-AUC, PR-AUC, Confusion Matrix, Classification Report
"""

import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, precision_recall_curve,
    confusion_matrix, classification_report
)

from quantum_circuits import VariationalQuantumClassifier, HybridQuantumNeuralNetwork

PROCESSED_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../data/processed"))
FIG_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../results/figures"))
TABLE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../results/tables"))
MODEL_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../results/models"))

os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(TABLE_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')

def load_data():
    """Loads preprocessed quantum phase transition train/test splits."""
    split_path = os.path.join(PROCESSED_DIR, "qnn_phase_train_test_split.npz")
    data = np.load(split_path)
    X_train = torch.tensor(data["X_train"], dtype=torch.float32)
    X_test = torch.tensor(data["X_test"], dtype=torch.float32)
    y_train = torch.tensor(data["y_train"], dtype=torch.float32)
    y_test = torch.tensor(data["y_test"], dtype=torch.float32)
    return X_train, X_test, y_train, y_test

def train_model(model, train_loader, test_loader, epochs=35, lr=0.03, model_name="VQC"):
    """Trains a quantum or hybrid quantum neural network model."""
    print(f"\n[*] Training {model_name} for {epochs} epochs (lr={lr})...")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.BCEWithLogitsLoss()
    
    history = {
        "epoch": [],
        "train_loss": [],
        "train_acc": [],
        "test_loss": [],
        "test_acc": []
    }
    
    for epoch in range(1, epochs + 1):
        # Training loop
        model.train()
        total_loss = 0.0
        correct = 0
        total_samples = 0
        
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).float()
            correct += (preds == batch_y).sum().item()
            total_loss += loss.item() * len(batch_y)
            total_samples += len(batch_y)
            
        scheduler.step()
        train_loss = total_loss / total_samples
        train_acc = correct / total_samples
        
        # Validation loop
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_samples = 0
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                logits = model(batch_x)
                loss = criterion(logits, batch_y)
                probs = torch.sigmoid(logits)
                preds = (probs >= 0.5).float()
                val_correct += (preds == batch_y).sum().item()
                val_loss += loss.item() * len(batch_y)
                val_samples += len(batch_y)
                
        test_loss = val_loss / val_samples
        test_acc = val_correct / val_samples
        
        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)
        
        if epoch % 5 == 0 or epoch == 1:
            print(f"    Epoch {epoch:02d}/{epochs:02d} | Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}% | Test Loss: {test_loss:.4f}, Test Acc: {test_acc*100:.2f}%")
            
    return history

def evaluate_and_predict(model, X_test, y_test):
    """Computes detailed test set predictions and metrics."""
    model.eval()
    with torch.no_grad():
        logits = model(X_test)
        probs = torch.sigmoid(logits).cpu().numpy()
        preds = (probs >= 0.5).astype(int)
        y_true = y_test.cpu().numpy().astype(int)
        
    metrics = {
        "accuracy": float(accuracy_score(y_true, preds)),
        "precision": float(precision_score(y_true, preds, zero_division=0)),
        "recall": float(recall_score(y_true, preds, zero_division=0)),
        "f1_score": float(f1_score(y_true, preds, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs))
    }
    return metrics, probs, preds, y_true

def plot_training_curves(vqc_hist, hqnn_hist):
    """Plots comparative convergence dynamics."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    
    # Loss curves
    axes[0].plot(vqc_hist["epoch"], vqc_hist["train_loss"], label="VQC (Train)", color="#1f77b4", linewidth=2)
    axes[0].plot(vqc_hist["epoch"], vqc_hist["test_loss"], label="VQC (Test)", color="#1f77b4", linestyle="--", linewidth=2)
    axes[0].plot(hqnn_hist["epoch"], hqnn_hist["train_loss"], label="HQNN (Train)", color="#ff7f0e", linewidth=2)
    axes[0].plot(hqnn_hist["epoch"], hqnn_hist["test_loss"], label="HQNN (Test)", color="#ff7f0e", linestyle="--", linewidth=2)
    axes[0].set_title("A. Cross-Entropy Loss Convergence", weight="bold")
    axes[0].set_xlabel("Optimization Epoch")
    axes[0].set_ylabel("Binary Cross-Entropy Loss")
    axes[0].legend()
    
    # Accuracy curves
    axes[1].plot(vqc_hist["epoch"], [a * 100 for a in vqc_hist["train_acc"]], label="VQC (Train)", color="#1f77b4", linewidth=2)
    axes[1].plot(vqc_hist["epoch"], [a * 100 for a in vqc_hist["test_acc"]], label="VQC (Test)", color="#1f77b4", linestyle="--", linewidth=2)
    axes[1].plot(hqnn_hist["epoch"], [a * 100 for a in hqnn_hist["train_acc"]], label="HQNN (Train)", color="#ff7f0e", linewidth=2)
    axes[1].plot(hqnn_hist["epoch"], [a * 100 for a in hqnn_hist["test_acc"]], label="HQNN (Test)", color="#ff7f0e", linestyle="--", linewidth=2)
    axes[1].set_title("B. Classification Accuracy Trajectory", weight="bold")
    axes[1].set_xlabel("Optimization Epoch")
    axes[1].set_ylabel("Accuracy (%)")
    axes[1].legend()
    
    fig.suptitle("Quantum Neural Network Training & Generalization Dynamics", fontsize=14, weight="bold")
    plt.tight_layout()
    out_fig = os.path.join(FIG_DIR, "05_training_loss_and_accuracy_curves.png")
    plt.savefig(out_fig, dpi=300)
    plt.close()
    print(f"[+] Saved Training Curves -> {out_fig}")

def plot_evaluation_diagnostics(vqc_eval, hqnn_eval):
    """Plots ROC curve, Precision-Recall curve, and Confusion Matrix."""
    vqc_metrics, vqc_probs, vqc_preds, y_true = vqc_eval
    hqnn_metrics, hqnn_probs, hqnn_preds, _ = hqnn_eval
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 1. ROC Curves
    fpr_vqc, tpr_vqc, _ = roc_curve(y_true, vqc_probs)
    fpr_hqnn, tpr_hqnn, _ = roc_curve(y_true, hqnn_probs)
    axes[0].plot(fpr_vqc, tpr_vqc, label=f"VQC (AUC = {vqc_metrics['roc_auc']:.3f})", color="#1f77b4", linewidth=2.2)
    axes[0].plot(fpr_hqnn, tpr_hqnn, label=f"HQNN (AUC = {hqnn_metrics['roc_auc']:.3f})", color="#ff7f0e", linewidth=2.2)
    axes[0].plot([0, 1], [0, 1], 'k--', alpha=0.5, label="Random Guess (0.5)")
    axes[0].set_title("A. Receiver Operating Characteristic (ROC)", weight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    
    # 2. Precision-Recall Curves
    p_vqc, r_vqc, _ = precision_recall_curve(y_true, vqc_probs)
    p_hqnn, r_hqnn, _ = precision_recall_curve(y_true, hqnn_probs)
    axes[1].plot(r_vqc, p_vqc, label="VQC", color="#1f77b4", linewidth=2.2)
    axes[1].plot(r_hqnn, p_hqnn, label="HQNN", color="#ff7f0e", linewidth=2.2)
    axes[1].set_title("B. Precision-Recall (PR) Curves", weight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="lower left")
    
    # 3. Normalized Confusion Matrix (HQNN)
    cm = confusion_matrix(y_true, hqnn_preds, normalize="true")
    sns.heatmap(cm, annot=True, fmt=".2%", cmap="Blues", ax=axes[2],
                xticklabels=["Ferro (0)", "Para (1)"], yticklabels=["Ferro (0)", "Para (1)"])
    axes[2].set_title("C. HQNN Normalized Confusion Matrix", weight="bold")
    axes[2].set_xlabel("Predicted Quantum Phase")
    axes[2].set_ylabel("Ground Truth Quantum Phase")
    
    fig.suptitle("Quantum Neural Network Performance Diagnostics & ROC/PR Metrics", fontsize=14, weight="bold")
    plt.tight_layout()
    out_fig = os.path.join(FIG_DIR, "06_roc_pr_confusion_matrices.png")
    plt.savefig(out_fig, dpi=300)
    plt.close()
    print(f"[+] Saved Diagnostic Evaluation plots -> {out_fig}")

def main():
    print("=" * 70)
    print("STAGE 3: QUANTUM NEURAL NETWORK TRAINING & EVALUATION")
    print("=" * 70)
    
    torch.manual_seed(42)
    np.random.seed(42)
    
    X_train, X_test, y_train, y_test = load_data()
    train_dataset = TensorDataset(X_train, y_train)
    test_dataset = TensorDataset(X_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)
    
    # 1. Train Variational Quantum Classifier (VQC)
    vqc_model = VariationalQuantumClassifier(n_qubits=4, n_layers=3)
    vqc_history = train_model(vqc_model, train_loader, test_loader, epochs=30, lr=0.03, model_name="VQC")
    vqc_eval = evaluate_and_predict(vqc_model, X_test, y_test)
    
    # 2. Train Hybrid Quantum Neural Network (HQNN)
    hqnn_model = HybridQuantumNeuralNetwork(n_qubits=4, n_layers=3)
    hqnn_history = train_model(hqnn_model, train_loader, test_loader, epochs=30, lr=0.02, model_name="HQNN")
    hqnn_eval = evaluate_and_predict(hqnn_model, X_test, y_test)
    
    # 3. Save Model Weights
    torch.save(vqc_model.state_dict(), os.path.join(MODEL_DIR, "vqc_model_weights.pt"))
    torch.save(hqnn_model.state_dict(), os.path.join(MODEL_DIR, "hqnn_model_weights.pt"))
    print("[+] Model checkpoints saved successfully.")
    
    # 4. Generate Visualizations
    plot_training_curves(vqc_history, hqnn_history)
    plot_evaluation_diagnostics(vqc_eval, hqnn_eval)
    
    # 5. Export Performance Table
    results_df = pd.DataFrame([
        {"Model": "Variational Quantum Classifier (VQC)", **vqc_eval[0]},
        {"Model": "Hybrid Quantum Neural Network (HQNN)", **hqnn_eval[0]}
    ])
    table_path = os.path.join(TABLE_DIR, "qnn_training_metrics.csv")
    results_df.to_csv(table_path, index=False)
    print(f"[+] Saved metrics table -> {table_path}")
    print("\n" + results_df.to_string(index=False))
    
    print("\n[SUCCESS] Stage 3 Training & Evaluation Completed Successfully!")

if __name__ == "__main__":
    main()
