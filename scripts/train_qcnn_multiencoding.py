#!/usr/bin/env python3
"""
QCNN Training Script with Multiple Encodings - Parallel GPU Execution
======================================================================

Features:
- 5 encoding strategies: Amplitude, QPIE, Angle, Fourier, No-encoding
- Gradient aggregation for faster training
- Multiple image resolutions: 8x8, 16x16, 64x64
- Skip 28x28 for Angle encoding as requested
- Parallel job submission across 2 GPUs (80 workers available)
- CometML experiment tracking (API key from environment)
- BCE loss function
- ROC curve and confusion matrix on test set
- Based on Task2 notebook implementation

Author: Geneva 2025 QML Hackathon - Team 1
Date: October 18, 2025
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score, precision_recall_fscore_support
import seaborn as sns
from tqdm import tqdm
import argparse
import json
from datetime import datetime
import multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import warnings
warnings.filterwarnings('ignore')

# Qiskit imports
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import Parameter
from qiskit.quantum_info import Statevector
from qiskit_aer import AerSimulator

# CometML
try:
    from comet_ml import Experiment
    COMET_AVAILABLE = True
except ImportError:
    COMET_AVAILABLE = False
    print("⚠️ CometML not available, will skip experiment tracking")

# Add path to QCNN inference module
sys.path.append('./Challenge 1 - Additional Files/QCNN_inference_pyc.zip')
try:
    from QCNN_inference import qcnn_circuit, compute_out
    QCNN_MODULE_AVAILABLE = True
    print("✅ Using precompiled QCNN_inference module")
except ImportError:
    QCNN_MODULE_AVAILABLE = False
    print("⚠️ QCNN_inference module not available, will implement from scratch")


# ============================================================================
# DATA LOADING FROM /scratch
# ============================================================================

def load_breastmnist_from_scratch(resolution=28):
    """Load BreastMNIST data from /scratch directory."""
    
    resolution_map = {
        8: '/scratch/breastmnist.npz',  # Original is 28x28, we'll resize
        16: '/scratch/breastmnist.npz',
        28: '/scratch/breastmnist.npz',
        64: '/scratch/breastmnist_64.npz',
        128: '/scratch/breastmnist_128.npz',
        224: '/scratch/breastmnist_224.npz'
    }
    
    filepath = resolution_map.get(resolution, '/scratch/breastmnist.npz')
    
    print(f"📂 Loading data from {filepath}")
    data = np.load(filepath)
    
    # Extract data
    x_train = data['train_images']
    y_train = data['train_labels'].flatten()
    x_test = data['test_images']
    y_test = data['test_labels'].flatten()
    
    # Resize if needed
    if resolution in [8, 16] and x_train.shape[1] != resolution:
        from skimage.transform import resize
        print(f"🔄 Resizing images to {resolution}x{resolution}")
        x_train = np.array([resize(img, (resolution, resolution), anti_aliasing=True) 
                           for img in x_train])
        x_test = np.array([resize(img, (resolution, resolution), anti_aliasing=True) 
                          for img in x_test])
    
    # Normalize to [0, 1]
    x_train = x_train.astype(np.float32)
    x_test = x_test.astype(np.float32)
    
    if x_train.max() > 1.0:
        x_train = x_train / 255.0
        x_test = x_test / 255.0
    
    print(f"✅ Loaded: Train {x_train.shape}, Test {x_test.shape}")
    print(f"   Classes: {np.unique(y_train)} (counts: {np.bincount(y_train)})")
    
    return x_train, y_train, x_test, y_test


# ============================================================================
# ENCODING STRATEGIES
# ============================================================================

def amplitude_embedding(qc, features, num_qubits, pad_with=0.5):
    """Amplitude embedding - encodes features as quantum state amplitudes."""
    feat = np.asarray(features, dtype=np.float64).flatten()
    dim = 2 ** num_qubits
    
    if len(feat) < dim:
        feat = np.concatenate([feat, np.full(dim - len(feat), pad_with)])
    elif len(feat) > dim:
        feat = feat[:dim]
    
    # Normalize
    norm = np.linalg.norm(feat) + 1e-10
    feat = feat / norm
    
    # Initialize state
    qc.initialize(feat, list(range(num_qubits)))
    qc.barrier()


def angle_embedding(qc, features, num_qubits):
    """Angle embedding - encodes features as rotation angles."""
    feat = np.asarray(features, dtype=np.float64).flatten()
    
    # Use first num_qubits features
    for i in range(min(num_qubits, len(feat))):
        qc.ry(feat[i] * np.pi, i)
    
    qc.barrier()


def fourier_embedding(qc, features, num_qubits, num_frequencies=3):
    """Fourier embedding - encodes features with multiple frequencies."""
    feat = np.asarray(features, dtype=np.float64).flatten()
    
    # Apply multiple frequency components
    for freq in range(1, num_frequencies + 1):
        for i in range(min(num_qubits, len(feat))):
            angle = feat[i] * np.pi * freq
            qc.ry(angle, i)
            if i < num_qubits - 1:
                qc.cx(i, i + 1)
    
    qc.barrier()


def qpie_embedding(qc, features, num_qubits):
    """QPIE (Quantum Probability Image Encoding) - position + intensity encoding."""
    feat = np.asarray(features, dtype=np.float64).flatten()
    
    # Position encoding (Hadamard for superposition)
    for i in range(num_qubits):
        qc.h(i)
    
    # Intensity encoding (controlled rotations)
    for i in range(min(num_qubits, len(feat))):
        intensity = feat[i] * np.pi / 2
        qc.ry(intensity, i)
        if i < num_qubits - 1:
            qc.cz(i, i + 1)
    
    qc.barrier()


def no_encoding(qc, features, num_qubits):
    """No encoding - direct mapping of pixel values to computational basis."""
    feat = np.asarray(features, dtype=np.float64).flatten()
    
    # Simple direct initialization (closest to "no encoding")
    for i in range(min(num_qubits, len(feat))):
        if feat[i] > 0.5:  # Threshold-based initialization
            qc.x(i)
    
    qc.barrier()


# ============================================================================
# QCNN CIRCUIT LAYERS (from Task2 notebook)
# ============================================================================

def conv_layer(qc, params, qubits):
    """Apply convolutional layer with 2-qubit gates."""
    param_idx = 0
    
    for i in range(0, len(qubits) - 1, 2):
        q0, q1 = qubits[i], qubits[i + 1]
        
        # U3-like gate on each qubit
        qc.ry(params[param_idx], q0)
        qc.rz(params[param_idx + 1], q0)
        param_idx += 2
        
        qc.ry(params[param_idx], q1)
        qc.rz(params[param_idx + 1], q1)
        param_idx += 2
        
        # Entangling gate
        qc.cx(q0, q1)
        
        # Another round of rotations
        qc.ry(params[param_idx], q0)
        qc.rz(params[param_idx + 1], q0)
        param_idx += 2
        
        qc.ry(params[param_idx], q1)
        qc.rz(params[param_idx + 1], q1)
        param_idx += 2
    
    return param_idx


def pooling_layer(qc, qubits):
    """Apply pooling by measuring and discarding alternate qubits."""
    # In actual implementation, we just keep track of which qubits are "active"
    # For QCNN, pooling is implicit in the next conv layer operating on subset
    pooled_qubits = qubits[::2]  # Keep every other qubit
    return pooled_qubits


def build_qcnn_circuit(features, params, encoding_type='amplitude', num_qubits=6):
    """Build complete QCNN circuit with specified encoding."""
    qc = QuantumCircuit(num_qubits, 1)  # 1 classical bit for measurement
    
    # 1. Encoding
    if encoding_type == 'amplitude':
        amplitude_embedding(qc, features, num_qubits)
    elif encoding_type == 'angle':
        angle_embedding(qc, features, num_qubits)
    elif encoding_type == 'fourier':
        fourier_embedding(qc, features, num_qubits)
    elif encoding_type == 'qpie':
        qpie_embedding(qc, features, num_qubits)
    elif encoding_type == 'no_encoding':
        no_encoding(qc, features, num_qubits)
    else:
        raise ValueError(f"Unknown encoding type: {encoding_type}")
    
    # 2. Convolutional layers with pooling
    active_qubits = list(range(num_qubits))
    param_idx = 0
    
    # Layer 1: 6 qubits -> 3 qubits
    n_params_conv1 = 8 * (len(active_qubits) // 2)  # 8 params per qubit pair
    if param_idx + n_params_conv1 <= len(params):
        conv_layer(qc, params[param_idx:param_idx + n_params_conv1], active_qubits)
        param_idx += n_params_conv1
    active_qubits = pooling_layer(qc, active_qubits)
    
    # Layer 2: 3 qubits -> 2 qubits (but only 1 pair, so we work with first 2)
    active_qubits = active_qubits[:2] if len(active_qubits) > 2 else active_qubits
    n_params_conv2 = 8
    if param_idx + n_params_conv2 <= len(params):
        conv_layer(qc, params[param_idx:param_idx + n_params_conv2], active_qubits)
        param_idx += n_params_conv2
    
    # 3. Dense layer (final classification on qubit 0)
    if param_idx + 3 <= len(params):
        qc.ry(params[param_idx], 0)
        qc.rz(params[param_idx + 1], 0)
        qc.ry(params[param_idx + 2], 0)
    
    # 4. Measurement
    qc.measure(0, 0)
    
    return qc


# ============================================================================
# TRAINING UTILITIES
# ============================================================================

def compute_qcnn_output(circuit, shots=1024):
    """Execute circuit and return probability of measuring |1⟩."""
    simulator = AerSimulator()
    compiled_circuit = transpile(circuit, simulator)
    result = simulator.run(compiled_circuit, shots=shots).result()
    counts = result.get_counts()
    
    prob_1 = counts.get('1', 0) / shots
    return prob_1


def compute_gradient_parameter_shift(features, params, param_idx, encoding_type, num_qubits=6, shots=1024, shift=np.pi/2):
    """Compute gradient using parameter shift rule."""
    # Forward shift
    params_plus = params.copy()
    params_plus[param_idx] += shift
    circuit_plus = build_qcnn_circuit(features, params_plus, encoding_type, num_qubits)
    prob_plus = compute_qcnn_output(circuit_plus, shots)
    
    # Backward shift
    params_minus = params.copy()
    params_minus[param_idx] -= shift
    circuit_minus = build_qcnn_circuit(features, params_minus, encoding_type, num_qubits)
    prob_minus = compute_qcnn_output(circuit_minus, shots)
    
    # Gradient
    gradient = (prob_plus - prob_minus) / 2
    return gradient


def compute_gradients_batch(features_batch, labels_batch, params, encoding_type, num_qubits=6, shots=1024):
    """Compute gradients aggregated over a batch using parameter shift rule."""
    n_params = len(params)
    n_samples = len(features_batch)
    
    # Aggregate gradients across batch
    grad_accum = np.zeros(n_params)
    loss_accum = 0.0
    
    for features, label in zip(features_batch, labels_batch):
        # Forward pass
        circuit = build_qcnn_circuit(features, params, encoding_type, num_qubits)
        pred_prob = compute_qcnn_output(circuit, shots)
        
        # BCE loss
        pred_prob = np.clip(pred_prob, 1e-7, 1 - 1e-7)
        loss = -label * np.log(pred_prob) - (1 - label) * np.log(1 - pred_prob)
        loss_accum += loss
        
        # Gradient of loss w.r.t. prediction
        dloss_dpred = -label / pred_prob + (1 - label) / (1 - pred_prob)
        
        # Parameter shift for each parameter
        for i in range(n_params):
            grad = compute_gradient_parameter_shift(features, params, i, encoding_type, num_qubits, shots=shots)
            grad_accum[i] += dloss_dpred * grad
    
    # Average over batch
    grad_accum /= n_samples
    loss_accum /= n_samples
    
    return grad_accum, loss_accum


# ============================================================================
# TRAINING LOOP
# ============================================================================

def train_qcnn(x_train, y_train, x_test, y_test, 
               encoding_type='amplitude', 
               resolution=28,
               num_qubits=6,
               num_epochs=100,
               learning_rate=0.01,
               batch_size=4,
               shots=1024,
               gpu_id=0,
               experiment=None):
    """Train QCNN with specified encoding strategy."""
    
    print(f"\n{'='*80}")
    print(f"🚀 Training QCNN: {encoding_type.upper()} encoding @ {resolution}x{resolution}")
    print(f"   GPU: {gpu_id} | Epochs: {num_epochs} | LR: {learning_rate} | Batch: {batch_size}")
    print(f"{'='*80}\n")
    
    # Set device (for potential GPU acceleration of classical parts)
    device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
    
    # Initialize parameters
    n_params = 51  # Standard QCNN architecture
    params = np.random.randn(n_params) * 0.1
    
    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'test_acc': [],
        'epoch_times': []
    }
    
    # Training loop
    n_batches = len(x_train) // batch_size
    
    for epoch in range(num_epochs):
        epoch_start = datetime.now()
        epoch_loss = 0.0
        epoch_correct = 0
        
        # Shuffle training data
        indices = np.random.permutation(len(x_train))
        x_train_shuffled = x_train[indices]
        y_train_shuffled = y_train[indices]
        
        # Mini-batch training
        pbar = tqdm(range(n_batches), desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch_idx in pbar:
            start_idx = batch_idx * batch_size
            end_idx = start_idx + batch_size
            
            x_batch = x_train_shuffled[start_idx:end_idx]
            y_batch = y_train_shuffled[start_idx:end_idx]
            
            # Compute gradients with batch aggregation
            grads, loss = compute_gradients_batch(
                x_batch, y_batch, params, encoding_type, num_qubits, shots
            )
            
            # Update parameters
            params -= learning_rate * grads
            
            # Track metrics
            epoch_loss += loss
            
            # Compute batch accuracy
            for x, y in zip(x_batch, y_batch):
                circuit = build_qcnn_circuit(x, params, encoding_type, num_qubits)
                pred_prob = compute_qcnn_output(circuit, shots)
                pred_label = 1 if pred_prob > 0.5 else 0
                if pred_label == y:
                    epoch_correct += 1
            
            pbar.set_postfix({'loss': f'{loss:.4f}'})
        
        # Epoch statistics
        train_loss = epoch_loss / n_batches
        train_acc = epoch_correct / len(x_train)
        
        # Evaluate on test set (small sample for speed)
        test_sample_size = min(50, len(x_test))
        test_indices = np.random.choice(len(x_test), test_sample_size, replace=False)
        test_correct = 0
        
        for idx in test_indices:
            circuit = build_qcnn_circuit(x_test[idx], params, encoding_type, num_qubits)
            pred_prob = compute_qcnn_output(circuit, shots)
            pred_label = 1 if pred_prob > 0.5 else 0
            if pred_label == y_test[idx]:
                test_correct += 1
        
        test_acc = test_correct / test_sample_size
        
        epoch_time = (datetime.now() - epoch_start).total_seconds()
        
        # Update history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['test_acc'].append(test_acc)
        history['epoch_times'].append(epoch_time)
        
        print(f"Epoch {epoch+1}/{num_epochs} | Loss: {train_loss:.4f} | "
              f"Train Acc: {train_acc:.3f} | Test Acc: {test_acc:.3f} | "
              f"Time: {epoch_time:.1f}s")
        
        # Log to CometML
        if experiment:
            experiment.log_metric('train_loss', train_loss, epoch=epoch)
            experiment.log_metric('train_accuracy', train_acc, epoch=epoch)
            experiment.log_metric('test_accuracy', test_acc, epoch=epoch)
            experiment.log_metric('epoch_time', epoch_time, epoch=epoch)
    
    return params, history


# ============================================================================
# EVALUATION WITH ROC AND CONFUSION MATRIX
# ============================================================================

def evaluate_qcnn(x_test, y_test, params, encoding_type, num_qubits=6, shots=1024):
    """Evaluate QCNN on full test set and generate ROC + confusion matrix."""
    
    print(f"\n📊 Evaluating {encoding_type.upper()} on full test set...")
    
    y_pred = []
    y_pred_proba = []
    
    for i, x in enumerate(tqdm(x_test, desc="Testing")):
        circuit = build_qcnn_circuit(x, params, encoding_type, num_qubits)
        pred_prob = compute_qcnn_output(circuit, shots)
        y_pred_proba.append(pred_prob)
        y_pred.append(1 if pred_prob > 0.5 else 0)
    
    y_pred = np.array(y_pred)
    y_pred_proba = np.array(y_pred_proba)
    
    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='binary')
    
    # ROC curve
    fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'roc_auc': float(roc_auc)
    }
    
    print(f"\n✅ Final Results:")
    print(f"   Accuracy:  {accuracy:.4f}")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall:    {recall:.4f}")
    print(f"   F1 Score:  {f1:.4f}")
    print(f"   ROC AUC:   {roc_auc:.4f}")
    
    return metrics, (fpr, tpr, roc_auc), cm


def plot_roc_curve(fpr, tpr, roc_auc, encoding_type, save_path):
    """Plot and save ROC curve."""
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random classifier')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12)
    plt.ylabel('True Positive Rate', fontsize=12)
    plt.title(f'ROC Curve - {encoding_type.upper()} Encoding', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"💾 ROC curve saved to {save_path}")


def plot_confusion_matrix(cm, encoding_type, save_path):
    """Plot and save confusion matrix."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=True,
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'])
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title(f'Confusion Matrix - {encoding_type.upper()} Encoding', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"💾 Confusion matrix saved to {save_path}")


# ============================================================================
# MAIN TRAINING ORCHESTRATOR
# ============================================================================

def train_single_config(config):
    """Train a single configuration (used for parallel execution)."""
    encoding_type = config['encoding']
    resolution = config['resolution']
    gpu_id = config['gpu_id']
    
    # Skip ONLY 28x28 for Angle encoding (as requested)
    if encoding_type == 'angle' and resolution == 28:
        print(f"⏭️  Skipping Angle encoding at 28x28 resolution (as requested)")
        return None
    
    print(f"\n{'='*80}")
    print(f"🔧 Starting: {encoding_type.upper()} @ {resolution}x{resolution} on GPU {gpu_id}")
    print(f"{'='*80}")
    
    # Load data
    x_train, y_train, x_test, y_test = load_breastmnist_from_scratch(resolution)
    
    # Use subset for faster training (20 samples as per pretrained model)
    # Select balanced subset
    train_size = 20
    benign_idx = np.where(y_train == 0)[0][:train_size//2]
    malignant_idx = np.where(y_train == 1)[0][:train_size//2]
    train_idx = np.concatenate([benign_idx, malignant_idx])
    np.random.shuffle(train_idx)
    
    x_train_sub = x_train[train_idx]
    y_train_sub = y_train[train_idx]
    
    # Initialize CometML experiment
    experiment = None
    if COMET_AVAILABLE:
        try:
            experiment = Experiment(
                project_name="Quantum",
                workspace=os.getenv("COMET_WORKSPACE", "quantum-hackathon"),
                auto_metric_logging=False
            )
            experiment.set_name(f"QCNN_{encoding_type}_{resolution}x{resolution}")
            experiment.add_tag(encoding_type)
            experiment.add_tag(f"{resolution}x{resolution}")
            experiment.log_parameters({
                'encoding': encoding_type,
                'resolution': resolution,
                'num_qubits': 6,
                'num_params': 51,
                'train_samples': len(x_train_sub),
                'test_samples': len(x_test),
                'epochs': 100,
                'learning_rate': 0.01,
                'batch_size': 4,
                'shots': 1024,
                'gpu_id': gpu_id
            })
        except Exception as e:
            print(f"⚠️ CometML initialization failed: {e}")
            experiment = None
    
    # Train
    params, history = train_qcnn(
        x_train_sub, y_train_sub, x_test, y_test,
        encoding_type=encoding_type,
        resolution=resolution,
        num_qubits=6,
        num_epochs=100,
        learning_rate=0.01,
        batch_size=4,
        shots=1024,
        gpu_id=gpu_id,
        experiment=experiment
    )
    
    # Evaluate
    metrics, roc_data, cm = evaluate_qcnn(x_test, y_test, params, encoding_type, num_qubits=6, shots=1024)
    
    # Save results
    results_dir = f"results/{encoding_type}_{resolution}x{resolution}"
    os.makedirs(results_dir, exist_ok=True)
    
    # Save parameters
    np.savez(f"{results_dir}/trained_params.npz", params=params)
    
    # Save metrics
    with open(f"{results_dir}/metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Save history
    with open(f"{results_dir}/history.json", 'w') as f:
        json.dump(history, f, indent=2)
    
    # Plot and save visualizations
    fpr, tpr, roc_auc = roc_data
    plot_roc_curve(fpr, tpr, roc_auc, encoding_type, f"{results_dir}/roc_curve.png")
    plot_confusion_matrix(cm, encoding_type, f"{results_dir}/confusion_matrix.png")
    
    # Log to CometML
    if experiment:
        experiment.log_metrics(metrics)
        experiment.log_confusion_matrix(matrix=cm, labels=['Benign', 'Malignant'])
        experiment.log_image(f"{results_dir}/roc_curve.png", name="roc_curve")
        experiment.log_image(f"{results_dir}/confusion_matrix.png", name="confusion_matrix")
        experiment.log_asset(f"{results_dir}/trained_params.npz")
        experiment.end()
    
    print(f"\n✅ Completed: {encoding_type} @ {resolution}x{resolution}")
    return {
        'encoding': encoding_type,
        'resolution': resolution,
        'metrics': metrics,
        'results_dir': results_dir
    }


def main():
    """Main orchestrator for parallel training."""
    parser = argparse.ArgumentParser(description='Train QCNN with multiple encodings in parallel')
    parser.add_argument('--encodings', nargs='+', 
                       default=['amplitude', 'qpie', 'angle', 'fourier', 'no_encoding'],
                       help='Encoding strategies to train')
    parser.add_argument('--resolutions', nargs='+', type=int,
                       default=[8, 16, 28, 64],
                       help='Image resolutions to use (default: 8, 16, 28, 64)')
    parser.add_argument('--parallel', action='store_true', default=True,
                       help='Run multiple configs in parallel')
    parser.add_argument('--max_workers', type=int, default=10,
                       help='Maximum number of parallel workers (default: 10)')
    
    args = parser.parse_args()
    
    print("="*80)
    print("🎯 QCNN Multi-Encoding Training Script")
    print("="*80)
    print(f"Encodings: {args.encodings}")
    print(f"Resolutions: {args.resolutions}")
    print(f"Parallel execution: {args.parallel}")
    print(f"Max workers: {args.max_workers}")
    print(f"CometML available: {COMET_AVAILABLE}")
    print(f"GPUs available: {torch.cuda.device_count()}")
    print("="*80)
    
    # Create all configurations
    configs = []
    gpu_counter = 0
    num_gpus = max(1, torch.cuda.device_count())
    
    for encoding in args.encodings:
        for resolution in args.resolutions:
            config = {
                'encoding': encoding,
                'resolution': resolution,
                'gpu_id': gpu_counter % num_gpus
            }
            configs.append(config)
            gpu_counter += 1
    
    print(f"\n📋 Total configurations: {len(configs)}")
    print(f"🔄 Will distribute across {num_gpus} GPU(s)\n")
    
    # Execute
    results = []
    if args.parallel:
        # Parallel execution across multiple workers
        with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
            futures = [executor.submit(train_single_config, config) for config in configs]
            for future in tqdm(futures, desc="Overall Progress"):
                result = future.result()
                if result:
                    results.append(result)
    else:
        # Sequential execution
        for config in configs:
            result = train_single_config(config)
            if result:
                results.append(result)
    
    # Summary
    print("\n" + "="*80)
    print("🎉 TRAINING COMPLETE!")
    print("="*80)
    print(f"✅ Successfully completed {len(results)}/{len(configs)} configurations\n")
    
    # Print summary table
    print("📊 Results Summary:")
    print("-" * 80)
    print(f"{'Encoding':<15} {'Resolution':<12} {'Accuracy':<10} {'ROC AUC':<10} {'F1 Score':<10}")
    print("-" * 80)
    for r in sorted(results, key=lambda x: x['metrics']['accuracy'], reverse=True):
        print(f"{r['encoding']:<15} {r['resolution']}x{r['resolution']:<10} "
              f"{r['metrics']['accuracy']:<10.4f} {r['metrics']['roc_auc']:<10.4f} "
              f"{r['metrics']['f1']:<10.4f}")
    print("-" * 80)
    
    # Save overall summary
    summary = {
        'timestamp': datetime.now().isoformat(),
        'configurations': len(configs),
        'completed': len(results),
        'results': results
    }
    
    with open('results/training_summary.json', 'w') as f:
        json.dump(summary, f, indent=2)
    
    print("\n💾 Full summary saved to results/training_summary.json")


if __name__ == '__main__':
    main()
