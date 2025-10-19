#!/usr/bin/env python3
"""
Encoding Strategy Visualization
================================

Visualizes how different quantum encoding strategies transform classical images.
Shows 20 random images before and after encoding for each strategy.

Author: Geneva 2025 QML Hackathon - Team 1
Date: October 18, 2025
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

# Create output directory
OUTPUT_DIR = Path("encoding_analysis")
OUTPUT_DIR.mkdir(exist_ok=True)

print("="*80)
print("🎨 ENCODING STRATEGY VISUALIZATION")
print("="*80)

# Load data
data = np.load('/scratch/breastmnist.npz')
x_train = data['train_images']
y_train = data['train_labels'].flatten()

# Normalize
if x_train.max() > 1.0:
    x_train = x_train / 255.0

# Select 20 random images
np.random.seed(42)
selected_indices = np.random.choice(len(x_train), 20, replace=False)

# ============================================================================
# ENCODING FUNCTIONS (matching train script)
# ============================================================================

def amplitude_embedding(features, num_qubits=6):
    """Amplitude embedding - returns statevector."""
    qc = QuantumCircuit(num_qubits)
    feat = np.asarray(features, dtype=np.float64).flatten()
    dim = 2 ** num_qubits
    
    if len(feat) < dim:
        feat = np.concatenate([feat, np.full(dim - len(feat), 0.5)])
    elif len(feat) > dim:
        feat = feat[:dim]
    
    norm = np.linalg.norm(feat) + 1e-10
    feat = feat / norm
    
    qc.initialize(feat, list(range(num_qubits)))
    
    # Get statevector
    statevector = Statevector(qc)
    return np.abs(statevector.data)**2  # Probabilities


def angle_embedding(features, num_qubits=6):
    """Angle embedding - returns statevector."""
    qc = QuantumCircuit(num_qubits)
    feat = np.asarray(features, dtype=np.float64).flatten()
    
    for i in range(min(num_qubits, len(feat))):
        qc.ry(feat[i] * np.pi, i)
    
    statevector = Statevector(qc)
    return np.abs(statevector.data)**2


def fourier_embedding(features, num_qubits=6):
    """Fourier embedding - returns statevector."""
    qc = QuantumCircuit(num_qubits)
    feat = np.asarray(features, dtype=np.float64).flatten()
    
    for freq in range(1, 4):
        for i in range(min(num_qubits, len(feat))):
            qc.ry(feat[i] * np.pi * freq, i)
            if i < num_qubits - 1:
                qc.cx(i, i + 1)
    
    statevector = Statevector(qc)
    return np.abs(statevector.data)**2


def qpie_embedding(features, num_qubits=6):
    """QPIE embedding - returns statevector."""
    qc = QuantumCircuit(num_qubits)
    feat = np.asarray(features, dtype=np.float64).flatten()
    
    for i in range(num_qubits):
        qc.h(i)
    for i in range(min(num_qubits, len(feat))):
        qc.ry(feat[i] * np.pi / 2, i)
        if i < num_qubits - 1:
            qc.cz(i, i + 1)
    
    statevector = Statevector(qc)
    return np.abs(statevector.data)**2


def no_encoding(features, num_qubits=6):
    """No encoding baseline - returns statevector."""
    qc = QuantumCircuit(num_qubits)
    feat = np.asarray(features, dtype=np.float64).flatten()
    
    for i in range(min(num_qubits, len(feat))):
        if feat[i] > 0.5:
            qc.x(i)
    
    statevector = Statevector(qc)
    return np.abs(statevector.data)**2


encodings = {
    'Amplitude': amplitude_embedding,
    'Angle': angle_embedding,
    'Fourier': fourier_embedding,
    'QPIE': qpie_embedding,
    'No Encoding': no_encoding
}

# ============================================================================
# VISUALIZE EACH ENCODING
# ============================================================================

print("\nGenerating encoding visualizations...")

for encoding_name, encoding_func in encodings.items():
    print(f"\n{'─'*80}")
    print(f"Processing: {encoding_name} Encoding")
    
    fig = plt.figure(figsize=(20, 16))
    fig.suptitle(f'{encoding_name} Encoding: Original Images vs Quantum States', 
                 fontsize=18, fontweight='bold')
    
    for idx, img_idx in enumerate(selected_indices):
        img = x_train[img_idx]
        label = y_train[img_idx]
        label_name = 'Benign' if label == 0 else 'Malignant'
        
        # Original image
        ax1 = plt.subplot(10, 4, idx*2 + 1)
        ax1.imshow(img, cmap='gray')
        ax1.set_title(f'Image {idx+1}: {label_name}', fontsize=8)
        ax1.axis('off')
        
        # Encoded state
        ax2 = plt.subplot(10, 4, idx*2 + 2)
        try:
            encoded_state = encoding_func(img)
            
            # Visualize as bar plot of amplitudes
            x_pos = np.arange(len(encoded_state))
            ax2.bar(x_pos, encoded_state, width=1.0, edgecolor='none')
            ax2.set_title(f'Quantum State (64 amplitudes)', fontsize=8)
            ax2.set_xlabel('Basis State', fontsize=7)
            ax2.set_ylabel('Probability', fontsize=7)
            ax2.tick_params(labelsize=6)
            ax2.set_xlim(-0.5, len(encoded_state)-0.5)
            ax2.set_ylim(0, max(encoded_state) * 1.1)
            ax2.grid(axis='y', alpha=0.3)
        except Exception as e:
            ax2.text(0.5, 0.5, f'Error:\n{str(e)[:50]}', 
                    ha='center', va='center', transform=ax2.transAxes,
                    fontsize=7, color='red')
            ax2.axis('off')
    
    plt.tight_layout()
    filename = f'{encoding_name.lower().replace(" ", "_")}_encoding_comparison.png'
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches='tight')
    print(f"✅ Saved: {filename}")
    plt.close()

# ============================================================================
# ENCODING STATISTICS
# ============================================================================

print("\n" + "="*80)
print("ENCODING STATISTICS")
print("="*80)

# Take first image and analyze all encodings
test_img = x_train[0]

print(f"\nTest image shape: {test_img.shape}")
print(f"Test image pixels: {test_img.size}")
print(f"Test image range: [{test_img.min():.3f}, {test_img.max():.3f}]")
print("\nEncoding Analysis:")

encoding_stats = {}

for encoding_name, encoding_func in encodings.items():
    print(f"\n{encoding_name} Encoding:")
    try:
        encoded = encoding_func(test_img)
        
        # Statistics
        entropy = -np.sum(encoded * np.log2(encoded + 1e-10))
        max_prob = np.max(encoded)
        min_prob = np.min(encoded)
        mean_prob = np.mean(encoded)
        std_prob = np.std(encoded)
        
        print(f"   Output dimension: {len(encoded)}")
        print(f"   Sum of probabilities: {np.sum(encoded):.6f} (should be ~1.0)")
        print(f"   Entropy: {entropy:.4f} bits")
        print(f"   Max probability: {max_prob:.6f}")
        print(f"   Min probability: {min_prob:.6f}")
        print(f"   Mean probability: {mean_prob:.6f}")
        print(f"   Std probability: {std_prob:.6f}")
        
        encoding_stats[encoding_name] = {
            'output_dim': len(encoded),
            'entropy': float(entropy),
            'max_prob': float(max_prob),
            'min_prob': float(min_prob),
            'mean_prob': float(mean_prob),
            'std_prob': float(std_prob)
        }
    except Exception as e:
        print(f"   Error: {e}")
        encoding_stats[encoding_name] = {'error': str(e)}

# Save stats
import json
with open(OUTPUT_DIR / 'encoding_stats.json', 'w') as f:
    json.dump(encoding_stats, f, indent=2)

print("\n" + "="*80)
print(f"✅ All encoding visualizations saved to: {OUTPUT_DIR}/")
print("="*80)

print("\n" + "="*80)
print("KEY INSIGHTS:")
print("="*80)
print("""
1. ENCODING OUTPUT:
   • All encodings map 28×28=784 pixels to 64 quantum amplitudes (2^6)
   • This is a form of dimensionality reduction!
   • Classical: 784 dimensions → Quantum: 64 basis states

2. AMPLITUDE ENCODING:
   • Directly encodes pixel values as quantum amplitudes
   • Most direct representation
   • Normalized to maintain unit probability

3. ANGLE ENCODING:
   • Encodes pixel values as rotation angles
   • Creates different probability distributions
   • More abstract representation

4. FOURIER ENCODING:
   • Uses multiple frequencies for encoding
   • Captures periodic patterns
   • More complex transformation

5. QPIE ENCODING:
   • Quantum Phase Estimation inspired
   • Starts with uniform superposition (Hadamard)
   • Applies controlled rotations

6. NO ENCODING:
   • Simple binary encoding (threshold at 0.5)
   • Baseline comparison
   • Minimal quantum advantage expected

7. INFORMATION CONTENT:
   • Entropy measures information content
   • Higher entropy = more uniform distribution
   • Lower entropy = more concentrated information
""")
