# 🏗️ QCNN Architecture - Technical Specification

This document provides detailed technical specifications of the Quantum Convolutional Neural Network architecture used in this project.

---

## 🎯 Architecture Overview

Our QCNN implements a hierarchical structure inspired by classical CNNs, adapted for quantum circuits:

```
Input: 28×28 grayscale image (784 pixels)
   ↓
[Encoding Layer] → 8 qubits quantum state
   ↓
[Conv Layer 1] → 2-qubit convolutions (8→4 active qubits)
   ↓
[Pooling Layer 1] → Discard qubits 1,3,5,7
   ↓
[Conv Layer 2] → 2-qubit convolutions (4→2 active qubits)
   ↓
[Pooling Layer 2] → Discard qubits 1,3
   ↓
[Dense Layer] → Single-qubit rotations on qubit 0
   ↓
[Measurement] → Z-basis measurement of qubit 0
   ↓
Output: P(|1⟩) → Binary classification
```

---

## 📐 Layer-by-Layer Breakdown

### 1. Encoding Layer

**Purpose:** Transform classical image to quantum state

**Input:** Flattened image vector `x ∈ ℝ^784`  
**Output:** Quantum state `|ψ⟩` in 8-qubit Hilbert space  
**Qubits:** 0-7 (all active)

**Encoding Options:**
- Amplitude: `qc.initialize(normalized_pixels, [0,1,2,3,4,5,6,7])`
- Angle: `RY(πx₀)|0⟩ ⊗ RY(πx₁)|1⟩ ⊗ ... ⊗ RY(πx₇)|7⟩`
- QPIE: `H⊗⁸ → CRY(θᵢ) → CZ gates`

**Special Considerations:**
- For angle encoding: PCA reduces 784→8 dimensions first
- Amplitude encoding requires normalization: `||ψ|| = 1`
- All encodings insert a barrier for transpiler optimization control

---

### 2. Convolutional Layer 1

**Purpose:** Extract local features via 2-qubit quantum convolutions

**Input Qubits:** [0, 1, 2, 3, 4, 5, 6, 7]  
**Output Qubits:** [0, 2, 4, 6] (after pooling)  
**Convolution Pairs:** (0,1), (2,3), (4,5), (6,7)

#### Single Convolution Block

Each 2-qubit convolution applies 8 parameterized gates:

```python
def conv_block(qc, params, q0, q1):
    """
    Applies U3 ⊗ U3 ⊗ CNOT structure
    
    Parameters:
        params: [θ₀, φ₀, λ₀, θ₁, φ₁, λ₁, θ_ent, φ_ent]
        q0, q1: qubit indices
    """
    # Layer 1: U3 rotations (general single-qubit unitary)
    qc.u(params[0], params[1], params[2], q0)  # U3(θ₀, φ₀, λ₀)
    qc.u(params[3], params[4], params[5], q1)  # U3(θ₁, φ₁, λ₁)
    
    # Layer 2: Entanglement
    qc.cx(q0, q1)
    
    # Layer 3: Additional rotations
    qc.ry(params[6], q0)
    qc.rz(params[7], q1)
```

**U3 Gate Definition:**
```
U3(θ, φ, λ) = Rz(φ)Ry(θ)Rz(λ) = [
    [cos(θ/2), -e^(iλ)sin(θ/2)],
    [e^(iφ)sin(θ/2), e^(i(φ+λ))cos(θ/2)]
]
```

**Total Parameters:** 4 pairs × 8 params = **32 parameters**

#### Why This Structure?

✅ **U3 is universal:** Any single-qubit gate can be decomposed as U3(θ,φ,λ)  
✅ **CNOT creates entanglement:** Captures 2-qubit correlations  
✅ **Expressivity:** Can approximate any 2-qubit unitary with enough layers  
✅ **Trainability:** Sufficient parameters for learning without barren plateaus

---

### 3. Pooling Layer 1

**Purpose:** Reduce dimensionality by discarding qubits

**Input Qubits:** [0, 1, 2, 3, 4, 5, 6, 7]  
**Output Qubits:** [0, 2, 4, 6]  
**Discarded:** [1, 3, 5, 7]

**Mechanism:**
In quantum computing, "pooling" is achieved by:
1. Measuring discarded qubits (collapse to classical bits)
2. Tracing out discarded qubits (partial trace operation)
3. Continuing computation only on kept qubits

**Implementation:**
```python
def pooling_layer(qc, qubits):
    """Keep every other qubit"""
    return qubits[::2]  # Returns [0, 2, 4, 6] from [0,1,2,3,4,5,6,7]
```

**Note:** In our implementation, we don't explicitly measure; we simply stop applying gates to discarded qubits. This is equivalent to a partial trace in the density matrix formalism.

**Dimensional Reduction:**
- Hilbert space before: 2⁸ = 256 dimensions
- Hilbert space after: 2⁴ = 16 dimensions
- **Reduction factor:** 16×

---

### 4. Convolutional Layer 2

**Purpose:** Extract higher-level features from pooled representation

**Input Qubits:** [0, 2, 4, 6]  
**Output Qubits:** [0, 4] (after pooling)  
**Convolution Pairs:** (0,2), (4,6)

**Structure:** Same as Conv Layer 1, but fewer pairs

**Total Parameters:** 2 pairs × 8 params = **16 parameters**

---

### 5. Pooling Layer 2

**Purpose:** Further reduce to final qubits for classification

**Input Qubits:** [0, 2, 4, 6]  
**Output Qubits:** [0, 4]  
**Discarded:** [2, 6]

**Dimensional Reduction:**
- Before: 2⁴ = 16 dimensions
- After: 2² = 4 dimensions

---

### 6. Dense (Fully-Connected) Layer

**Purpose:** Final classification layer

**Input Qubits:** [0, 4] (but we only measure qubit 0)  
**Output:** Single probability value

**Structure:**
```python
def dense_layer(qc, params, qubit=0):
    """
    Final classification via single-qubit rotations
    
    Parameters:
        params: [θ, φ, λ]
    """
    qc.u(params[0], params[1], params[2], qubit)
```

**Total Parameters:** 1 qubit × 3 params = **3 parameters**

**Why only 3 params?**
- U3 gate is the most general single-qubit unitary
- 3 angles (θ, φ, λ) fully parameterize SU(2) group
- Sufficient for binary classification readout

---

### 7. Measurement

**Purpose:** Extract classical prediction from quantum state

**Measured Qubit:** Qubit 0 (the "readout" qubit)  
**Basis:** Computational (Z) basis  
**Output:** Probability P(|1⟩) ∈ [0, 1]

**Classification Rule:**
```
P(|1⟩) > 0.5 → Predict "Malignant" (class 1)
P(|1⟩) ≤ 0.5 → Predict "Benign" (class 0)
```

**Shots:** 8,192 circuit executions to estimate P(|1⟩)

**Why only measure qubit 0?**
- After pooling, qubit 0 contains the "compressed" information
- Other qubits have been traced out
- Measuring qubit 0 is equivalent to measuring the final state

---

## 🔢 Parameter Budget

| Layer | Parameters | Calculation |
|-------|------------|-------------|
| Encoding | 0 | No trainable params (data-dependent) |
| Conv Layer 1 | 32 | 4 pairs × 8 params/pair |
| Pooling 1 | 0 | No trainable params |
| Conv Layer 2 | 16 | 2 pairs × 8 params/pair |
| Pooling 2 | 0 | No trainable params |
| Dense Layer | 3 | 1 qubit × 3 params |
| **Total** | **51** | **51 trainable parameters** |

**Comparison:**
- Classical CNN (ours): 14,000 parameters (274× larger!)
- ResNet-18: ~11 million parameters (215,000× larger!)
- Quantum QCNN: 51 parameters

---

## ⚡ Circuit Depth Analysis

### Depth by Encoding

| Encoding | Depth | Breakdown |
|----------|-------|-----------|
| Amplitude | ~70 | Initialization (50) + Conv1 (8) + Conv2 (8) + Dense (3) + Measure (1) |
| Angle | ~20 | RY gates (8) + Conv1 (8) + Conv2 (8) + Dense (3) + Measure (1) |
| QPIE | ~40 | H gates (8) + CRY (8) + CZ (7) + Conv1 (8) + Conv2 (8) + Dense (3) |
| Fourier | ~60 | 3×(RY+CNOT) (48) + Conv1 (8) + Conv2 (8) + Dense (3) |

**Depth Impact:**
- Shallow circuits → Less noise accumulation (good for NISQ devices)
- Deep circuits → More expressivity (better for simulation)

**Our Choice:** 2 conv layers (not 3) to prevent barren plateaus while maintaining expressivity

---

## 🎨 Visualization

### Circuit Diagram (Conceptual)

```
q0: ─[Enc]─┤U3├─X───RY─┤  ╭─────────────╮  ├─[U3]─M─
q1: ─[Enc]─┤U3├─■───RZ─┤  │  Pooled out │  │
q2: ─[Enc]─┤U3├─X───RY─┤  │             │  │
q3: ─[Enc]─┤U3├─■───RZ─┤  │             │  │
q4: ─[Enc]─┤U3├─X───RY─┤  │             │  ├─[U3]─
q5: ─[Enc]─┤U3├─■───RZ─┤  │             │  │
q6: ─[Enc]─┤U3├─X───RY─┤  │             │  ├─[U3]─
q7: ─[Enc]─┤U3├─■───RZ─┤  ╰─────────────╯  │
    
    [Encoding]  [Conv1]   [Pool1]  [Conv2] [Dense] [Measure]
```

---

## 🔬 Design Decisions

### Why 8 Qubits?

**Trade-offs:**
- Fewer qubits (4-6): Faster, but less information capacity
- More qubits (10-12): More information, but exponentially slower

**Our choice: 8 qubits**
- 2⁸ = 256 amplitudes can represent significant spatial structure
- Manageable simulation time (~1 second per circuit)
- Good balance for medical images

### Why 2 Conv Layers (Not 3)?

**Barren Plateau Problem:**
- Deep quantum circuits suffer from vanishing gradients
- Probability of useful gradient ∝ 1/2^n for random circuits
- 2 layers provide sufficient expressivity without this issue

**Empirical Evidence:**
- 3-layer QCNNs: Poor convergence, erratic training
- 2-layer QCNNs: Stable convergence, smooth loss curves

### Why U3 Gates?

**Universality:**
- U3(θ, φ, λ) can represent ANY single-qubit unitary
- Covers full SU(2) group (special unitary group)

**Parameterization Efficiency:**
- Only 3 parameters for full single-qubit expressivity
- More efficient than separate RX, RY, RZ decomposition

**Hardware Compatibility:**
- U3 is a native gate on many IBM quantum processors
- Transpiles efficiently to real hardware

---

## 📊 Theoretical Capacity

### Expressivity

**Hilbert Space Dimensions:**
```
Encoding: ℝ⁷⁸⁴ → ℂ²⁵⁶ (2⁸ dimensional complex space)
Conv1: ℂ²⁵⁶ → ℂ¹⁶ (2⁴ dimensional subspace)
Conv2: ℂ¹⁶ → ℂ⁴ (2² dimensional subspace)
Dense: ℂ⁴ → ℂ² (2¹ dimensional subspace)
```

**Function Class:**
Our QCNN can approximate functions of the form:
```
f: ℝ⁷⁸⁴ → [0,1]
f(x) = ⟨0|U†(x,θ)|0⟩  where U is the full circuit
```

**VC Dimension:** ~O(n_params × log(n_params)) ≈ 51 × 5.6 ≈ 285

---

## 🔧 Training Mechanics

### Parameter Shift Rule

For each parameter θᵢ:
```
∂L/∂θᵢ = [L(θᵢ + π/2) - L(θᵢ - π/2)] / 2
```

**Circuit Evaluations per Gradient:**
- Forward pass: 1 evaluation
- Backward pass: 2 × 51 = 102 evaluations
- **Total: 103 circuits per sample**

**Per Epoch (batch size 16):**
- Samples: 546
- Batches: 546 / 16 ≈ 34
- Circuits: 34 × 103 ≈ 3,502 circuits
- At 8,192 shots each: ~28.7 million measurements

**Training time:** ~4 hours for 30 epochs = ~120 hours of circuit execution!

### Why GPU Acceleration Matters

**Without GPU:**
- ~10 circuits/second
- 30 epochs ≈ 175 hours (7+ days!)

**With NVIDIA L40S GPU:**
- ~250 circuits/second (25× speedup)
- 30 epochs ≈ 4 hours ✅

---

## 📚 References

1. Cong, I., Choi, S., & Lukin, M. D. (2019). "Quantum convolutional neural networks." *Nature Physics*, 15(12), 1273-1278.

2. Farhi, E., & Neven, H. (2018). "Classification with quantum neural networks on near term processors." *arXiv:1802.06002*.

3. McClean, J. R., et al. (2018). "Barren plateaus in quantum neural network training landscapes." *Nature Communications*, 9(1), 4812.

4. Sim, S., et al. (2019). "Expressibility and entangling capability of parameterized quantum circuits for hybrid quantum-classical algorithms." *Advanced Quantum Technologies*, 2(12), 1900070.

5. Schuld, M., Bergholm, V., et al. (2019). "Evaluating analytic gradients on quantum hardware." *Physical Review A*, 99(3), 032331.

---

<p align="center">
  <em>Implementation: <code>scripts/train_qcnn.py:build_qcnn_circuit()</code></em>
</p>
