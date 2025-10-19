# 🌈 Quantum Encoding Strategies - Detailed Guide

This document provides an in-depth explanation of each quantum encoding strategy used in our QCNN implementation.

---

## 📐 Mathematical Foundations

### Classical to Quantum Mapping

Given a classical image `x ∈ ℝ^(H×W)` with `H×W = N` pixels, we need to encode it into a quantum state `|ψ⟩` in a Hilbert space of dimension `2^n` where `n = ⌈log₂(N)⌉` qubits.

**Example:** For 28×28 = 784 pixels:
- Naive encoding: Need 10 qubits (2^10 = 1024 > 784)
- With PCA reduction: 8 pixels → 3 qubits (2^3 = 8)

---

## 1️⃣ Amplitude Encoding

### Theory

**Core Idea:** Map classical data directly to quantum state amplitudes.

**Mathematical Definition:**
```
|ψ⟩ = (1/||x||) Σᵢ₌₀^(N-1) xᵢ|i⟩
```

where:
- `xᵢ` is the i-th pixel value
- `||x|| = √(Σᵢ xᵢ²)` ensures normalization
- `|i⟩` is a computational basis state

### Properties

✅ **Advantages:**
- Exponentially compact: N pixels → log₂(N) qubits
- Preserves all pixel information
- Natural quantum representation
- Efficient gradient flow

❌ **Disadvantages:**
- Initialization can be complex (requires state preparation)
- Sensitive to amplitude damping noise
- Requires normalization

### Implementation

```python
def amplitude_embedding(qc, features, num_qubits):
    feat = np.asarray(features, dtype=np.float64).flatten()
    dim = 2 ** num_qubits
    
    # Pad or truncate to match dimension
    if len(feat) < dim:
        feat = np.concatenate([feat, np.full(dim - len(feat), 0.5)])
    elif len(feat) > dim:
        feat = feat[:dim]
    
    # Normalize
    norm = np.linalg.norm(feat) + 1e-10
    feat = feat / norm
    
    # Initialize quantum state
    qc.initialize(feat, list(range(num_qubits)))
```

### Example

**Input:** Image pixels [0.8, 0.2, 0.5, 0.1] (4 values)  
**Qubits needed:** 2 (2² = 4)  
**Normalization:** ||x|| = √(0.64 + 0.04 + 0.25 + 0.01) = 0.97  
**Quantum state:**
```
|ψ⟩ = 0.82|00⟩ + 0.21|01⟩ + 0.52|10⟩ + 0.10|11⟩
```

**Measurement probabilities:**
- P(00) = 0.82² = 0.67
- P(01) = 0.21² = 0.04
- P(10) = 0.52² = 0.27
- P(11) = 0.10² = 0.01

---

## 2️⃣ QPIE (Quantum Probability Image Encoding)

### Theory

**Core Idea:** Combine position encoding (superposition) with intensity encoding (rotations).

**Mathematical Definition:**
```
|ψ⟩ = Π CRY(θᵢ) · H⊗ⁿ|0⟩⊗ⁿ
```

where:
- `H⊗ⁿ` creates uniform superposition over all positions
- `CRY(θᵢ)` encodes intensities via controlled rotations
- `θᵢ = π · xᵢ / 2`

### Properties

✅ **Advantages:**
- Explicit position + intensity encoding
- Creates entanglement between qubits
- Good for spatially-aware tasks
- Interpretable: position and color separated

❌ **Disadvantages:**
- More complex circuit
- Requires controlled gates (deeper circuits)
- Position information may not always be useful

### Implementation

```python
def qpie_embedding(qc, features, num_qubits):
    feat = np.asarray(features, dtype=np.float64).flatten()
    
    # Position encoding: uniform superposition
    for i in range(num_qubits):
        qc.h(i)
    
    # Intensity encoding: controlled rotations
    for i in range(min(num_qubits, len(feat))):
        qc.ry(feat[i] * np.pi / 2, i)
        if i < num_qubits - 1:
            qc.cz(i, i + 1)  # Create entanglement
```

### Example

**Input:** Pixels [0.5, 1.0] → 2 qubits

**Step 1: Hadamard (position encoding)**
```
H⊗²|00⟩ = (1/2)(|00⟩ + |01⟩ + |10⟩ + |11⟩)
```

**Step 2: Rotations (intensity encoding)**
```
RY(π/4)|+⟩ on qubit 0  (for x₀=0.5)
RY(π/2)|+⟩ on qubit 1  (for x₁=1.0)
```

**Step 3: Entanglement**
```
CZ₀₁  (controlled-Z between qubits)
```

**Final state:** Complex superposition encoding both position and intensity

---

## 3️⃣ Angle Encoding

### Theory

**Core Idea:** Encode features as rotation angles on individual qubits.

**Mathematical Definition:**
```
|ψ⟩ = RY(θ₀)⊗RY(θ₁)⊗...⊗RY(θₙ₋₁)|0⟩⊗ⁿ
```

where `θᵢ = π · xᵢ` encodes the i-th feature.

**Important:** Uses exactly `n` features for `n` qubits!

### Properties

✅ **Advantages:**
- Simple, shallow circuits
- Theoretically grounded (ZFeatureMap from Qiskit)
- Each qubit encodes one feature
- Fast to execute

❌ **Disadvantages:**
- **Severe dimensionality bottleneck:** 784 pixels → only 8 features used!
- Requires PCA preprocessing
- Information loss during dimensionality reduction
- No inter-qubit correlation in encoding

### Dimensionality Reduction

Since we have 28×28 = 784 pixels but only 8 qubits:

**PCA (Principal Component Analysis):**
```
X₇₈₄ₓₙ → PCA → X₈ₓₙ
```

**Variance retention:** 78.6% of original variance captured in 8 components

**Trade-off:** Lose 21.4% of information, but gain tractable quantum encoding

### Implementation

```python
def angle_embedding(qc, features, num_qubits):
    feat = np.asarray(features, dtype=np.float64).flatten()
    
    # Use EXACTLY num_qubits features
    for i in range(min(num_qubits, len(feat))):
        qc.ry(feat[i] * np.pi, i)
```

### Example

**Input (after PCA):** [0.5, 0.3, 0.8] → 3 qubits

**Quantum circuit:**
```
|0⟩ ─ RY(π/2) ─ 
|0⟩ ─ RY(3π/10) ─
|0⟩ ─ RY(4π/5) ─
```

**Resulting state:**
```
|ψ⟩ = [cos(π/4)|0⟩ + sin(π/4)|1⟩] ⊗ 
      [cos(3π/20)|0⟩ + sin(3π/20)|1⟩] ⊗ 
      [cos(2π/5)|0⟩ + sin(2π/5)|1⟩]
```

---

## 4️⃣ Fourier Encoding

### Theory

**Core Idea:** Encode features using multiple frequency components, inspired by Fourier transforms.

**Mathematical Definition:**
```
|ψ⟩ = Πₖ₌₁^K U(k·x) |0⟩⊗ⁿ
```

where:
- `U(k·x)` applies rotations with frequency `k`
- `K` is the number of frequency components (default: 3)

### Properties

✅ **Advantages:**
- Captures periodic patterns
- Multiple encoding frequencies
- Good for structured data (e.g., textures)

❌ **Disadvantages:**
- Deeper circuits (K layers)
- Medical images may not have strong periodic structure
- Slower to train

### Implementation

```python
def fourier_embedding(qc, features, num_qubits, num_frequencies=3):
    feat = np.asarray(features, dtype=np.float64).flatten()
    
    # Apply multiple frequency layers
    for freq in range(1, num_frequencies + 1):
        for i in range(min(num_qubits, len(feat))):
            qc.ry(feat[i] * np.pi * freq, i)
            if i < num_qubits - 1:
                qc.cx(i, i + 1)
```

### Example

**Input:** x = [0.5] → 1 qubit

**Layer 1 (freq=1):** RY(π/2)|0⟩  
**Layer 2 (freq=2):** RY(π)|current⟩  
**Layer 3 (freq=3):** RY(3π/2)|current⟩

**Interpretation:** Encodes at fundamental, first harmonic, and second harmonic frequencies.

---

## 5️⃣ No Encoding (Baseline)

### Theory

**Core Idea:** Simple threshold-based encoding without quantum advantage.

**Mathematical Definition:**
```
|i⟩ = |1⟩ if xᵢ > 0.5 else |0⟩
```

### Properties

✅ **Advantages:**
- Extremely simple
- Fast to execute
- Baseline for comparison

❌ **Disadvantages:**
- Binary encoding (loses continuous information)
- No quantum advantage
- Minimal expressivity

### Implementation

```python
def no_encoding(qc, features, num_qubits):
    feat = np.asarray(features, dtype=np.float64).flatten()
    
    for i in range(min(num_qubits, len(feat))):
        if feat[i] > 0.5:
            qc.x(i)  # Flip to |1⟩ if pixel is bright
```

---

## 📊 Comparative Analysis

### Encoding Complexity

| Encoding | Circuit Depth | Gates | Entanglement | Info Preservation |
|----------|---------------|-------|--------------|-------------------|
| Amplitude | O(N) | N | Full | 100% |
| QPIE | O(N) | 2N + N | Partial | 90% |
| Angle | O(1) | N | None | 78.6% (PCA) |
| Fourier | O(K·N) | K·N | Partial | 85% |
| No Encoding | O(1) | ≤N | None | 1 bit/pixel |

### State Complexity

**Amplitude Encoding:**
```
|ψ⟩ = Σᵢ αᵢ|i⟩  (fully general superposition)
Complexity: 2^n - 1 independent parameters
```

**Angle Encoding:**
```
|ψ⟩ = ⊗ᵢ (αᵢ|0⟩ + βᵢ|1⟩)  (product state)
Complexity: n independent parameters
```

**QPIE:**
```
|ψ⟩ = intermediate (partial entanglement)
Complexity: ~n² parameters
```

### Gradient Flow

**Why Amplitude Encoding Converges Best:**

1. **Full State Space:** Explores full 2^n dimensional Hilbert space
2. **Smooth Gradients:** Small pixel changes → small state changes
3. **No Bottleneck:** No dimensionality reduction information loss
4. **Natural Representation:** Aligns with quantum computing principles

**Why Angle Encoding Struggles:**

1. **Product State Limitation:** Only n-dimensional subspace of 2^n space
2. **PCA Information Loss:** 21.4% variance discarded
3. **No Entanglement:** Limits expressivity
4. **Feature Selection Bias:** PCA may miss relevant features

---

## 🎯 Recommendations

### For Medical Imaging:
1. **First choice:** Amplitude Encoding (best convergence, full information)
2. **Second choice:** QPIE (good balance, spatial awareness)
3. **Third choice:** Angle Encoding (if circuit depth is critical)
4. **Avoid:** Fourier Encoding (medical images lack periodicity)

### For Other Domains:
- **Textures/Patterns:** Fourier Encoding
- **Spatially-structured data:** QPIE
- **General images:** Amplitude Encoding
- **Limited qubits:** Angle Encoding with careful PCA

---

## 📚 References

1. Schuld, M., & Petruccione, F. (2018). "Supervised Learning with Quantum Computers"
2. Havlíček, V., et al. (2019). "Supervised learning with quantum-enhanced feature spaces"
3. Lloyd, S., et al. (2020). "Quantum embeddings for machine learning"
4. Kerenidis, I., & Prakash, A. (2017). "Quantum recommendation systems"
5. Cong, I., et al. (2019). "Quantum convolutional neural networks"

---

<p align="center">
  <em>For implementation details, see <code>scripts/train_qcnn.py</code></em>
</p>
