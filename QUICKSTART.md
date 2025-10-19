# 🚀 Quick Start Guide

Get up and running with QCNN training in under 5 minutes!

---

## ⚡ Fastest Path to Results

### Option 1: Using Pixi (Recommended)

```bash
# 1. Install Pixi (one-time)
curl -fsSL https://pixi.sh/install.sh | bash

# 2. Clone repository
git clone https://github.com/yourusername/QCNN_BreastMNIST.git
cd QCNN_BreastMNIST

# 3. Setup environment (installs all dependencies automatically)
pixi install

# 4. Train your first QCNN!
pixi run train-qcnn-amplitude
```

**That's it!** Training will start automatically with optimal settings.

---

### Option 2: Traditional pip/venv

```bash
# 1. Clone repository
git clone https://github.com/yourusername/QCNN_BreastMNIST.git
cd QCNN_BreastMNIST

# 2. Create virtual environment
python3.10 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Train QCNN
python scripts/train_qcnn.py --encoding amplitude --resolution 28 --gpu 0
```

---

## 🎯 Pre-configured Training Commands

### Using Pixi Tasks

```bash
pixi shell  # Enter environment first

# Train individual encodings
pixi run train-qcnn-amplitude    # Best performing
pixi run train-qcnn-qpie          # Second best
pixi run train-qcnn-angle         # Third option

# Train classical baseline
pixi run train-classical

# Benchmark all encodings
pixi run train-all-encodings

# Visualize encodings
pixi run visualize
```

### Manual Commands

```bash
# Amplitude encoding (recommended)
python scripts/train_qcnn.py --encoding amplitude --resolution 28 --epochs 100

# QPIE encoding
python scripts/train_qcnn.py --encoding qpie --resolution 28 --epochs 100

# Angle encoding (requires PCA)
python scripts/train_qcnn.py --encoding angle --resolution 28 --epochs 100 --use-pca

# Quick test (10 epochs)
python scripts/train_qcnn.py --encoding amplitude --resolution 28 --epochs 10

# Classical CNN baseline
python scripts/train_classical_baseline.py --resolutions 28 --gpu 0
```

---

## 📊 Expected Output

After training completes, you'll find:

```
results/amplitude_28x28/
├── trained_params.npz          # Model weights
├── metrics.json                # Performance metrics
├── history.json                # Training history
├── roc_curve.png              # ROC curve visualization
└── confusion_matrix.png       # Confusion matrix
```

**Typical Results (30 epochs):**
- Accuracy: ~73%
- ROC-AUC: ~0.55-0.60
- Training time: ~4 hours (GPU) / ~7 days (CPU)

---

## ⚙️ Common Configurations

### Short Training (Testing)
```bash
python scripts/train_qcnn.py \
    --encoding amplitude \
    --resolution 28 \
    --epochs 10 \
    --batch-size 16
```

### Full Training (Best Results)
```bash
python scripts/train_qcnn.py \
    --encoding amplitude \
    --resolution 28 \
    --epochs 100 \
    --batch-size 16 \
    --shots 8192 \
    --learning-rate 0.01
```

### Multi-Resolution Benchmark
```bash
python scripts/train_qcnn_multiencoding.py \
    --encodings amplitude qpie angle \
    --resolutions 8 16 28 64 \
    --epochs 100
```

---

## 🐛 Troubleshooting

### CUDA Not Found
```bash
# Check CUDA availability
nvidia-smi

# Set CUDA device
export CUDA_VISIBLE_DEVICES=0
```

### Out of Memory
```bash
# Reduce batch size
python scripts/train_qcnn.py --batch-size 8

# Or reduce shots
python scripts/train_qcnn.py --shots 4096
```

### Slow Training (No GPU)
```bash
# Reduce shots for CPU
python scripts/train_qcnn.py --shots 1024 --batch-size 4
```

### CometML Errors
```bash
# Training works without CometML
# If you have an API key:
export COMET_API_KEY="your_key_here"
```

---

## 📈 Monitoring Training

Training progress is displayed in real-time:

```
==========================================
🚀 Training QCNN: AMPLITUDE @ 28x28
   GPU: 0 | Epochs: 100 | LR: 0.01
==========================================

Epoch 1/100: 100%|████████| 34/34 [04:23<00:00]
  Train Loss: 0.6234 | Train Acc: 0.6813
  Test Acc: 0.7051 | Test AUC: 0.5234
  
Epoch 2/100: 100%|████████| 34/34 [04:21<00:00]
  Train Loss: 0.5891 | Train Acc: 0.7015
  Test Acc: 0.7179 | Test AUC: 0.5456
  ✓ New best AUC! Saved checkpoint.
...
```

---

## 🎓 Next Steps

1. **Read the full documentation:** See `README.md` for detailed explanations
2. **Understand encodings:** Check `docs/ENCODINGS.md` for theory
3. **Explore architecture:** Read `docs/ARCHITECTURE.md` for circuit details
4. **Experiment:** Try different hyperparameters and encodings!

---

## 💡 Pro Tips

- Start with `--epochs 10` to verify everything works
- Use `amplitude` encoding for best results
- Monitor GPU usage with `nvidia-smi`
- Check `results/` directory for outputs
- Use `--help` flag for all options

```bash
python scripts/train_qcnn.py --help
```

---

**Happy Quantum Machine Learning! 🚀**
