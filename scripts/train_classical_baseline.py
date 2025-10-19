#!/usr/bin/env python3
"""
Classical CNN Baseline for BreastMNIST - All Resolutions
=========================================================

Trains a lightweight classical CNN on BreastMNIST at all resolutions
to provide a reference point for quantum model performance.

Based on MedMNIST benchmarks (ResNet-18 achieves ~0.89 accuracy, 0.94 AUC)

Author: Geneva 2025 QML Hackathon - Team 1
Date: October 18, 2025
"""

import os
import sys
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, roc_curve, auc, accuracy_score, precision_recall_fscore_support, roc_auc_score
import seaborn as sns
from tqdm import tqdm
import argparse
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# CometML
try:
    from comet_ml import Experiment
    COMET_AVAILABLE = True
except ImportError:
    COMET_AVAILABLE = False

# ============================================================================
# GLOBAL CONFIGURATION
# ============================================================================

BATCH_SIZE = 32  # Larger batch for classical (faster)
NUM_EPOCHS = 100
LEARNING_RATE = 0.001
EARLY_STOPPING_PATIENCE = 15

# ============================================================================
# DATA LOADING
# ============================================================================

class BreastMNISTDataset(Dataset):
    """PyTorch Dataset for BreastMNIST."""
    
    def __init__(self, images, labels, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]
        
        # Ensure float32 and add channel dimension if needed
        if image.ndim == 2:
            image = np.expand_dims(image, axis=0)  # Add channel: (H,W) -> (1,H,W)
        elif image.ndim == 3 and image.shape[2] == 1:
            image = np.transpose(image, (2, 0, 1))  # (H,W,1) -> (1,H,W)
        
        image = torch.FloatTensor(image)
        label = torch.LongTensor([label])[0]
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


def load_breastmnist_data(resolution=28):
    """Load BreastMNIST data for given resolution."""
    
    # Map to actual files
    if resolution == 8:
        filepath = '/scratch/breastmnist.npz'
        needs_resize = True
    elif resolution == 16:
        filepath = '/scratch/breastmnist.npz'
        needs_resize = True
    elif resolution == 28:
        filepath = '/scratch/breastmnist.npz'
        needs_resize = False
    elif resolution == 64:
        filepath = '/scratch/breastmnist_64.npz'
        needs_resize = False
    elif resolution == 128:
        filepath = '/scratch/breastmnist_128.npz'
        needs_resize = False
    elif resolution == 224:
        filepath = '/scratch/breastmnist_224.npz'
        needs_resize = False
    else:
        raise ValueError(f"Unsupported resolution: {resolution}")
    
    print(f"📂 Loading from {filepath} (target: {resolution}x{resolution})")
    data = np.load(filepath)
    
    x_train = data['train_images']
    y_train = data['train_labels'].flatten()
    x_test = data['test_images']
    y_test = data['test_labels'].flatten()
    
    # Resize if needed
    if needs_resize:
        from skimage.transform import resize
        print(f"🔄 Resizing to {resolution}x{resolution}")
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
    print(f"   Classes: {np.unique(y_train)} | Distribution: {np.bincount(y_train)}")
    
    return x_train, y_train, x_test, y_test


# ============================================================================
# CNN MODEL - Lightweight Architecture
# ============================================================================

class LightCNN(nn.Module):
    """
    Lightweight CNN for BreastMNIST classification.
    
    Architecture inspired by MedMNIST benchmarks but smaller for fair comparison
    with quantum models (quantum has only 51 parameters).
    
    This version: ~14K parameters (still 274x more than quantum!)
    """
    
    def __init__(self, input_size=28, num_classes=2):
        super(LightCNN, self).__init__()
        
        self.input_size = input_size
        
        # Convolutional layers
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(8)
        self.pool1 = nn.MaxPool2d(2, 2)  # /2
        
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(16)
        self.pool2 = nn.MaxPool2d(2, 2)  # /2
        
        # Calculate flattened size after convolutions
        self.flat_size = 16 * (input_size // 4) * (input_size // 4)
        
        # Fully connected layers
        self.fc1 = nn.Linear(self.flat_size, 32)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(32, num_classes)
        
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Conv block 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.pool1(x)
        
        # Conv block 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        x = self.pool2(x)
        
        # Flatten
        x = x.view(x.size(0), -1)
        
        # FC layers
        x = self.fc1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x
    
    def count_parameters(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ============================================================================
# TRAINING
# ============================================================================

def train_cnn(x_train, y_train, x_test, y_test, 
              resolution=28,
              gpu_id=0,
              experiment=None):
    """Train classical CNN."""
    
    device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
    
    print(f"\n{'='*80}")
    print(f"🚀 Training Classical CNN @ {resolution}x{resolution} | GPU {gpu_id}")
    print(f"   Device: {device}")
    print(f"   Epochs: {NUM_EPOCHS} | LR: {LEARNING_RATE} | Batch: {BATCH_SIZE}")
    print(f"   Training samples: {len(x_train)} | Test samples: {len(x_test)}")
    print(f"   Early Stopping: Patience {EARLY_STOPPING_PATIENCE} epochs")
    print(f"{'='*80}\n")
    
    # Create datasets and dataloaders
    train_dataset = BreastMNISTDataset(x_train, y_train)
    test_dataset = BreastMNISTDataset(x_test, y_test)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    # Initialize model
    model = LightCNN(input_size=resolution, num_classes=2).to(device)
    num_params = model.count_parameters()
    print(f"📊 Model Parameters: {num_params:,}")
    print(f"   (Quantum QCNN has 51 params - this is {num_params/51:.1f}× larger)\n")
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, 
                                                      patience=5, verbose=True)
    
    # Early stopping variables
    best_test_auc = 0.0
    best_model_state = None
    patience_counter = 0
    
    history = {
        'train_loss': [], 'train_acc': [], 
        'test_loss': [], 'test_acc': [], 'test_auc': [],
        'test_precision': [], 'test_recall': [], 'test_f1': [],
        'epoch_times': []
    }
    
    # Training loop
    for epoch in range(NUM_EPOCHS):
        epoch_start = datetime.now()
        
        # Training phase
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{NUM_EPOCHS}", leave=True)
        for images, labels in pbar:
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()
            
            pbar.set_postfix({'loss': f'{loss.item():.4f}', 
                            'acc': f'{100 * train_correct / train_total:.2f}%'})
        
        train_loss /= len(train_loader)
        train_acc = train_correct / train_total
        
        # Validation phase
        model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        all_labels = []
        all_predictions = []
        all_probs = []
        
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                test_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
                
                # For AUC calculation
                probs = torch.softmax(outputs, dim=1)[:, 1]  # Probability of class 1
                all_labels.extend(labels.cpu().numpy())
                all_predictions.extend(predicted.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
        
        test_loss /= len(test_loader)
        test_acc = test_correct / test_total
        
        # Calculate metrics
        test_auc = roc_auc_score(all_labels, all_probs)
        test_precision, test_recall, test_f1, _ = precision_recall_fscore_support(
            all_labels, all_predictions, average='binary', zero_division=0
        )
        
        epoch_time = (datetime.now() - epoch_start).total_seconds()
        
        # Update learning rate
        scheduler.step(test_auc)
        
        # Save history
        history['train_loss'].append(float(train_loss))
        history['train_acc'].append(float(train_acc))
        history['test_loss'].append(float(test_loss))
        history['test_acc'].append(float(test_acc))
        history['test_auc'].append(float(test_auc))
        history['test_precision'].append(float(test_precision))
        history['test_recall'].append(float(test_recall))
        history['test_f1'].append(float(test_f1))
        history['epoch_times'].append(float(epoch_time))
        
        # Early stopping check
        if test_auc > best_test_auc:
            best_test_auc = test_auc
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            print(f"Epoch {epoch+1}/{NUM_EPOCHS} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
                  f"Test Loss: {test_loss:.4f} Acc: {test_acc:.3f} AUC: {test_auc:.3f} ⭐ NEW BEST | "
                  f"Time: {epoch_time:.1f}s")
        else:
            patience_counter += 1
            print(f"Epoch {epoch+1}/{NUM_EPOCHS} | "
                  f"Train Loss: {train_loss:.4f} Acc: {train_acc:.3f} | "
                  f"Test Loss: {test_loss:.4f} Acc: {test_acc:.3f} AUC: {test_auc:.3f} | "
                  f"Time: {epoch_time:.1f}s | Patience: {patience_counter}/{EARLY_STOPPING_PATIENCE}")
        
        # Log to CometML
        if experiment:
            experiment.log_metric('train_loss', train_loss, epoch=epoch)
            experiment.log_metric('train_accuracy', train_acc, epoch=epoch)
            experiment.log_metric('test_loss', test_loss, epoch=epoch)
            experiment.log_metric('test_accuracy', test_acc, epoch=epoch)
            experiment.log_metric('test_auc', test_auc, epoch=epoch)
            experiment.log_metric('test_precision', test_precision, epoch=epoch)
            experiment.log_metric('test_recall', test_recall, epoch=epoch)
            experiment.log_metric('test_f1', test_f1, epoch=epoch)
            experiment.log_metric('epoch_time', epoch_time, epoch=epoch)
            experiment.log_metric('best_test_auc', best_test_auc, epoch=epoch)
        
        # Early stopping
        if patience_counter >= EARLY_STOPPING_PATIENCE:
            print(f"\n🛑 Early stopping triggered! No improvement for {EARLY_STOPPING_PATIENCE} epochs.")
            print(f"   Best Test AUC: {best_test_auc:.4f}")
            break
    
    # Load best model
    model.load_state_dict(best_model_state)
    print(f"\n✅ Training completed. Best Test AUC: {best_test_auc:.4f}")
    
    return model, history


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_cnn(model, x_test, y_test, device, resolution=28):
    """Evaluate CNN on test set."""
    
    print(f"\n📊 Evaluating Classical CNN @ {resolution}x{resolution} on full test set...")
    
    model.eval()
    test_dataset = BreastMNISTDataset(x_test, y_test)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)
    
    all_labels = []
    all_predictions = []
    all_probs = []
    
    with torch.no_grad():
        for images, labels in tqdm(test_loader, desc="Testing"):
            images = images.to(device)
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1)[:, 1]
            _, predicted = torch.max(outputs.data, 1)
            
            all_labels.extend(labels.cpu().numpy())
            all_predictions.extend(predicted.cpu().numpy())
            all_probs.extend(probs.cpu().numpy())
    
    all_labels = np.array(all_labels)
    all_predictions = np.array(all_predictions)
    all_probs = np.array(all_probs)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_predictions, average='binary', zero_division=0
    )
    fpr, tpr, _ = roc_curve(all_labels, all_probs)
    roc_auc = auc(fpr, tpr)
    cm = confusion_matrix(all_labels, all_predictions)
    
    metrics = {
        'accuracy': float(accuracy),
        'precision': float(precision),
        'recall': float(recall),
        'f1': float(f1),
        'roc_auc': float(roc_auc)
    }
    
    print(f"✅ Accuracy: {accuracy:.4f} | Precision: {precision:.4f} | "
          f"Recall: {recall:.4f} | F1: {f1:.4f} | ROC AUC: {roc_auc:.4f}")
    
    return metrics, (fpr, tpr, roc_auc), cm


# ============================================================================
# PLOTTING
# ============================================================================

def plot_roc_curve(fpr, tpr, roc_auc, resolution, save_path):
    """Plot ROC curve."""
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, linewidth=2, label=f'ROC (AUC = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - Classical CNN @ {resolution}x{resolution}')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


def plot_confusion_matrix(cm, resolution, save_path):
    """Plot confusion matrix."""
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign', 'Malignant'],
                yticklabels=['Benign', 'Malignant'])
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title(f'Confusion Matrix - Classical CNN @ {resolution}x{resolution}')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()


# ============================================================================
# MAIN
# ============================================================================

def train_single_config(resolution, gpu_id=0):
    """Train classical CNN for single resolution."""
    
    print(f"\n{'='*80}")
    print(f"🔧 Starting Classical CNN: {resolution}x{resolution} on GPU {gpu_id}")
    print(f"{'='*80}")
    
    # Load data
    x_train, y_train, x_test, y_test = load_breastmnist_data(resolution)
    
    device = torch.device(f'cuda:{gpu_id}' if torch.cuda.is_available() else 'cpu')
    
    # CometML
    experiment = None
    if COMET_AVAILABLE:
        try:
            experiment = Experiment(
                project_name="Quantum", 
                workspace=os.getenv("COMET_WORKSPACE", "quantum-hackathon")
            )
            experiment.set_name(f"ClassicalCNN_{resolution}x{resolution}")
            experiment.add_tag("classical")
            experiment.add_tag(f"{resolution}x{resolution}")
            experiment.log_parameters({
                'model_type': 'classical_cnn',
                'resolution': resolution,
                'train_samples': len(x_train),
                'test_samples': len(x_test),
                'epochs': NUM_EPOCHS,
                'learning_rate': LEARNING_RATE,
                'batch_size': BATCH_SIZE,
                'early_stopping_patience': EARLY_STOPPING_PATIENCE,
                'gpu_id': gpu_id
            })
        except:
            experiment = None
    
    # Train
    model, history = train_cnn(
        x_train, y_train, x_test, y_test,
        resolution=resolution,
        gpu_id=gpu_id,
        experiment=experiment
    )
    
    # Evaluate
    metrics, roc_data, cm = evaluate_cnn(model, x_test, y_test, device, resolution)
    
    # Save results
    results_dir = f"results/classical_cnn_{resolution}x{resolution}"
    os.makedirs(results_dir, exist_ok=True)
    
    # Save model
    torch.save(model.state_dict(), f"{results_dir}/model.pth")
    
    # Save metrics and history
    with open(f"{results_dir}/metrics.json", 'w') as f:
        json.dump(metrics, f, indent=2)
    with open(f"{results_dir}/history.json", 'w') as f:
        json.dump(history, f, indent=2)
    
    # Save plots
    fpr, tpr, roc_auc = roc_data
    plot_roc_curve(fpr, tpr, roc_auc, resolution, f"{results_dir}/roc_curve.png")
    plot_confusion_matrix(cm, resolution, f"{results_dir}/confusion_matrix.png")
    
    # Log to CometML
    if experiment:
        experiment.log_metrics(metrics)
        experiment.log_confusion_matrix(matrix=cm, labels=['Benign', 'Malignant'])
        experiment.log_image(f"{results_dir}/roc_curve.png")
        experiment.log_image(f"{results_dir}/confusion_matrix.png")
        experiment.end()
    
    print(f"✅ Completed Classical CNN: {resolution}x{resolution}")
    print(f"   Final Test AUC: {metrics['roc_auc']:.4f}")
    print(f"   Results saved to: {results_dir}/")
    
    return {'resolution': resolution, 'metrics': metrics}


def main():
    parser = argparse.ArgumentParser(description='Train Classical CNN baseline on BreastMNIST')
    parser.add_argument('--resolutions', nargs='+', type=int,
                       default=[8, 16, 28, 64, 128, 224],
                       help='Resolutions to train on')
    parser.add_argument('--gpu', type=int, default=0,
                       help='GPU ID to use')
    
    args = parser.parse_args()
    
    print("="*80)
    print("🎯 Classical CNN Baseline Training")
    print("="*80)
    print(f"Resolutions: {args.resolutions}")
    print(f"GPU: {args.gpu}")
    print(f"Hyperparameters:")
    print(f"  • Batch Size: {BATCH_SIZE}")
    print(f"  • Epochs: {NUM_EPOCHS}")
    print(f"  • Learning Rate: {LEARNING_RATE}")
    print(f"  • Early Stopping Patience: {EARLY_STOPPING_PATIENCE}")
    print("="*80)
    
    results = []
    for resolution in args.resolutions:
        result = train_single_config(resolution, gpu_id=args.gpu)
        results.append(result)
    
    print("\n" + "="*80)
    print(f"✅ Completed all {len(results)} resolutions")
    print("="*80)
    
    # Summary
    print("\nSummary of Results:")
    print(f"{'Resolution':<12} {'Accuracy':<12} {'AUC':<12} {'F1':<12}")
    print("-" * 48)
    for r in results:
        res = r['resolution']
        m = r['metrics']
        print(f"{res}x{res:<8} {m['accuracy']:.4f}       {m['roc_auc']:.4f}       {m['f1']:.4f}")
    
    # Save summary
    with open('results/classical_cnn_summary.json', 'w') as f:
        json.dump({'results': results}, f, indent=2)
    
    print(f"\n💾 Summary saved to: results/classical_cnn_summary.json")


if __name__ == '__main__':
    main()
