"""
Utility Functions untuk FL IoT

Fungsi-fungsi pendukung untuk:
- Configuration loading
- Seed setting
- Data preparation
- Visualization
"""

import os
import yaml
import random
import numpy as np
import torch
from typing import Dict, Any, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns


def load_config(config_path: str) -> Dict[str, Any]:
    """
    Load konfigurasi dari YAML file
    
    Args:
        config_path: Path ke config file
        
    Returns:
        Dictionary konfigurasi
    """
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def set_seed(seed: int):
    """
    Set random seed untuk reproducibility
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def prepare_mnist_data() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Prepare MNIST dataset untuk FL experiments
    
    Returns:
        Tuple of (x_train, y_train, x_test, y_test)
    """
    try:
        from torchvision import datasets, transforms
        
        transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        # Download and load data
        train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
        test_dataset = datasets.MNIST('./data', train=False, transform=transform)
        
        # Convert to numpy
        x_train = train_dataset.data.numpy().astype(np.float32)
        y_train = train_dataset.targets.numpy()
        x_test = test_dataset.data.numpy().astype(np.float32)
        y_test = test_dataset.targets.numpy()
        
        # Normalize and reshape
        x_train = x_train / 255.0
        x_test = x_test / 255.0
        
        # Add channel dimension
        x_train = np.expand_dims(x_train, axis=1)
        x_test = np.expand_dims(x_test, axis=1)
        
        return x_train, y_train, x_test, y_test
        
    except ImportError:
        print("torchvision not available, generating synthetic data")
        return generate_synthetic_data()


def generate_synthetic_data(
    n_train: int = 5000,
    n_test: int = 1000,
    n_classes: int = 10,
    image_size: int = 28
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Generate synthetic data untuk testing
    
    Args:
        n_train: Number of training samples
        n_test: Number of test samples
        n_classes: Number of classes
        image_size: Image dimensions
        
    Returns:
        Tuple of (x_train, y_train, x_test, y_test)
    """
    # Generate training data
    x_train = np.random.randn(n_train, 1, image_size, image_size).astype(np.float32)
    y_train = np.random.randint(0, n_classes, n_train)
    
    # Generate test data
    x_test = np.random.randn(n_test, 1, image_size, image_size).astype(np.float32)
    y_test = np.random.randint(0, n_classes, n_test)
    
    # Make data slightly more realistic by adding class-specific patterns
    for i in range(n_classes):
        train_mask = y_train == i
        test_mask = y_test == i
        
        # Add class-specific pattern
        pattern = np.random.randn(1, image_size, image_size).astype(np.float32) * 0.5
        x_train[train_mask] += pattern
        x_test[test_mask] += pattern
        
    return x_train, y_train, x_test, y_test


def generate_sensor_data(
    n_samples: int = 5000,
    n_features: int = 100,
    n_classes: int = 5,
    noise_level: float = 0.1
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Generate synthetic sensor data untuk IoT classification
    
    Args:
        n_samples: Number of samples
        n_features: Number of sensor features
        n_classes: Number of activity classes
        noise_level: Noise level in data
        
    Returns:
        Tuple of (x, y)
    """
    x = np.zeros((n_samples, n_features), dtype=np.float32)
    y = np.random.randint(0, n_classes, n_samples)
    
    # Generate class-specific patterns
    class_patterns = np.random.randn(n_classes, n_features).astype(np.float32)
    
    for i in range(n_samples):
        # Base pattern from class
        x[i] = class_patterns[y[i]]
        # Add noise
        x[i] += np.random.randn(n_features).astype(np.float32) * noise_level
        
    return x, y


def plot_training_history(
    history: Dict[str, Any],
    save_path: Optional[str] = None
):
    """
    Plot training history curves
    
    Args:
        history: Training history dictionary
        save_path: Optional path to save plot
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot test accuracy
    ax = axes[0, 0]
    if 'test_accuracy' in history and history['test_accuracy']:
        ax.plot(history['test_accuracy'], 'b-', linewidth=2)
        ax.set_xlabel('Evaluation Round')
        ax.set_ylabel('Accuracy')
        ax.set_title('Test Accuracy over FL Rounds')
        ax.grid(True, alpha=0.3)
    
    # Plot test loss
    ax = axes[0, 1]
    if 'test_loss' in history and history['test_loss']:
        ax.plot(history['test_loss'], 'r-', linewidth=2)
        ax.set_xlabel('Evaluation Round')
        ax.set_ylabel('Loss')
        ax.set_title('Test Loss over FL Rounds')
        ax.grid(True, alpha=0.3)
    
    # Plot training loss per round
    ax = axes[1, 0]
    if 'rounds' in history:
        losses = [r['avg_loss'] for r in history['rounds']]
        ax.plot(losses, 'g-', linewidth=2)
        ax.set_xlabel('Round')
        ax.set_ylabel('Average Training Loss')
        ax.set_title('Client Training Loss per Round')
        ax.grid(True, alpha=0.3)
    
    # Plot communication cost
    ax = axes[1, 1]
    if 'communication_cost' in history:
        ax.plot(history['communication_cost'], 'm-', linewidth=2)
        ax.set_xlabel('Round')
        ax.set_ylabel('Cumulative Communication (MB)')
        ax.set_title('Communication Cost Over Time')
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Training history plot saved to {save_path}")
    else:
        plt.show()
        
    plt.close()


def plot_client_data_distribution(
    client_stats: list,
    save_path: Optional[str] = None
):
    """
    Visualize data distribution across clients
    
    Args:
        client_stats: List of client data statistics
        save_path: Optional path to save plot
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Samples per client
    ax = axes[0]
    samples = [s['num_samples'] for s in client_stats]
    ax.bar(range(len(samples)), samples, color='steelblue', alpha=0.8)
    ax.set_xlabel('Client ID')
    ax.set_ylabel('Number of Samples')
    ax.set_title('Data Samples per Client')
    ax.axhline(y=np.mean(samples), color='red', linestyle='--', label=f'Mean: {np.mean(samples):.0f}')
    ax.legend()
    
    # Class distribution heatmap
    ax = axes[1]
    all_classes = set()
    for s in client_stats:
        all_classes.update(s.get('label_distribution', {}).keys())
    all_classes = sorted(all_classes)
    
    matrix = np.zeros((len(client_stats), len(all_classes)))
    for i, s in enumerate(client_stats):
        dist = s.get('label_distribution', {})
        for j, c in enumerate(all_classes):
            matrix[i, j] = dist.get(c, 0)
            
    sns.heatmap(matrix, ax=ax, cmap='YlOrRd', 
                xticklabels=[str(c) for c in all_classes],
                yticklabels=[f'Client {i}' for i in range(len(client_stats))],
                annot=True, fmt='.0f', cbar_kws={'label': 'Samples'})
    ax.set_xlabel('Class')
    ax.set_ylabel('Client')
    ax.set_title('Class Distribution per Client (Non-IID Visualization)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Client distribution plot saved to {save_path}")
    else:
        plt.show()
        
    plt.close()


def plot_comparison(
    fl_results: Dict[str, Any],
    centralized_results: Dict[str, Any],
    save_path: Optional[str] = None
):
    """
    Plot perbandingan FL vs Centralized training
    
    Args:
        fl_results: Results from FL training
        centralized_results: Results from centralized training
        save_path: Optional path to save plot
    """
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    # Accuracy comparison
    ax = axes[0]
    methods = ['Federated\nLearning', 'Centralized\nTraining']
    accuracies = [fl_results['final_accuracy'], centralized_results['final_accuracy']]
    colors = ['#3498db', '#e74c3c']
    bars = ax.bar(methods, accuracies, color=colors, alpha=0.8)
    ax.set_ylabel('Final Accuracy')
    ax.set_title('Accuracy Comparison')
    ax.set_ylim(0, 1)
    for bar, acc in zip(bars, accuracies):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                f'{acc:.2%}', ha='center', fontsize=12, fontweight='bold')
    
    # Training curves
    ax = axes[1]
    fl_acc = fl_results['training_history']['test_accuracy']
    cent_acc = centralized_results['training_history']['test_accuracy']
    ax.plot(fl_acc, 'b-', linewidth=2, label='Federated Learning')
    ax.plot(cent_acc, 'r--', linewidth=2, label='Centralized')
    ax.set_xlabel('Evaluation Point')
    ax.set_ylabel('Accuracy')
    ax.set_title('Training Convergence')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Communication cost (FL only)
    ax = axes[2]
    comm_cost = fl_results.get('total_communication_cost_mb', 0)
    data_size = centralized_results.get('total_data_transferred_mb', comm_cost * 2)
    
    ax.bar(['FL Communication', 'Centralized Data\nTransfer'], 
           [comm_cost, data_size], color=['#3498db', '#e74c3c'], alpha=0.8)
    ax.set_ylabel('Data Transfer (MB)')
    ax.set_title('Communication/Data Transfer Cost')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Comparison plot saved to {save_path}")
    else:
        plt.show()
        
    plt.close()


class ProgressTracker:
    """
    Track dan log training progress
    """
    
    def __init__(self, total_rounds: int):
        self.total_rounds = total_rounds
        self.current_round = 0
        self.metrics_history = []
        
    def update(self, metrics: Dict[str, Any]):
        """Update progress dengan metrics baru"""
        self.current_round += 1
        self.metrics_history.append({
            'round': self.current_round,
            **metrics
        })
        
    def get_summary(self) -> Dict[str, Any]:
        """Get summary of training progress"""
        if not self.metrics_history:
            return {}
            
        return {
            'total_rounds': self.total_rounds,
            'completed_rounds': self.current_round,
            'progress_percentage': (self.current_round / self.total_rounds) * 100,
            'best_accuracy': max((m.get('accuracy', 0) for m in self.metrics_history), default=0),
            'final_loss': self.metrics_history[-1].get('loss', None) if self.metrics_history else None
        }


if __name__ == "__main__":
    print("Testing utilities...")
    
    # Test seed setting
    set_seed(42)
    print(f"Random sample after seeding: {np.random.random()}")
    
    # Test synthetic data generation
    x_train, y_train, x_test, y_test = generate_synthetic_data(n_train=1000, n_test=200)
    print(f"\nGenerated data shapes:")
    print(f"  x_train: {x_train.shape}")
    print(f"  y_train: {y_train.shape}")
    print(f"  x_test: {x_test.shape}")
    print(f"  y_test: {y_test.shape}")
    
    # Test sensor data
    x_sensor, y_sensor = generate_sensor_data(n_samples=500)
    print(f"\nSensor data shapes:")
    print(f"  x: {x_sensor.shape}")
    print(f"  y: {y_sensor.shape}")
