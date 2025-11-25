"""
Centralized Training Baseline

Implementasi centralized training untuk perbandingan dengan FL.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import time
from typing import Dict, Any, List
from tqdm import tqdm

from .models import create_model


class CentralizedTrainer:
    """
    Centralized Training Baseline
    
    Training tradisional dimana semua data dikumpulkan di server.
    Digunakan sebagai baseline untuk membandingkan dengan FL.
    """
    
    def __init__(
        self,
        model_config: Dict[str, Any],
        device: str = 'cpu',
        learning_rate: float = 0.01,
        batch_size: int = 32
    ):
        self.device = torch.device(device)
        self.model_config = model_config
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        
        # Initialize model
        self.model = create_model(**model_config).to(self.device)
        
        # Training components
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=learning_rate,
            momentum=0.9
        )
        
        # History
        self.training_history = {
            'train_loss': [],
            'test_accuracy': [],
            'test_loss': []
        }
        
    def train(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        x_test: np.ndarray,
        y_test: np.ndarray,
        num_epochs: int,
        eval_frequency: int = 1,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Train model secara centralized
        
        Args:
            x_train: Training features
            y_train: Training labels
            x_test: Test features
            y_test: Test labels
            num_epochs: Number of training epochs
            eval_frequency: Evaluate every N epochs
            verbose: Print progress
            
        Returns:
            Training results and history
        """
        # Prepare data loaders
        x_tensor = torch.FloatTensor(x_train)
        y_tensor = torch.LongTensor(y_train)
        train_dataset = TensorDataset(x_tensor, y_tensor)
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True
        )
        
        start_time = time.time()
        
        iterator = tqdm(range(num_epochs), desc="Centralized Training") if verbose else range(num_epochs)
        
        for epoch in iterator:
            self.model.train()
            epoch_losses = []
            
            for batch_idx, (data, target) in enumerate(train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                loss.backward()
                self.optimizer.step()
                
                epoch_losses.append(loss.item())
                
            avg_loss = np.mean(epoch_losses)
            self.training_history['train_loss'].append(avg_loss)
            
            # Evaluation
            if (epoch + 1) % eval_frequency == 0:
                eval_metrics = self.evaluate(x_test, y_test)
                self.training_history['test_accuracy'].append(eval_metrics['accuracy'])
                self.training_history['test_loss'].append(eval_metrics['loss'])
                
                if verbose:
                    tqdm.write(
                        f"Epoch {epoch + 1}/{num_epochs} - "
                        f"Train Loss: {avg_loss:.4f}, "
                        f"Test Acc: {eval_metrics['accuracy']:.4f}"
                    )
                    
        total_time = time.time() - start_time
        
        # Final evaluation
        final_metrics = self.evaluate(x_test, y_test)
        
        # Calculate data transfer (for comparison)
        # In centralized, all data is transferred once
        data_size_bytes = x_train.nbytes + y_train.nbytes
        
        return {
            'training_history': self.training_history,
            'final_accuracy': final_metrics['accuracy'],
            'final_loss': final_metrics['loss'],
            'total_epochs': num_epochs,
            'total_time': total_time,
            'total_data_transferred_mb': data_size_bytes / (1024 * 1024)
        }
    
    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """Evaluate model on test data"""
        self.model.eval()
        
        x_tensor = torch.FloatTensor(x_test).to(self.device)
        y_tensor = torch.LongTensor(y_test).to(self.device)
        
        with torch.no_grad():
            output = self.model(x_tensor)
            loss = self.criterion(output, y_tensor).item()
            pred = output.argmax(dim=1)
            correct = pred.eq(y_tensor).sum().item()
            accuracy = correct / len(y_test)
            
        return {
            'accuracy': accuracy,
            'loss': loss
        }


def run_comparison_experiment(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    model_config: Dict[str, Any],
    num_clients: int = 10,
    fl_rounds: int = 50,
    centralized_epochs: int = 50,
    local_epochs: int = 5,
    data_distribution: str = 'iid',
    verbose: bool = True
) -> Dict[str, Any]:
    """
    Run comparison experiment between FL and Centralized training
    
    Args:
        x_train, y_train: Training data
        x_test, y_test: Test data
        model_config: Model configuration
        num_clients: Number of FL clients
        fl_rounds: Number of FL rounds
        centralized_epochs: Number of centralized epochs
        local_epochs: Local epochs per FL round
        data_distribution: 'iid' or 'non_iid'
        verbose: Print progress
        
    Returns:
        Comparison results
    """
    from .client import IoTClientManager
    from .server import FederatedServer
    from .utils import set_seed
    
    set_seed(42)
    
    results = {}
    
    # ==========================================
    # Centralized Training
    # ==========================================
    if verbose:
        print("\n" + "=" * 50)
        print("CENTRALIZED TRAINING")
        print("=" * 50)
        
    centralized_trainer = CentralizedTrainer(
        model_config=model_config,
        learning_rate=0.01,
        batch_size=32
    )
    
    centralized_results = centralized_trainer.train(
        x_train, y_train, x_test, y_test,
        num_epochs=centralized_epochs,
        verbose=verbose
    )
    
    results['centralized'] = centralized_results
    
    # ==========================================
    # Federated Learning
    # ==========================================
    if verbose:
        print("\n" + "=" * 50)
        print("FEDERATED LEARNING")
        print("=" * 50)
        
    # Reset seed for fair comparison
    set_seed(42)
    
    # Create client manager
    client_manager = IoTClientManager(
        num_clients=num_clients,
        model_config=model_config,
        learning_rate=0.01,
        local_epochs=local_epochs,
        batch_size=32
    )
    
    # Distribute data
    if data_distribution == 'iid':
        client_manager.distribute_data_iid(x_train, y_train)
    else:
        client_manager.distribute_data_non_iid(x_train, y_train)
        
    # Create server
    fl_server = FederatedServer(
        model_config=model_config,
        aggregation_method='fedavg'
    )
    
    # Run FL training
    fl_results = fl_server.run_federated_training(
        clients=client_manager.clients,
        num_rounds=fl_rounds,
        x_test=x_test,
        y_test=y_test,
        client_fraction=0.5,
        eval_frequency=1,
        verbose=verbose
    )
    
    results['federated'] = fl_results
    
    # ==========================================
    # Comparison Summary
    # ==========================================
    if verbose:
        print("\n" + "=" * 50)
        print("COMPARISON SUMMARY")
        print("=" * 50)
        
        print(f"\n📊 Final Accuracy:")
        print(f"  Centralized: {centralized_results['final_accuracy']:.4f}")
        print(f"  Federated:   {fl_results['final_accuracy']:.4f}")
        
        accuracy_diff = fl_results['final_accuracy'] - centralized_results['final_accuracy']
        print(f"  Difference:  {accuracy_diff:+.4f} ({accuracy_diff/centralized_results['final_accuracy']*100:+.2f}%)")
        
        print(f"\n📡 Communication/Data Transfer:")
        print(f"  Centralized: {centralized_results['total_data_transferred_mb']:.2f} MB (one-time)")
        print(f"  Federated:   {fl_results['total_communication_cost_mb']:.2f} MB (cumulative)")
        
        print(f"\n⏱️ Training Time:")
        print(f"  Centralized: {centralized_results['total_time']:.2f}s")
        
    results['summary'] = {
        'centralized_accuracy': centralized_results['final_accuracy'],
        'fl_accuracy': fl_results['final_accuracy'],
        'accuracy_gap': abs(centralized_results['final_accuracy'] - fl_results['final_accuracy']),
        'centralized_data_mb': centralized_results['total_data_transferred_mb'],
        'fl_communication_mb': fl_results['total_communication_cost_mb'],
        'data_distribution': data_distribution
    }
    
    return results


if __name__ == "__main__":
    from .utils import generate_synthetic_data, set_seed
    
    print("Running Centralized vs FL Comparison...")
    
    set_seed(42)
    
    # Generate data
    x_train, y_train, x_test, y_test = generate_synthetic_data(
        n_train=5000, n_test=1000
    )
    
    # Model config
    model_config = {
        'model_type': 'cnn',
        'input_channels': 1,
        'num_classes': 10
    }
    
    # Run comparison
    results = run_comparison_experiment(
        x_train, y_train, x_test, y_test,
        model_config=model_config,
        num_clients=10,
        fl_rounds=20,
        centralized_epochs=20,
        local_epochs=2,
        data_distribution='iid'
    )
