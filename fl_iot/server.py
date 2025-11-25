"""
Federated Learning Server

Implementasi server-side FL yang menangani:
- Global model management
- Client coordination
- Model aggregation
- Training round orchestration
"""

import torch
import copy
import time
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from tqdm import tqdm

from .models import create_model
from .aggregation import create_aggregator, BaseAggregator
from .client import IoTClient, IoTClientManager


class FederatedServer:
    """
    Federated Learning Server
    
    Server pusat yang mengkoordinasikan training di distributed IoT clients.
    
    Responsibilities:
    1. Menginisialisasi dan mengelola global model
    2. Koordinasi training rounds
    3. Client selection
    4. Model aggregation
    5. Evaluation dan monitoring
    
    FL Protocol:
    1. Server broadcast global model ke selected clients
    2. Clients train locally dengan data mereka
    3. Clients kirim model updates ke server
    4. Server aggregate updates menjadi new global model
    5. Repeat sampai convergence
    """
    
    def __init__(
        self,
        model_config: Dict[str, Any],
        aggregation_method: str = 'fedavg',
        device: str = 'cpu',
        **aggregator_kwargs
    ):
        self.device = torch.device(device)
        self.model_config = model_config
        
        # Initialize global model
        self.global_model = create_model(**model_config).to(self.device)
        
        # Initialize aggregator
        self.aggregator = create_aggregator(aggregation_method, **aggregator_kwargs)
        self.aggregation_method = aggregation_method
        
        # Training history
        self.round_history: List[Dict[str, Any]] = []
        self.total_communication_cost = 0
        
    def get_global_params(self) -> Dict[str, torch.Tensor]:
        """Get current global model parameters"""
        return copy.deepcopy(self.global_model.state_dict())
    
    def set_global_params(self, params: Dict[str, torch.Tensor]):
        """Set global model parameters"""
        self.global_model.load_state_dict(params)
        
    def train_round(
        self,
        clients: List[IoTClient],
        client_fraction: float = 1.0,
        proximal_mu: float = 0.0
    ) -> Dict[str, Any]:
        """
        Execute satu round of federated training
        
        Process:
        1. Select participating clients
        2. Broadcast global model
        3. Clients perform local training
        4. Collect client updates
        5. Aggregate into new global model
        
        Args:
            clients: List of all available clients
            client_fraction: Fraction of clients to select per round
            proximal_mu: FedProx proximal coefficient
            
        Returns:
            Round statistics and metrics
        """
        round_start = time.time()
        
        # Client selection
        n_clients = max(1, int(len(clients) * client_fraction))
        selected_indices = np.random.choice(len(clients), n_clients, replace=False)
        selected_clients = [clients[i] for i in selected_indices]
        
        # Get current global params
        global_params = self.get_global_params()
        
        # Local training on selected clients
        client_updates = []
        total_comm_cost = 0
        
        for client in selected_clients:
            # Client performs local training
            update = client.local_train(
                global_params=global_params,
                proximal_mu=proximal_mu
            )
            client_updates.append(update)
            total_comm_cost += update['communication_cost_bytes']
            
        # Aggregate updates
        new_global_params = self.aggregator.aggregate(client_updates, global_params)
        self.set_global_params(new_global_params)
        
        # Communication cost (download + upload)
        # Each client downloads global model and uploads local update
        model_size = sum(p.numel() * 4 for p in global_params.values())
        total_comm_cost += n_clients * model_size  # Download cost
        self.total_communication_cost += total_comm_cost
        
        round_time = time.time() - round_start
        
        # Compile round statistics
        round_stats = {
            'num_clients': n_clients,
            'client_ids': [c.client_id for c in selected_clients],
            'avg_loss': np.mean([u['training_loss'] for u in client_updates]),
            'avg_training_time': np.mean([u['training_time'] for u in client_updates]),
            'total_samples': sum(u['num_samples'] for u in client_updates),
            'round_time': round_time,
            'communication_cost_mb': total_comm_cost / (1024 * 1024),
            'cumulative_comm_cost_mb': self.total_communication_cost / (1024 * 1024)
        }
        
        self.round_history.append(round_stats)
        
        return round_stats
    
    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluate global model on test data
        
        Args:
            x_test: Test features
            y_test: Test labels
            
        Returns:
            Evaluation metrics (accuracy, loss)
        """
        self.global_model.eval()
        
        x_tensor = torch.FloatTensor(x_test).to(self.device)
        y_tensor = torch.LongTensor(y_test).to(self.device)
        
        with torch.no_grad():
            output = self.global_model(x_tensor)
            criterion = torch.nn.CrossEntropyLoss()
            loss = criterion(output, y_tensor).item()
            pred = output.argmax(dim=1)
            correct = pred.eq(y_tensor).sum().item()
            accuracy = correct / len(y_test)
            
        return {
            'accuracy': accuracy,
            'loss': loss
        }
    
    def run_federated_training(
        self,
        clients: List[IoTClient],
        num_rounds: int,
        x_test: np.ndarray,
        y_test: np.ndarray,
        client_fraction: float = 1.0,
        proximal_mu: float = 0.0,
        eval_frequency: int = 1,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Run complete federated training process
        
        Args:
            clients: List of IoT clients
            num_rounds: Total training rounds
            x_test: Test features
            y_test: Test labels
            client_fraction: Fraction of clients per round
            proximal_mu: FedProx coefficient
            eval_frequency: Evaluate every N rounds
            verbose: Print progress
            
        Returns:
            Complete training history and final metrics
        """
        training_history = {
            'rounds': [],
            'test_accuracy': [],
            'test_loss': [],
            'communication_cost': []
        }
        
        iterator = tqdm(range(num_rounds), desc="FL Training") if verbose else range(num_rounds)
        
        for round_idx in iterator:
            # Execute training round
            round_stats = self.train_round(
                clients=clients,
                client_fraction=client_fraction,
                proximal_mu=proximal_mu
            )
            
            training_history['rounds'].append(round_stats)
            training_history['communication_cost'].append(
                self.total_communication_cost / (1024 * 1024)
            )
            
            # Evaluation
            if (round_idx + 1) % eval_frequency == 0:
                eval_metrics = self.evaluate(x_test, y_test)
                training_history['test_accuracy'].append(eval_metrics['accuracy'])
                training_history['test_loss'].append(eval_metrics['loss'])
                
                if verbose:
                    tqdm.write(
                        f"Round {round_idx + 1}/{num_rounds} - "
                        f"Loss: {round_stats['avg_loss']:.4f}, "
                        f"Test Acc: {eval_metrics['accuracy']:.4f}, "
                        f"Comm: {self.total_communication_cost/(1024*1024):.2f} MB"
                    )
                    
        # Final evaluation
        final_metrics = self.evaluate(x_test, y_test)
        
        return {
            'training_history': training_history,
            'final_accuracy': final_metrics['accuracy'],
            'final_loss': final_metrics['loss'],
            'total_rounds': num_rounds,
            'total_communication_cost_mb': self.total_communication_cost / (1024 * 1024),
            'aggregation_stats': self.aggregator.get_aggregation_stats()
        }
    
    def get_model_info(self) -> Dict[str, Any]:
        """Get information about the global model"""
        return {
            'model_type': self.model_config.get('model_type', 'unknown'),
            'num_parameters': sum(p.numel() for p in self.global_model.parameters()),
            'model_size_kb': sum(
                p.numel() * p.element_size() for p in self.global_model.parameters()
            ) / 1024,
            'aggregation_method': self.aggregation_method
        }


class AsyncFederatedServer(FederatedServer):
    """
    Asynchronous Federated Learning Server
    
    Variasi server yang mendukung asynchronous updates
    untuk menangani stragglers dan heterogeneous compute.
    """
    
    def __init__(
        self,
        model_config: Dict[str, Any],
        aggregation_method: str = 'fedavg',
        staleness_threshold: int = 5,
        alpha: float = 0.5,
        **kwargs
    ):
        super().__init__(model_config, aggregation_method, **kwargs)
        self.staleness_threshold = staleness_threshold
        self.alpha = alpha  # Staleness weighting factor
        self.update_buffer: List[Dict[str, Any]] = []
        self.current_version = 0
        
    def async_update(self, client_update: Dict[str, Any]) -> bool:
        """
        Process asynchronous update from a single client
        
        Args:
            client_update: Update from client with version info
            
        Returns:
            True if update was applied, False if rejected
        """
        # Check staleness
        update_version = client_update.get('model_version', 0)
        staleness = self.current_version - update_version
        
        if staleness > self.staleness_threshold:
            return False  # Reject stale update
            
        # Apply staleness weighting
        staleness_weight = self.alpha ** staleness
        
        # Get current global params
        global_params = self.get_global_params()
        client_params = client_update['model_params']
        
        # Weighted average with staleness adjustment
        for key in global_params.keys():
            global_params[key] = (1 - staleness_weight) * global_params[key] + \
                                 staleness_weight * client_params[key]
                                 
        self.set_global_params(global_params)
        self.current_version += 1
        
        return True


if __name__ == "__main__":
    print("Testing Federated Server...")
    
    # Create server
    model_config = {'model_type': 'cnn', 'input_channels': 1, 'num_classes': 10}
    server = FederatedServer(
        model_config=model_config,
        aggregation_method='fedavg'
    )
    
    print(f"Model info: {server.get_model_info()}")
    
    # Create test data
    x_test = np.random.randn(100, 1, 28, 28).astype(np.float32)
    y_test = np.random.randint(0, 10, 100)
    
    # Evaluate initial model
    metrics = server.evaluate(x_test, y_test)
    print(f"Initial accuracy: {metrics['accuracy']:.4f}")
