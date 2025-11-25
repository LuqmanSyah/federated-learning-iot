"""
Federated Aggregation Algorithms

Implementasi berbagai algoritma aggregation untuk Federated Learning:
- FedAvg: Weighted averaging berdasarkan jumlah samples
- FedProx: FedAvg dengan proximal term untuk heterogeneous data
- FedAvgM: FedAvg dengan momentum pada server
"""

import torch
import copy
import numpy as np
from typing import Dict, List, Any, Optional
from abc import ABC, abstractmethod


class BaseAggregator(ABC):
    """
    Base class untuk aggregation algorithms
    
    Setiap aggregator harus mengimplementasikan method aggregate()
    untuk menggabungkan model updates dari multiple clients.
    """
    
    def __init__(self):
        self.aggregation_history = []
        
    @abstractmethod
    def aggregate(
        self, 
        client_updates: List[Dict[str, Any]],
        global_params: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        Aggregate client updates into new global model
        
        Args:
            client_updates: List of client training results
            global_params: Current global model parameters
            
        Returns:
            New aggregated global model parameters
        """
        pass
    
    def get_aggregation_stats(self) -> Dict[str, Any]:
        """Get statistics about aggregation process"""
        return {
            'num_aggregations': len(self.aggregation_history),
            'history': self.aggregation_history
        }


class FedAvg(BaseAggregator):
    """
    Federated Averaging (FedAvg)
    
    Algoritma aggregation klasik dari McMahan et al. (2017).
    Melakukan weighted average berdasarkan jumlah samples per client.
    
    Formula:
    θ_global = Σ (n_k / n_total) * θ_k
    
    dimana:
    - θ_k: parameter model dari client k
    - n_k: jumlah samples di client k
    - n_total: total samples dari semua participating clients
    
    Kelebihan:
    - Simple dan efektif
    - Communication-efficient
    
    Kekurangan:
    - Dapat diverge pada non-IID data
    - Tidak menangani heterogeneous compute
    """
    
    def __init__(self):
        super().__init__()
        
    def aggregate(
        self, 
        client_updates: List[Dict[str, Any]],
        global_params: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        FedAvg aggregation
        
        Weighted average berdasarkan jumlah samples.
        """
        if len(client_updates) == 0:
            return global_params
            
        # Calculate total samples
        total_samples = sum(update['num_samples'] for update in client_updates)
        
        # Initialize aggregated params
        aggregated_params = {}
        
        # Get first client's params as template
        first_params = client_updates[0]['model_params']
        
        for key in first_params.keys():
            aggregated_params[key] = torch.zeros_like(first_params[key], dtype=torch.float32)
            
            # Weighted sum
            for update in client_updates:
                weight = update['num_samples'] / total_samples
                aggregated_params[key] += weight * update['model_params'][key].float()
                
        # Log aggregation
        self.aggregation_history.append({
            'num_clients': len(client_updates),
            'total_samples': total_samples,
            'avg_loss': np.mean([u['training_loss'] for u in client_updates])
        })
        
        return aggregated_params


class FedProx(BaseAggregator):
    """
    Federated Proximal (FedProx)
    
    Variasi FedAvg dengan proximal term untuk menangani
    heterogeneous data dan systems (Li et al., 2020).
    
    Modifikasi local objective:
    min_θ F_k(θ) + (μ/2)||θ - θ_global||²
    
    dimana μ adalah proximal coefficient.
    
    Kelebihan:
    - Lebih robust pada non-IID data
    - Handles partial work (clients bisa stop early)
    
    Kekurangan:
    - Membutuhkan tuning hyperparameter μ
    - Sedikit lebih lambat per iteration
    
    Note: Proximal term diaplikasikan di client-side training.
          Aggregation sama dengan FedAvg.
    """
    
    def __init__(self, mu: float = 0.01):
        super().__init__()
        self.mu = mu
        
    def aggregate(
        self, 
        client_updates: List[Dict[str, Any]],
        global_params: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        FedProx aggregation (sama dengan FedAvg di server-side)
        
        Proximal term sudah diapply di local training.
        """
        if len(client_updates) == 0:
            return global_params
            
        total_samples = sum(update['num_samples'] for update in client_updates)
        aggregated_params = {}
        first_params = client_updates[0]['model_params']
        
        for key in first_params.keys():
            aggregated_params[key] = torch.zeros_like(first_params[key], dtype=torch.float32)
            
            for update in client_updates:
                weight = update['num_samples'] / total_samples
                aggregated_params[key] += weight * update['model_params'][key].float()
                
        self.aggregation_history.append({
            'num_clients': len(client_updates),
            'total_samples': total_samples,
            'avg_loss': np.mean([u['training_loss'] for u in client_updates]),
            'mu': self.mu
        })
        
        return aggregated_params


class FedAvgM(BaseAggregator):
    """
    Federated Averaging with Momentum (FedAvgM)
    
    FedAvg dengan server-side momentum untuk akselerasi konvergensi
    (Hsu et al., 2019).
    
    Update rule:
    v_t = β * v_{t-1} + (θ_aggregated - θ_global)
    θ_global = θ_global + v_t
    
    dimana β adalah momentum coefficient.
    
    Kelebihan:
    - Konvergensi lebih cepat
    - Lebih smooth training curves
    
    Kekurangan:
    - Membutuhkan tuning momentum parameter
    - Server perlu menyimpan momentum buffer
    """
    
    def __init__(self, momentum: float = 0.9):
        super().__init__()
        self.momentum = momentum
        self.velocity: Optional[Dict[str, torch.Tensor]] = None
        
    def aggregate(
        self, 
        client_updates: List[Dict[str, Any]],
        global_params: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """
        FedAvgM aggregation with server momentum
        """
        if len(client_updates) == 0:
            return global_params
            
        # First do standard FedAvg
        total_samples = sum(update['num_samples'] for update in client_updates)
        aggregated_params = {}
        first_params = client_updates[0]['model_params']
        
        for key in first_params.keys():
            aggregated_params[key] = torch.zeros_like(first_params[key], dtype=torch.float32)
            
            for update in client_updates:
                weight = update['num_samples'] / total_samples
                aggregated_params[key] += weight * update['model_params'][key].float()
                
        # Initialize velocity if needed
        if self.velocity is None:
            self.velocity = {key: torch.zeros_like(param) 
                           for key, param in aggregated_params.items()}
            
        # Apply momentum
        for key in aggregated_params.keys():
            # Compute delta
            delta = aggregated_params[key] - global_params[key].float()
            # Update velocity
            self.velocity[key] = self.momentum * self.velocity[key] + delta
            # Apply velocity
            aggregated_params[key] = global_params[key].float() + self.velocity[key]
            
        self.aggregation_history.append({
            'num_clients': len(client_updates),
            'total_samples': total_samples,
            'avg_loss': np.mean([u['training_loss'] for u in client_updates]),
            'momentum': self.momentum
        })
        
        return aggregated_params


class FedYogi(BaseAggregator):
    """
    Federated Yogi Optimizer
    
    Adaptive learning rate aggregation menggunakan Yogi update rule.
    Cocok untuk highly non-convex objectives.
    
    Update rule:
    Δ = aggregated_params - global_params
    v_t = v_{t-1} - (1-β²) * sign(v_{t-1} - Δ²) * Δ²
    θ = θ + η * Δ / (√v_t + ε)
    """
    
    def __init__(self, learning_rate: float = 0.01, beta1: float = 0.9, 
                 beta2: float = 0.99, epsilon: float = 1e-3):
        super().__init__()
        self.lr = learning_rate
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon
        self.m: Optional[Dict[str, torch.Tensor]] = None
        self.v: Optional[Dict[str, torch.Tensor]] = None
        
    def aggregate(
        self, 
        client_updates: List[Dict[str, Any]],
        global_params: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """FedYogi adaptive aggregation"""
        if len(client_updates) == 0:
            return global_params
            
        # Standard weighted average first
        total_samples = sum(update['num_samples'] for update in client_updates)
        pseudo_gradient = {}
        first_params = client_updates[0]['model_params']
        
        for key in first_params.keys():
            weighted_sum = torch.zeros_like(first_params[key], dtype=torch.float32)
            
            for update in client_updates:
                weight = update['num_samples'] / total_samples
                weighted_sum += weight * update['model_params'][key].float()
                
            # Pseudo gradient (difference from global)
            pseudo_gradient[key] = weighted_sum - global_params[key].float()
            
        # Initialize momentum and variance if needed
        if self.m is None:
            self.m = {key: torch.zeros_like(grad) for key, grad in pseudo_gradient.items()}
            self.v = {key: torch.zeros_like(grad) for key, grad in pseudo_gradient.items()}
            
        # Apply Yogi update
        aggregated_params = {}
        for key in pseudo_gradient.keys():
            g = pseudo_gradient[key]
            
            # Update first moment
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * g
            
            # Update second moment (Yogi specific)
            g_sq = g * g
            sign = torch.sign(self.v[key] - g_sq)
            self.v[key] = self.v[key] - (1 - self.beta2) * sign * g_sq
            
            # Compute update
            aggregated_params[key] = global_params[key].float() + \
                                    self.lr * self.m[key] / (torch.sqrt(self.v[key]) + self.epsilon)
                                    
        self.aggregation_history.append({
            'num_clients': len(client_updates),
            'total_samples': total_samples,
            'avg_loss': np.mean([u['training_loss'] for u in client_updates])
        })
        
        return aggregated_params


def create_aggregator(method: str, **kwargs) -> BaseAggregator:
    """
    Factory function untuk membuat aggregator
    
    Args:
        method: Nama method ('fedavg', 'fedprox', 'fedavgm', 'fedyogi')
        **kwargs: Parameter tambahan untuk aggregator
        
    Returns:
        Instance aggregator yang diminta
    """
    aggregators = {
        'fedavg': FedAvg,
        'fedprox': FedProx,
        'fedavgm': FedAvgM,
        'fedyogi': FedYogi
    }
    
    if method.lower() not in aggregators:
        raise ValueError(f"Unknown aggregation method: {method}. Available: {list(aggregators.keys())}")
        
    return aggregators[method.lower()](**kwargs)


if __name__ == "__main__":
    print("Testing Aggregation Algorithms...")
    
    # Create dummy client updates
    def create_dummy_update(client_id: int, num_samples: int):
        return {
            'client_id': client_id,
            'model_params': {
                'layer1.weight': torch.randn(10, 5),
                'layer1.bias': torch.randn(10),
            },
            'num_samples': num_samples,
            'training_loss': np.random.uniform(0.5, 1.5)
        }
    
    client_updates = [create_dummy_update(i, np.random.randint(100, 500)) for i in range(5)]
    global_params = {
        'layer1.weight': torch.zeros(10, 5),
        'layer1.bias': torch.zeros(10),
    }
    
    # Test FedAvg
    print("\nTesting FedAvg...")
    fedavg = FedAvg()
    result = fedavg.aggregate(client_updates, global_params)
    print(f"  Aggregated params keys: {list(result.keys())}")
    print(f"  Stats: {fedavg.get_aggregation_stats()}")
    
    # Test FedProx
    print("\nTesting FedProx...")
    fedprox = FedProx(mu=0.01)
    result = fedprox.aggregate(client_updates, global_params)
    print(f"  Stats: {fedprox.get_aggregation_stats()}")
    
    # Test FedAvgM
    print("\nTesting FedAvgM...")
    fedavgm = FedAvgM(momentum=0.9)
    result = fedavgm.aggregate(client_updates, global_params)
    print(f"  Stats: {fedavgm.get_aggregation_stats()}")
