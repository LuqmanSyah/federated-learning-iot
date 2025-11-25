"""
IoT Client untuk Federated Learning

Implementasi client-side FL yang merepresentasikan IoT device
dengan local training capabilities.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import copy
import time
from typing import Dict, List, Optional, Tuple, Any
import numpy as np

from .models import create_model


class IoTClient:
    """
    IoT Client untuk Federated Learning
    
    Merepresentasikan satu IoT device yang melakukan:
    1. Local training dengan data lokal
    2. Mengirim model updates ke server
    3. Menerima global model dari server
    
    Attributes:
        client_id: Unique identifier untuk client
        model: Local model untuk training
        device: Torch device (cpu/cuda)
        local_data: Dataset lokal client
        config: Konfigurasi training
    """
    
    def __init__(
        self,
        client_id: int,
        model_config: Dict[str, Any],
        device: str = 'cpu',
        learning_rate: float = 0.01,
        local_epochs: int = 5,
        batch_size: int = 32
    ):
        self.client_id = client_id
        self.device = torch.device(device)
        self.learning_rate = learning_rate
        self.local_epochs = local_epochs
        self.batch_size = batch_size
        
        # Inisialisasi model
        self.model = create_model(**model_config).to(self.device)
        
        # Training components
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = None
        
        # Data storage
        self.train_data = None
        self.train_loader = None
        
        # Metrics
        self.training_history = []
        self.communication_cost = 0
        
    def set_data(self, x_train: np.ndarray, y_train: np.ndarray):
        """
        Set local training data untuk client
        
        Args:
            x_train: Training features
            y_train: Training labels
        """
        x_tensor = torch.FloatTensor(x_train)
        y_tensor = torch.LongTensor(y_train)
        
        self.train_data = TensorDataset(x_tensor, y_tensor)
        self.train_loader = DataLoader(
            self.train_data,
            batch_size=self.batch_size,
            shuffle=True
        )
        
    def get_model_params(self) -> Dict[str, torch.Tensor]:
        """
        Mendapatkan parameter model untuk dikirim ke server
        
        Returns:
            Dictionary berisi state_dict model
        """
        return copy.deepcopy(self.model.state_dict())
    
    def set_model_params(self, params: Dict[str, torch.Tensor]):
        """
        Menerima dan mengeset parameter dari global model
        
        Args:
            params: State dict dari global model
        """
        self.model.load_state_dict(copy.deepcopy(params))
        
    def local_train(self, global_params: Optional[Dict[str, torch.Tensor]] = None,
                    proximal_mu: float = 0.0) -> Dict[str, Any]:
        """
        Melakukan local training pada IoT device
        
        Proses:
        1. Menerima global model (jika ada)
        2. Train dengan local data selama N epochs
        3. Return updated model params dan metrics
        
        Args:
            global_params: Parameter dari global model (opsional)
            proximal_mu: Koefisien FedProx proximal term (0 = FedAvg)
            
        Returns:
            Dictionary berisi model params dan training metrics
        """
        start_time = time.time()
        
        # Set global params jika ada
        if global_params is not None:
            self.set_model_params(global_params)
            global_model_params = copy.deepcopy(global_params)
        else:
            global_model_params = None
            
        # Initialize optimizer
        self.optimizer = optim.SGD(
            self.model.parameters(),
            lr=self.learning_rate,
            momentum=0.9
        )
        
        self.model.train()
        epoch_losses = []
        
        for epoch in range(self.local_epochs):
            batch_losses = []
            
            for batch_idx, (data, target) in enumerate(self.train_loader):
                data, target = data.to(self.device), target.to(self.device)
                
                self.optimizer.zero_grad()
                output = self.model(data)
                loss = self.criterion(output, target)
                
                # FedProx: Add proximal term
                if proximal_mu > 0 and global_model_params is not None:
                    proximal_loss = 0.0
                    for name, param in self.model.named_parameters():
                        proximal_loss += (proximal_mu / 2) * torch.norm(
                            param - global_model_params[name].to(self.device)
                        ) ** 2
                    loss += proximal_loss
                    
                loss.backward()
                self.optimizer.step()
                
                batch_losses.append(loss.item())
                
            epoch_loss = np.mean(batch_losses)
            epoch_losses.append(epoch_loss)
            
        training_time = time.time() - start_time
        
        # Calculate communication cost (model size)
        model_params = self.get_model_params()
        comm_cost = sum(p.numel() * 4 for p in model_params.values())  # 4 bytes per float32
        self.communication_cost += comm_cost
        
        result = {
            'client_id': self.client_id,
            'model_params': model_params,
            'num_samples': len(self.train_data),
            'training_loss': np.mean(epoch_losses),
            'training_time': training_time,
            'communication_cost_bytes': comm_cost,
            'epoch_losses': epoch_losses
        }
        
        self.training_history.append({
            'loss': np.mean(epoch_losses),
            'time': training_time
        })
        
        return result
    
    def evaluate(self, x_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Evaluasi model pada test data
        
        Args:
            x_test: Test features
            y_test: Test labels
            
        Returns:
            Dictionary berisi accuracy dan loss
        """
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
    
    def get_data_statistics(self) -> Dict[str, Any]:
        """
        Mendapatkan statistik data lokal
        
        Returns:
            Statistics tentang local data distribution
        """
        if self.train_data is None:
            return {'num_samples': 0}
            
        labels = [self.train_data[i][1].item() for i in range(len(self.train_data))]
        unique, counts = np.unique(labels, return_counts=True)
        
        return {
            'num_samples': len(self.train_data),
            'label_distribution': dict(zip(unique.tolist(), counts.tolist())),
            'num_classes': len(unique)
        }


class IoTClientManager:
    """
    Manager untuk mengelola multiple IoT clients
    
    Menangani:
    - Pembuatan dan inisialisasi clients
    - Distribusi data ke clients
    - Koordinasi client selection
    """
    
    def __init__(
        self,
        num_clients: int,
        model_config: Dict[str, Any],
        device: str = 'cpu',
        learning_rate: float = 0.01,
        local_epochs: int = 5,
        batch_size: int = 32
    ):
        self.num_clients = num_clients
        self.clients: List[IoTClient] = []
        
        # Create clients
        for i in range(num_clients):
            client = IoTClient(
                client_id=i,
                model_config=model_config,
                device=device,
                learning_rate=learning_rate,
                local_epochs=local_epochs,
                batch_size=batch_size
            )
            self.clients.append(client)
            
    def distribute_data_iid(self, x_train: np.ndarray, y_train: np.ndarray):
        """
        Distribusi data secara IID (Independent and Identically Distributed)
        
        Data dibagi rata ke semua clients dengan distribusi yang sama.
        """
        n_samples = len(x_train)
        indices = np.random.permutation(n_samples)
        split_indices = np.array_split(indices, self.num_clients)
        
        for client, idx in zip(self.clients, split_indices):
            client.set_data(x_train[idx], y_train[idx])
            
    def distribute_data_non_iid(self, x_train: np.ndarray, y_train: np.ndarray,
                                 shards_per_client: int = 2):
        """
        Distribusi data secara Non-IID
        
        Setiap client mendapat data dari subset classes saja,
        merepresentasikan heterogeneous data di IoT.
        """
        n_samples = len(x_train)
        n_classes = len(np.unique(y_train))
        
        # Sort data by label
        sorted_indices = np.argsort(y_train)
        
        # Create shards
        n_shards = self.num_clients * shards_per_client
        shard_size = n_samples // n_shards
        shards = [sorted_indices[i * shard_size:(i + 1) * shard_size] 
                  for i in range(n_shards)]
        
        # Assign shards to clients
        shard_indices = list(range(n_shards))
        np.random.shuffle(shard_indices)
        
        for i, client in enumerate(self.clients):
            client_shards = shard_indices[i * shards_per_client:(i + 1) * shards_per_client]
            client_indices = np.concatenate([shards[s] for s in client_shards])
            client.set_data(x_train[client_indices], y_train[client_indices])
            
    def select_clients(self, fraction: float = 1.0) -> List[IoTClient]:
        """
        Select subset of clients untuk training round
        
        Args:
            fraction: Fraction of clients to select
            
        Returns:
            List of selected clients
        """
        n_select = max(1, int(len(self.clients) * fraction))
        selected_indices = np.random.choice(
            len(self.clients), n_select, replace=False
        )
        return [self.clients[i] for i in selected_indices]
    
    def get_all_data_statistics(self) -> List[Dict[str, Any]]:
        """
        Mendapatkan statistik data dari semua clients
        """
        return [client.get_data_statistics() for client in self.clients]


if __name__ == "__main__":
    # Test IoT Client
    print("Testing IoT Client...")
    
    model_config = {'model_type': 'cnn', 'input_channels': 1, 'num_classes': 10}
    client = IoTClient(client_id=0, model_config=model_config)
    
    # Create dummy data
    x_train = np.random.randn(100, 1, 28, 28).astype(np.float32)
    y_train = np.random.randint(0, 10, 100)
    
    client.set_data(x_train, y_train)
    print(f"Data statistics: {client.get_data_statistics()}")
    
    # Test training
    result = client.local_train()
    print(f"Training loss: {result['training_loss']:.4f}")
    print(f"Training time: {result['training_time']:.2f}s")
    print(f"Communication cost: {result['communication_cost_bytes'] / 1024:.2f} KB")
