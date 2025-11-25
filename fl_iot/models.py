"""
Neural Network Models untuk Federated Learning IoT

Implementasi model-model yang ringan dan cocok untuk IoT devices
dengan keterbatasan komputasi dan memori.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class LightweightCNN(nn.Module):
    """
    Lightweight CNN untuk IoT devices
    
    Model CNN yang ringan dengan parameter minimal,
    cocok untuk deployment di edge devices seperti
    Raspberry Pi, Arduino dengan accelerator, dll.
    """
    
    def __init__(self, input_channels: int = 1, num_classes: int = 10):
        super(LightweightCNN, self).__init__()
        
        self.conv1 = nn.Conv2d(input_channels, 16, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2, 2)
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, num_classes)
        self.dropout = nn.Dropout(0.25)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = x.view(-1, 32 * 7 * 7)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.fc2(x)
        return x
    
    def get_model_size(self) -> int:
        param_size = 0
        for param in self.parameters():
            param_size += param.nelement() * param.element_size()
        return param_size
    
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class LightweightMLP(nn.Module):
    """
    Lightweight MLP untuk IoT devices yang sangat terbatas
    """
    
    def __init__(self, input_size: int = 784, num_classes: int = 10):
        super(LightweightMLP, self).__init__()
        
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, num_classes)
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        x = self.dropout(F.relu(self.fc2(x)))
        x = self.fc3(x)
        return x
    
    def get_model_size(self) -> int:
        param_size = 0
        for param in self.parameters():
            param_size += param.nelement() * param.element_size()
        return param_size
    
    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


class SensorDataMLP(nn.Module):
    """
    MLP khusus untuk data sensor IoT
    """
    
    def __init__(self, input_size: int = 100, hidden_sizes: Tuple[int, ...] = (64, 32), 
                 num_classes: int = 5):
        super(SensorDataMLP, self).__init__()
        
        layers = []
        prev_size = input_size
        
        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(prev_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_size))
            layers.append(nn.Dropout(0.2))
            prev_size = hidden_size
            
        layers.append(nn.Linear(prev_size, num_classes))
        self.model = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def create_model(model_type: str, **kwargs) -> nn.Module:
    """
    Factory function untuk membuat model
    
    Args:
        model_type: Tipe model ('cnn', 'mlp', 'sensor_mlp')
        **kwargs: Parameter tambahan untuk model
        
    Returns:
        Instance model yang diminta
    """
    models = {
        'cnn': LightweightCNN,
        'mlp': LightweightMLP,
        'sensor_mlp': SensorDataMLP
    }
    
    if model_type not in models:
        raise ValueError(f"Unknown model type: {model_type}. Available: {list(models.keys())}")
    
    return models[model_type](**kwargs)


if __name__ == "__main__":
    print("Testing LightweightCNN...")
    cnn = LightweightCNN(input_channels=1, num_classes=10)
    x = torch.randn(4, 1, 28, 28)
    out = cnn(x)
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {out.shape}")
    print(f"  Parameters: {cnn.count_parameters():,}")

    print("\nTesting LightweightMLP...")
    mlp = LightweightMLP(input_size=784, num_classes=10)
    x = torch.randn(4, 784)
    out = mlp(x)
    print(f"  Input shape: {x.shape}")
    print(f"  Output shape: {out.shape}")
    print(f"  Parameters: {mlp.count_parameters():,}")
