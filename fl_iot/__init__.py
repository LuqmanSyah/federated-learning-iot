"""
Federated Learning untuk IoT - Package Initialization

Modul ini mengimplementasikan sistem Federated Learning yang efisien
untuk lingkungan Internet of Things (IoT) dengan fokus pada:
- Local Training pada IoT devices
- Global Model Aggregation di server
- Optimasi komunikasi jaringan
- Simulasi heterogeneous data
"""

__version__ = "1.0.0"
__author__ = "FL-IoT Team"

from .client import IoTClient
from .server import FederatedServer
from .aggregation import FedAvg, FedProx, FedAvgM
from .network import NetworkSimulator
from .utils import load_config, set_seed

__all__ = [
    'IoTClient',
    'FederatedServer', 
    'FedAvg',
    'FedProx',
    'FedAvgM',
    'NetworkSimulator',
    'load_config',
    'set_seed'
]
