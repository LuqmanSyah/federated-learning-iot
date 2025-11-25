"""
Network Simulator untuk IoT Federated Learning

Simulasi kondisi jaringan realistis di lingkungan IoT:
- Latency variabel
- Packet loss
- Bandwidth limitations
- Network topology
"""

import time
import random
import numpy as np
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import networkx as nx


class NetworkCondition(Enum):
    """Kondisi jaringan yang berbeda"""
    EXCELLENT = "excellent"
    GOOD = "good"
    FAIR = "fair"
    POOR = "poor"
    DISCONNECTED = "disconnected"


@dataclass
class NetworkConfig:
    """Konfigurasi parameter jaringan"""
    min_delay_ms: float = 10
    max_delay_ms: float = 500
    packet_loss_rate: float = 0.05
    bandwidth_kbps: float = 1000
    jitter_ms: float = 50


class NetworkSimulator:
    """
    Network Simulator untuk FL IoT
    
    Mensimulasikan kondisi jaringan realistis antara
    IoT clients dan central server.
    
    Features:
    - Variable latency dengan jitter
    - Packet loss simulation
    - Bandwidth throttling
    - Network condition changes
    - Connection failures
    """
    
    def __init__(self, config: Optional[NetworkConfig] = None):
        self.config = config or NetworkConfig()
        self.client_conditions: Dict[int, NetworkCondition] = {}
        self.transmission_history: List[Dict[str, Any]] = []
        
        # Latency profiles per condition
        self.latency_profiles = {
            NetworkCondition.EXCELLENT: (5, 20),
            NetworkCondition.GOOD: (20, 100),
            NetworkCondition.FAIR: (100, 300),
            NetworkCondition.POOR: (300, 1000),
            NetworkCondition.DISCONNECTED: (float('inf'), float('inf'))
        }
        
        # Loss rates per condition
        self.loss_rates = {
            NetworkCondition.EXCELLENT: 0.001,
            NetworkCondition.GOOD: 0.01,
            NetworkCondition.FAIR: 0.05,
            NetworkCondition.POOR: 0.15,
            NetworkCondition.DISCONNECTED: 1.0
        }
        
    def set_client_condition(self, client_id: int, condition: NetworkCondition):
        """Set kondisi jaringan untuk specific client"""
        self.client_conditions[client_id] = condition
        
    def get_client_condition(self, client_id: int) -> NetworkCondition:
        """Get kondisi jaringan client"""
        return self.client_conditions.get(client_id, NetworkCondition.GOOD)
    
    def simulate_latency(self, client_id: int) -> float:
        """
        Simulate network latency untuk client
        
        Returns:
            Latency dalam milliseconds
        """
        condition = self.get_client_condition(client_id)
        
        if condition == NetworkCondition.DISCONNECTED:
            return float('inf')
            
        min_lat, max_lat = self.latency_profiles[condition]
        
        # Base latency
        base_latency = random.uniform(min_lat, max_lat)
        
        # Add jitter
        jitter = random.gauss(0, self.config.jitter_ms)
        
        latency = max(0, base_latency + jitter)
        
        return latency
    
    def simulate_packet_loss(self, client_id: int) -> bool:
        """
        Simulate apakah packet hilang
        
        Returns:
            True jika packet loss, False jika sukses
        """
        condition = self.get_client_condition(client_id)
        loss_rate = self.loss_rates[condition]
        
        return random.random() < loss_rate
    
    def simulate_transmission(
        self, 
        client_id: int, 
        data_size_bytes: int,
        direction: str = "upload"  # "upload" or "download"
    ) -> Dict[str, Any]:
        """
        Simulate transmission dari/ke client
        
        Args:
            client_id: ID client
            data_size_bytes: Ukuran data dalam bytes
            direction: Arah transmisi
            
        Returns:
            Transmission result dengan metrics
        """
        condition = self.get_client_condition(client_id)
        
        # Check for packet loss (simplified - binary success/fail)
        if self.simulate_packet_loss(client_id):
            result = {
                'client_id': client_id,
                'success': False,
                'direction': direction,
                'data_size_bytes': data_size_bytes,
                'latency_ms': None,
                'transmission_time_s': None,
                'effective_bandwidth_kbps': 0,
                'condition': condition.value,
                'error': 'packet_loss'
            }
            self.transmission_history.append(result)
            return result
            
        # Calculate latency
        latency_ms = self.simulate_latency(client_id)
        
        if latency_ms == float('inf'):
            result = {
                'client_id': client_id,
                'success': False,
                'direction': direction,
                'data_size_bytes': data_size_bytes,
                'latency_ms': None,
                'transmission_time_s': None,
                'effective_bandwidth_kbps': 0,
                'condition': condition.value,
                'error': 'disconnected'
            }
            self.transmission_history.append(result)
            return result
            
        # Calculate transmission time based on bandwidth
        bandwidth_bps = self.config.bandwidth_kbps * 1000
        transmission_time_s = (data_size_bytes * 8) / bandwidth_bps
        
        # Add latency
        total_time_s = transmission_time_s + (latency_ms / 1000)
        
        # Calculate effective bandwidth
        effective_bandwidth_kbps = (data_size_bytes * 8) / (total_time_s * 1000)
        
        result = {
            'client_id': client_id,
            'success': True,
            'direction': direction,
            'data_size_bytes': data_size_bytes,
            'latency_ms': latency_ms,
            'transmission_time_s': total_time_s,
            'effective_bandwidth_kbps': effective_bandwidth_kbps,
            'condition': condition.value,
            'error': None
        }
        
        self.transmission_history.append(result)
        return result
    
    def simulate_round_communication(
        self,
        client_ids: List[int],
        model_size_bytes: int
    ) -> Dict[str, Any]:
        """
        Simulate komunikasi untuk satu FL round
        
        Args:
            client_ids: List of participating client IDs
            model_size_bytes: Size of model parameters
            
        Returns:
            Round communication statistics
        """
        download_results = []
        upload_results = []
        
        for client_id in client_ids:
            # Download global model
            download = self.simulate_transmission(
                client_id, model_size_bytes, "download"
            )
            download_results.append(download)
            
            # Upload local update
            upload = self.simulate_transmission(
                client_id, model_size_bytes, "upload"
            )
            upload_results.append(upload)
            
        # Compile statistics
        successful_clients = [
            cid for cid, dl, ul in zip(client_ids, download_results, upload_results)
            if dl['success'] and ul['success']
        ]
        
        successful_downloads = [r for r in download_results if r['success']]
        successful_uploads = [r for r in upload_results if r['success']]
        
        stats = {
            'total_clients': len(client_ids),
            'successful_clients': len(successful_clients),
            'failed_clients': len(client_ids) - len(successful_clients),
            'success_rate': len(successful_clients) / len(client_ids),
            'avg_download_latency_ms': np.mean([r['latency_ms'] for r in successful_downloads]) if successful_downloads else 0,
            'avg_upload_latency_ms': np.mean([r['latency_ms'] for r in successful_uploads]) if successful_uploads else 0,
            'total_data_transferred_mb': (len(successful_downloads) + len(successful_uploads)) * model_size_bytes / (1024 * 1024),
            'avg_effective_bandwidth_kbps': np.mean(
                [r['effective_bandwidth_kbps'] for r in successful_downloads + successful_uploads]
            ) if (successful_downloads or successful_uploads) else 0
        }
        
        return stats
    
    def randomize_conditions(self, client_ids: List[int], seed: Optional[int] = None):
        """
        Randomly assign network conditions to clients
        
        Simulates heterogeneous network environment di IoT deployment.
        """
        if seed is not None:
            random.seed(seed)
            
        conditions = list(NetworkCondition)
        weights = [0.2, 0.35, 0.25, 0.15, 0.05]  # Probability distribution
        
        for client_id in client_ids:
            condition = random.choices(conditions, weights=weights)[0]
            self.set_client_condition(client_id, condition)
            
    def get_network_statistics(self) -> Dict[str, Any]:
        """Get overall network statistics"""
        if not self.transmission_history:
            return {'total_transmissions': 0}
            
        successful = [t for t in self.transmission_history if t['success']]
        failed = [t for t in self.transmission_history if not t['success']]
        
        return {
            'total_transmissions': len(self.transmission_history),
            'successful': len(successful),
            'failed': len(failed),
            'success_rate': len(successful) / len(self.transmission_history),
            'avg_latency_ms': np.mean([t['latency_ms'] for t in successful]) if successful else 0,
            'total_data_transferred_mb': sum(t['data_size_bytes'] for t in successful) / (1024 * 1024),
            'avg_effective_bandwidth_kbps': np.mean([t['effective_bandwidth_kbps'] for t in successful]) if successful else 0
        }


class NetworkTopology:
    """
    Network Topology Manager
    
    Mengelola topologi jaringan IoT dengan nodes dan edges.
    Berguna untuk analisis routing dan network complexity.
    """
    
    def __init__(self):
        self.graph = nx.Graph()
        
    def add_server(self, server_id: str = "server"):
        """Add central server node"""
        self.graph.add_node(server_id, node_type="server")
        
    def add_client(self, client_id: int, server_id: str = "server",
                   bandwidth: float = 1000, latency: float = 50):
        """Add client node dengan connection ke server"""
        node_name = f"client_{client_id}"
        self.graph.add_node(node_name, node_type="client")
        self.graph.add_edge(
            node_name, server_id,
            bandwidth=bandwidth,
            latency=latency
        )
        
    def add_gateway(self, gateway_id: str, connected_clients: List[int],
                    server_id: str = "server"):
        """Add gateway/edge server yang menghubungkan beberapa clients"""
        self.graph.add_node(gateway_id, node_type="gateway")
        self.graph.add_edge(gateway_id, server_id)
        
        for client_id in connected_clients:
            client_name = f"client_{client_id}"
            if client_name in self.graph.nodes:
                # Remove direct connection to server
                if self.graph.has_edge(client_name, server_id):
                    self.graph.remove_edge(client_name, server_id)
                # Add connection through gateway
                self.graph.add_edge(client_name, gateway_id)
                
    def get_network_complexity(self) -> Dict[str, Any]:
        """
        Analyze network complexity
        
        Returns:
            Various network complexity metrics
        """
        return {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'num_clients': len([n for n, d in self.graph.nodes(data=True) 
                              if d.get('node_type') == 'client']),
            'num_gateways': len([n for n, d in self.graph.nodes(data=True)
                               if d.get('node_type') == 'gateway']),
            'average_degree': sum(dict(self.graph.degree()).values()) / self.graph.number_of_nodes() if self.graph.number_of_nodes() > 0 else 0,
            'density': nx.density(self.graph),
            'is_connected': nx.is_connected(self.graph) if self.graph.number_of_nodes() > 0 else False
        }
    
    def visualize(self) -> None:
        """Visualize network topology (requires matplotlib)"""
        try:
            import matplotlib.pyplot as plt
            
            pos = nx.spring_layout(self.graph)
            
            # Node colors by type
            colors = []
            for node in self.graph.nodes():
                node_type = self.graph.nodes[node].get('node_type', 'unknown')
                if node_type == 'server':
                    colors.append('red')
                elif node_type == 'gateway':
                    colors.append('orange')
                else:
                    colors.append('lightblue')
                    
            plt.figure(figsize=(10, 8))
            nx.draw(self.graph, pos, node_color=colors, 
                   with_labels=True, node_size=500, font_size=8)
            plt.title("IoT Network Topology")
            plt.savefig("network_topology.png", dpi=150, bbox_inches='tight')
            plt.close()
            print("Network topology saved to network_topology.png")
        except ImportError:
            print("matplotlib not available for visualization")


if __name__ == "__main__":
    print("Testing Network Simulator...")
    
    # Create simulator
    config = NetworkConfig(
        min_delay_ms=10,
        max_delay_ms=500,
        packet_loss_rate=0.05,
        bandwidth_kbps=1000
    )
    simulator = NetworkSimulator(config)
    
    # Set conditions for clients
    client_ids = list(range(10))
    simulator.randomize_conditions(client_ids)
    
    print("\nClient network conditions:")
    for cid in client_ids:
        condition = simulator.get_client_condition(cid)
        print(f"  Client {cid}: {condition.value}")
        
    # Simulate round communication
    print("\nSimulating FL round communication...")
    model_size = 500 * 1024  # 500 KB model
    stats = simulator.simulate_round_communication(client_ids, model_size)
    
    print(f"\nRound communication statistics:")
    for key, value in stats.items():
        print(f"  {key}: {value}")
        
    print("\nOverall network statistics:")
    overall_stats = simulator.get_network_statistics()
    for key, value in overall_stats.items():
        print(f"  {key}: {value}")
        
    # Test topology
    print("\n\nTesting Network Topology...")
    topology = NetworkTopology()
    topology.add_server()
    
    for i in range(10):
        topology.add_client(i)
        
    # Add gateway
    topology.add_gateway("gateway_1", [0, 1, 2])
    
    print("Network complexity:")
    complexity = topology.get_network_complexity()
    for key, value in complexity.items():
        print(f"  {key}: {value}")
