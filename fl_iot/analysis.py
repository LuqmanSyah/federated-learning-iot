"""
Complexity Analysis Tools untuk Federated Learning IoT

Tools untuk menganalisis:
- Network complexity
- Communication overhead
- Synchronization costs
- Convergence analysis
"""

import numpy as np
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import time


@dataclass
class ComplexityMetrics:
    """Container untuk complexity metrics"""
    computation_complexity: str
    communication_complexity: str
    memory_complexity: str
    total_flops: int
    total_bytes_transferred: int
    total_rounds: int
    convergence_rate: Optional[float] = None


class FLComplexityAnalyzer:
    """
    Analyzer untuk Federated Learning Complexity
    
    Menganalisis berbagai aspek kompleksitas dari FL system:
    - Time complexity
    - Communication complexity
    - Space complexity
    - Convergence analysis
    """
    
    def __init__(
        self,
        num_clients: int,
        model_params: int,
        samples_per_client: int,
        local_epochs: int,
        batch_size: int,
        num_rounds: int
    ):
        self.num_clients = num_clients  # K
        self.model_params = model_params  # d
        self.samples_per_client = samples_per_client  # n
        self.local_epochs = local_epochs  # E
        self.batch_size = batch_size  # B
        self.num_rounds = num_rounds  # T
        
    def analyze_computation(self) -> Dict[str, Any]:
        """
        Analisis computation complexity
        
        Per round:
        - Client computation: O(E * n/B * d) per client
        - Server aggregation: O(K * d)
        
        Total:
        - O(T * K * E * n/B * d) + O(T * K * d)
        """
        # Per client per round
        iterations_per_epoch = self.samples_per_client // self.batch_size
        client_ops_per_round = self.local_epochs * iterations_per_epoch * self.model_params * 2  # forward + backward
        
        # Server aggregation per round
        server_ops_per_round = self.num_clients * self.model_params
        
        # Total
        total_client_ops = self.num_rounds * self.num_clients * client_ops_per_round
        total_server_ops = self.num_rounds * server_ops_per_round
        total_ops = total_client_ops + total_server_ops
        
        return {
            'client_ops_per_round': client_ops_per_round,
            'server_ops_per_round': server_ops_per_round,
            'total_client_ops': total_client_ops,
            'total_server_ops': total_server_ops,
            'total_ops': total_ops,
            'complexity_notation': f"O(T·K·E·n/B·d) = O({self.num_rounds}·{self.num_clients}·{self.local_epochs}·{self.samples_per_client//self.batch_size}·{self.model_params})",
            'dominant_factor': 'client_training' if total_client_ops > total_server_ops else 'server_aggregation'
        }
    
    def analyze_communication(self) -> Dict[str, Any]:
        """
        Analisis communication complexity
        
        Per round:
        - Download: K clients × d params × 4 bytes
        - Upload: K clients × d params × 4 bytes
        
        Total per round: 2 * K * d * 4 bytes
        Total: T * 2 * K * d * 4 bytes
        """
        bytes_per_param = 4  # float32
        
        # Per round
        download_per_round = self.num_clients * self.model_params * bytes_per_param
        upload_per_round = self.num_clients * self.model_params * bytes_per_param
        total_per_round = download_per_round + upload_per_round
        
        # Total
        total_bytes = self.num_rounds * total_per_round
        
        return {
            'bytes_per_param': bytes_per_param,
            'download_per_round_bytes': download_per_round,
            'upload_per_round_bytes': upload_per_round,
            'total_per_round_bytes': total_per_round,
            'total_per_round_mb': total_per_round / (1024 * 1024),
            'total_bytes': total_bytes,
            'total_mb': total_bytes / (1024 * 1024),
            'total_gb': total_bytes / (1024 * 1024 * 1024),
            'complexity_notation': f"O(T·K·d) = O({self.num_rounds}·{self.num_clients}·{self.model_params})"
        }
    
    def analyze_memory(self) -> Dict[str, Any]:
        """
        Analisis memory/space complexity
        
        Client memory:
        - Model parameters: d params
        - Gradients: d params
        - Optimizer state: ~2d params (SGD with momentum)
        - Mini-batch: B samples
        
        Server memory:
        - Global model: d params
        - Aggregation buffer: K × d params (atau streaming)
        """
        bytes_per_param = 4
        
        # Client memory
        model_memory = self.model_params * bytes_per_param
        gradient_memory = self.model_params * bytes_per_param
        optimizer_memory = 2 * self.model_params * bytes_per_param  # momentum
        batch_memory = self.batch_size * 28 * 28 * bytes_per_param  # Assuming 28x28 images
        total_client_memory = model_memory + gradient_memory + optimizer_memory + batch_memory
        
        # Server memory
        global_model_memory = self.model_params * bytes_per_param
        aggregation_buffer = self.num_clients * self.model_params * bytes_per_param
        total_server_memory = global_model_memory + aggregation_buffer
        
        return {
            'client_model_memory_mb': model_memory / (1024 * 1024),
            'client_gradient_memory_mb': gradient_memory / (1024 * 1024),
            'client_optimizer_memory_mb': optimizer_memory / (1024 * 1024),
            'client_batch_memory_mb': batch_memory / (1024 * 1024),
            'total_client_memory_mb': total_client_memory / (1024 * 1024),
            'server_model_memory_mb': global_model_memory / (1024 * 1024),
            'server_aggregation_buffer_mb': aggregation_buffer / (1024 * 1024),
            'total_server_memory_mb': total_server_memory / (1024 * 1024),
            'client_complexity': f"O(d + B) = O({self.model_params} + {self.batch_size})",
            'server_complexity': f"O(K·d) = O({self.num_clients}·{self.model_params})"
        }
    
    def analyze_synchronization(self) -> Dict[str, Any]:
        """
        Analisis synchronization overhead
        
        Synchronous FL (FedAvg):
        - Server waits for ALL selected clients
        - Bottleneck: slowest client (straggler)
        
        Asynchronous FL:
        - Server doesn't wait
        - Staleness issues
        """
        # Simulate varied client training times
        np.random.seed(42)
        client_times = np.random.exponential(scale=5, size=self.num_clients)
        
        # Synchronous: wait for slowest
        sync_round_time = np.max(client_times)
        sync_total_time = self.num_rounds * sync_round_time
        sync_idle_time = np.sum(sync_round_time - client_times) * self.num_rounds
        
        # Asynchronous: approximate
        async_round_time = np.mean(client_times)
        async_total_time = self.num_rounds * async_round_time
        
        return {
            'sync_round_time_avg': sync_round_time,
            'sync_total_time': sync_total_time,
            'sync_idle_time': sync_idle_time,
            'sync_efficiency': 1 - (sync_idle_time / (sync_total_time * self.num_clients)),
            'async_round_time_avg': async_round_time,
            'async_total_time': async_total_time,
            'speedup_potential': sync_total_time / async_total_time,
            'straggler_impact': f"Slowest client takes {sync_round_time/np.mean(client_times):.2f}x average time"
        }
    
    def analyze_convergence(self, learning_rate: float = 0.01) -> Dict[str, Any]:
        """
        Analisis convergence rate
        
        FedAvg convergence rate (simplified):
        - IID data: O(1/√(TKE))
        - Non-IID: Slower, depends on data heterogeneity
        
        Factors affecting convergence:
        - Number of local epochs E
        - Client participation rate
        - Data heterogeneity
        - Learning rate
        """
        # Theoretical convergence bound components
        T = self.num_rounds
        K = self.num_clients
        E = self.local_epochs
        
        # Simplified convergence rate (IID case)
        convergence_rate_iid = 1 / np.sqrt(T * K * E)
        
        # Non-IID penalty (approximation)
        non_iid_factor = 1.5  # Typical slowdown factor
        convergence_rate_non_iid = convergence_rate_iid * non_iid_factor
        
        # Rounds to reach target accuracy (approximation)
        target_error = 0.05
        rounds_to_converge_iid = int((1 / target_error) ** 2 / (K * E))
        rounds_to_converge_non_iid = int(rounds_to_converge_iid * non_iid_factor)
        
        return {
            'convergence_rate_iid': convergence_rate_iid,
            'convergence_rate_non_iid': convergence_rate_non_iid,
            'rounds_to_5pct_error_iid': rounds_to_converge_iid,
            'rounds_to_5pct_error_non_iid': rounds_to_converge_non_iid,
            'learning_rate_impact': f"η={learning_rate} affects stability and speed",
            'local_epochs_impact': f"E={E}: More epochs → faster per-round progress but more client drift",
            'client_sampling_impact': f"Partial participation increases variance but reduces communication"
        }
    
    def get_full_analysis(self) -> Dict[str, Any]:
        """Get comprehensive complexity analysis"""
        return {
            'parameters': {
                'num_clients': self.num_clients,
                'model_params': self.model_params,
                'samples_per_client': self.samples_per_client,
                'local_epochs': self.local_epochs,
                'batch_size': self.batch_size,
                'num_rounds': self.num_rounds
            },
            'computation': self.analyze_computation(),
            'communication': self.analyze_communication(),
            'memory': self.analyze_memory(),
            'synchronization': self.analyze_synchronization(),
            'convergence': self.analyze_convergence()
        }
    
    def print_summary(self):
        """Print formatted summary of analysis"""
        analysis = self.get_full_analysis()
        
        print("=" * 60)
        print("FEDERATED LEARNING COMPLEXITY ANALYSIS")
        print("=" * 60)
        
        print("\n📊 PARAMETERS:")
        for k, v in analysis['parameters'].items():
            print(f"  • {k}: {v:,}")
            
        print("\n🖥️ COMPUTATION COMPLEXITY:")
        comp = analysis['computation']
        print(f"  • Complexity: {comp['complexity_notation']}")
        print(f"  • Total operations: {comp['total_ops']:,}")
        print(f"  • Dominant factor: {comp['dominant_factor']}")
        
        print("\n📡 COMMUNICATION COMPLEXITY:")
        comm = analysis['communication']
        print(f"  • Complexity: {comm['complexity_notation']}")
        print(f"  • Per round: {comm['total_per_round_mb']:.2f} MB")
        print(f"  • Total: {comm['total_mb']:.2f} MB ({comm['total_gb']:.4f} GB)")
        
        print("\n💾 MEMORY COMPLEXITY:")
        mem = analysis['memory']
        print(f"  • Client complexity: {mem['client_complexity']}")
        print(f"  • Client memory: {mem['total_client_memory_mb']:.2f} MB")
        print(f"  • Server complexity: {mem['server_complexity']}")
        print(f"  • Server memory: {mem['total_server_memory_mb']:.2f} MB")
        
        print("\n⏱️ SYNCHRONIZATION:")
        sync = analysis['synchronization']
        print(f"  • Sync efficiency: {sync['sync_efficiency']:.2%}")
        print(f"  • Async speedup potential: {sync['speedup_potential']:.2f}x")
        print(f"  • {sync['straggler_impact']}")
        
        print("\n📈 CONVERGENCE:")
        conv = analysis['convergence']
        print(f"  • IID convergence rate: O({conv['convergence_rate_iid']:.6f})")
        print(f"  • Rounds to 5% error (IID): ~{conv['rounds_to_5pct_error_iid']}")
        print(f"  • Rounds to 5% error (Non-IID): ~{conv['rounds_to_5pct_error_non_iid']}")
        
        print("\n" + "=" * 60)


class CentralizedVsFLComparator:
    """
    Membandingkan Federated Learning dengan Centralized Training
    
    Analisis trade-offs antara kedua approach
    """
    
    def __init__(
        self,
        num_clients: int,
        model_params: int,
        total_samples: int,
        samples_per_client: Optional[int] = None
    ):
        self.num_clients = num_clients
        self.model_params = model_params
        self.total_samples = total_samples
        self.samples_per_client = samples_per_client or (total_samples // num_clients)
        
    def compare_communication(self, num_rounds: int = 50) -> Dict[str, Any]:
        """
        Bandingkan communication costs
        
        Centralized:
        - Initial: Transfer semua data ke server sekali
        - Training: Semua di server
        
        Federated:
        - Per round: Model upload + download untuk participating clients
        """
        bytes_per_param = 4
        bytes_per_sample = 28 * 28 * 1  # MNIST-like
        
        # Centralized: transfer all data once
        centralized_data_transfer = self.total_samples * bytes_per_sample
        
        # Federated: model exchange per round
        fl_per_round = 2 * self.num_clients * self.model_params * bytes_per_param
        fl_total = num_rounds * fl_per_round
        
        return {
            'centralized_data_transfer_mb': centralized_data_transfer / (1024 * 1024),
            'fl_total_transfer_mb': fl_total / (1024 * 1024),
            'fl_per_round_mb': fl_per_round / (1024 * 1024),
            'fl_vs_centralized_ratio': fl_total / centralized_data_transfer,
            'breakeven_rounds': int(centralized_data_transfer / fl_per_round),
            'winner': 'FL' if fl_total < centralized_data_transfer else 'Centralized'
        }
    
    def compare_privacy(self) -> Dict[str, Any]:
        """
        Bandingkan privacy aspects
        """
        return {
            'centralized': {
                'data_exposure': 'HIGH - All raw data sent to server',
                'privacy_risk': 'Server has access to all training data',
                'compliance': 'May violate data sovereignty regulations',
                'attack_surface': 'Single point of data breach'
            },
            'federated': {
                'data_exposure': 'LOW - Only model updates shared',
                'privacy_risk': 'Potential gradient leakage attacks',
                'compliance': 'Better for GDPR, HIPAA compliance',
                'attack_surface': 'Distributed, harder to compromise all data',
                'enhancements': ['Differential Privacy', 'Secure Aggregation', 'Homomorphic Encryption']
            }
        }
    
    def compare_scalability(self) -> Dict[str, Any]:
        """
        Bandingkan scalability aspects
        """
        return {
            'centralized': {
                'server_compute': f'O(N×E×d) = O({self.total_samples}×epochs×{self.model_params})',
                'server_memory': f'O(N + d) - must store all data',
                'bottleneck': 'Server compute and storage',
                'scaling': 'Vertical scaling required (bigger server)'
            },
            'federated': {
                'server_compute': f'O(K×d) per round = O({self.num_clients}×{self.model_params})',
                'server_memory': f'O(K×d) for aggregation',
                'client_compute': f'O(n×E×d) per client',
                'bottleneck': 'Communication and synchronization',
                'scaling': 'Horizontal scaling (add more clients)'
            }
        }
    
    def compare_convergence(self) -> Dict[str, Any]:
        """
        Bandingkan convergence behavior
        """
        return {
            'centralized': {
                'convergence_rate': 'Faster per epoch',
                'data_efficiency': 'Full data available each iteration',
                'variance': 'Low - full batch possible',
                'typical_epochs': '10-100 epochs'
            },
            'federated': {
                'convergence_rate': 'Slower due to partial updates',
                'data_efficiency': 'Each round uses fraction of data',
                'variance': 'Higher - due to client sampling and local drift',
                'typical_rounds': '50-500 rounds',
                'factors': [
                    'Non-IID data slows convergence',
                    'Client drift with more local epochs',
                    'Partial participation increases variance'
                ]
            }
        }
    
    def compare_fault_tolerance(self) -> Dict[str, Any]:
        """
        Bandingkan fault tolerance
        """
        return {
            'centralized': {
                'single_point_failure': 'YES - server failure stops everything',
                'data_loss_risk': 'HIGH if server fails',
                'recovery': 'Must restart from checkpoint'
            },
            'federated': {
                'single_point_failure': 'PARTIAL - server failure stops coordination',
                'client_failure': 'Tolerable - other clients continue',
                'data_loss_risk': 'LOW - data stays on devices',
                'recovery': 'Can resume with available clients'
            }
        }
    
    def get_full_comparison(self, num_rounds: int = 50) -> Dict[str, Any]:
        """Get complete comparison"""
        return {
            'communication': self.compare_communication(num_rounds),
            'privacy': self.compare_privacy(),
            'scalability': self.compare_scalability(),
            'convergence': self.compare_convergence(),
            'fault_tolerance': self.compare_fault_tolerance()
        }
    
    def print_comparison_table(self, num_rounds: int = 50):
        """Print formatted comparison table"""
        comparison = self.get_full_comparison(num_rounds)
        
        print("\n" + "=" * 70)
        print("FEDERATED LEARNING vs CENTRALIZED TRAINING COMPARISON")
        print("=" * 70)
        
        print("\n📡 COMMUNICATION:")
        comm = comparison['communication']
        print(f"  Centralized data transfer: {comm['centralized_data_transfer_mb']:.2f} MB")
        print(f"  FL total ({num_rounds} rounds): {comm['fl_total_transfer_mb']:.2f} MB")
        print(f"  Break-even at: {comm['breakeven_rounds']} rounds")
        print(f"  Winner: {comm['winner']}")
        
        print("\n🔒 PRIVACY:")
        print("  Centralized:")
        print(f"    - Data exposure: {comparison['privacy']['centralized']['data_exposure']}")
        print("  Federated:")
        print(f"    - Data exposure: {comparison['privacy']['federated']['data_exposure']}")
        print(f"    - Enhancements: {', '.join(comparison['privacy']['federated']['enhancements'])}")
        
        print("\n📈 SCALABILITY:")
        print("  Centralized:")
        print(f"    - Server compute: {comparison['scalability']['centralized']['server_compute']}")
        print(f"    - Bottleneck: {comparison['scalability']['centralized']['bottleneck']}")
        print("  Federated:")
        print(f"    - Server compute: {comparison['scalability']['federated']['server_compute']}")
        print(f"    - Bottleneck: {comparison['scalability']['federated']['bottleneck']}")
        
        print("\n⚡ CONVERGENCE:")
        print("  Centralized: Faster, lower variance, 10-100 epochs typical")
        print("  Federated: Slower, higher variance, 50-500 rounds typical")
        
        print("\n🛡️ FAULT TOLERANCE:")
        print("  Centralized: Single point of failure")
        print("  Federated: Distributed, tolerates client failures")
        
        print("\n" + "=" * 70)


if __name__ == "__main__":
    # Test complexity analyzer
    print("Testing FL Complexity Analyzer...")
    
    analyzer = FLComplexityAnalyzer(
        num_clients=10,
        model_params=100000,  # ~100K parameters
        samples_per_client=500,
        local_epochs=5,
        batch_size=32,
        num_rounds=50
    )
    
    analyzer.print_summary()
    
    # Test comparator
    print("\n\nTesting FL vs Centralized Comparator...")
    
    comparator = CentralizedVsFLComparator(
        num_clients=10,
        model_params=100000,
        total_samples=5000
    )
    
    comparator.print_comparison_table()
