"""
Main Simulation Script untuk Federated Learning IoT

Script utama untuk menjalankan simulasi FL lengkap dengan:
- Setup environment
- Data preparation
- FL training
- Centralized comparison
- Analysis dan visualization
"""

import os
import sys
import argparse
import numpy as np
from datetime import datetime

# Add project to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fl_iot.client import IoTClientManager
from fl_iot.server import FederatedServer
from fl_iot.network import NetworkSimulator, NetworkConfig, NetworkCondition, NetworkTopology
from fl_iot.analysis import FLComplexityAnalyzer, CentralizedVsFLComparator
from fl_iot.centralized import CentralizedTrainer, run_comparison_experiment
from fl_iot.utils import (
    load_config, set_seed, generate_synthetic_data,
    plot_training_history, plot_client_data_distribution, plot_comparison
)


def run_full_simulation(config_path: str = None, output_dir: str = "./results"):
    """
    Run simulasi FL lengkap
    
    Args:
        config_path: Path ke config file (optional)
        output_dir: Directory untuk output
    """
    print("=" * 70)
    print("FEDERATED LEARNING FOR IoT - FULL SIMULATION")
    print("=" * 70)
    print(f"Started at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # ==========================================
    # 1. SETUP
    # ==========================================
    print("\n" + "=" * 50)
    print("PHASE 1: SETUP")
    print("=" * 50)
    
    # Default configuration
    config = {
        'random_seed': 42,
        'num_clients': 10,
        'data_distribution': 'non_iid',
        'model_type': 'cnn',
        'num_classes': 10,
        'fl_rounds': 30,
        'local_epochs': 3,
        'batch_size': 32,
        'learning_rate': 0.01,
        'client_fraction': 0.5,
        'aggregation_method': 'fedavg'
    }
    
    # Load config if provided
    if config_path and os.path.exists(config_path):
        loaded_config = load_config(config_path)
        config.update(loaded_config)
        print(f"Loaded configuration from {config_path}")
    
    set_seed(config['random_seed'])
    
    print("\nConfiguration:")
    for key, value in config.items():
        print(f"  • {key}: {value}")
    
    # ==========================================
    # 2. DATA PREPARATION
    # ==========================================
    print("\n" + "=" * 50)
    print("PHASE 2: DATA PREPARATION")
    print("=" * 50)
    
    # Generate synthetic data (like MNIST)
    print("Generating synthetic IoT sensor data...")
    x_train, y_train, x_test, y_test = generate_synthetic_data(
        n_train=6000,
        n_test=1000,
        n_classes=config['num_classes']
    )
    
    print(f"  Training samples: {len(x_train)}")
    print(f"  Test samples: {len(x_test)}")
    print(f"  Features shape: {x_train.shape}")
    print(f"  Classes: {config['num_classes']}")
    
    # ==========================================
    # 3. NETWORK SIMULATION SETUP
    # ==========================================
    print("\n" + "=" * 50)
    print("PHASE 3: NETWORK SIMULATION SETUP")
    print("=" * 50)
    
    # Create network simulator
    network_config = NetworkConfig(
        min_delay_ms=10,
        max_delay_ms=500,
        packet_loss_rate=0.05,
        bandwidth_kbps=1000
    )
    network_sim = NetworkSimulator(network_config)
    
    # Assign random network conditions
    client_ids = list(range(config['num_clients']))
    network_sim.randomize_conditions(client_ids, seed=config['random_seed'])
    
    print("Network conditions per client:")
    for cid in client_ids:
        condition = network_sim.get_client_condition(cid)
        print(f"  Client {cid}: {condition.value}")
    
    # Setup network topology
    topology = NetworkTopology()
    topology.add_server()
    for cid in client_ids:
        topology.add_client(cid)
    
    print(f"\nNetwork topology:")
    complexity = topology.get_network_complexity()
    for key, value in complexity.items():
        print(f"  • {key}: {value}")
    
    # ==========================================
    # 4. CLIENT SETUP
    # ==========================================
    print("\n" + "=" * 50)
    print("PHASE 4: IoT CLIENT SETUP")
    print("=" * 50)
    
    model_config = {
        'model_type': config['model_type'],
        'input_channels': 1,
        'num_classes': config['num_classes']
    }
    
    client_manager = IoTClientManager(
        num_clients=config['num_clients'],
        model_config=model_config,
        learning_rate=config['learning_rate'],
        local_epochs=config['local_epochs'],
        batch_size=config['batch_size']
    )
    
    # Distribute data
    print(f"\nDistributing data ({config['data_distribution']})...")
    if config['data_distribution'] == 'iid':
        client_manager.distribute_data_iid(x_train, y_train)
    else:
        client_manager.distribute_data_non_iid(x_train, y_train)
    
    # Show data statistics
    client_stats = client_manager.get_all_data_statistics()
    print("\nClient data distribution:")
    for i, stats in enumerate(client_stats):
        print(f"  Client {i}: {stats['num_samples']} samples, {stats['num_classes']} classes")
    
    # Plot data distribution
    try:
        plot_client_data_distribution(
            client_stats,
            save_path=os.path.join(output_dir, 'data_distribution.png')
        )
    except Exception as e:
        print(f"  (Could not save plot: {e})")
    
    # ==========================================
    # 5. COMPLEXITY ANALYSIS
    # ==========================================
    print("\n" + "=" * 50)
    print("PHASE 5: COMPLEXITY ANALYSIS")
    print("=" * 50)
    
    # Get model parameter count
    from fl_iot.models import create_model
    temp_model = create_model(**model_config)
    model_params = sum(p.numel() for p in temp_model.parameters())
    
    analyzer = FLComplexityAnalyzer(
        num_clients=config['num_clients'],
        model_params=model_params,
        samples_per_client=len(x_train) // config['num_clients'],
        local_epochs=config['local_epochs'],
        batch_size=config['batch_size'],
        num_rounds=config['fl_rounds']
    )
    
    analyzer.print_summary()
    
    # ==========================================
    # 6. FEDERATED LEARNING TRAINING
    # ==========================================
    print("\n" + "=" * 50)
    print("PHASE 6: FEDERATED LEARNING TRAINING")
    print("=" * 50)
    
    # Create FL server
    fl_server = FederatedServer(
        model_config=model_config,
        aggregation_method=config['aggregation_method']
    )
    
    print(f"\nModel info: {fl_server.get_model_info()}")
    
    # Run FL training
    print(f"\nStarting FL training for {config['fl_rounds']} rounds...")
    fl_results = fl_server.run_federated_training(
        clients=client_manager.clients,
        num_rounds=config['fl_rounds'],
        x_test=x_test,
        y_test=y_test,
        client_fraction=config['client_fraction'],
        eval_frequency=1,
        verbose=True
    )
    
    print(f"\n✅ FL Training Complete!")
    print(f"   Final accuracy: {fl_results['final_accuracy']:.4f}")
    print(f"   Total communication: {fl_results['total_communication_cost_mb']:.2f} MB")
    
    # Plot FL training history
    try:
        plot_training_history(
            fl_results['training_history'],
            save_path=os.path.join(output_dir, 'fl_training_history.png')
        )
    except Exception as e:
        print(f"  (Could not save plot: {e})")
    
    # ==========================================
    # 7. CENTRALIZED TRAINING BASELINE
    # ==========================================
    print("\n" + "=" * 50)
    print("PHASE 7: CENTRALIZED TRAINING BASELINE")
    print("=" * 50)
    
    set_seed(config['random_seed'])  # Reset for fair comparison
    
    centralized_trainer = CentralizedTrainer(
        model_config=model_config,
        learning_rate=config['learning_rate'],
        batch_size=config['batch_size']
    )
    
    # Match total computation roughly
    centralized_epochs = config['fl_rounds'] * config['local_epochs'] // 5
    
    print(f"\nStarting centralized training for {centralized_epochs} epochs...")
    centralized_results = centralized_trainer.train(
        x_train, y_train, x_test, y_test,
        num_epochs=centralized_epochs,
        verbose=True
    )
    
    print(f"\n✅ Centralized Training Complete!")
    print(f"   Final accuracy: {centralized_results['final_accuracy']:.4f}")
    
    # ==========================================
    # 8. COMPARISON & EVALUATION
    # ==========================================
    print("\n" + "=" * 50)
    print("PHASE 8: COMPARISON & EVALUATION")
    print("=" * 50)
    
    # Comparison metrics
    comparator = CentralizedVsFLComparator(
        num_clients=config['num_clients'],
        model_params=model_params,
        total_samples=len(x_train)
    )
    
    comparator.print_comparison_table(num_rounds=config['fl_rounds'])
    
    # Plot comparison
    try:
        plot_comparison(
            fl_results, centralized_results,
            save_path=os.path.join(output_dir, 'comparison.png')
        )
    except Exception as e:
        print(f"  (Could not save plot: {e})")
    
    # ==========================================
    # 9. NETWORK SIMULATION RESULTS
    # ==========================================
    print("\n" + "=" * 50)
    print("PHASE 9: NETWORK SIMULATION RESULTS")
    print("=" * 50)
    
    # Simulate network communication
    model_size_bytes = model_params * 4
    network_stats = network_sim.simulate_round_communication(
        client_ids,
        model_size_bytes
    )
    
    print("\nSimulated network round statistics:")
    for key, value in network_stats.items():
        if isinstance(value, float):
            print(f"  • {key}: {value:.4f}")
        else:
            print(f"  • {key}: {value}")
    
    overall_network = network_sim.get_network_statistics()
    print("\nOverall network statistics:")
    for key, value in overall_network.items():
        if isinstance(value, float):
            print(f"  • {key}: {value:.4f}")
        else:
            print(f"  • {key}: {value}")
    
    # ==========================================
    # 10. FINAL SUMMARY
    # ==========================================
    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)
    
    print(f"""
┌─────────────────────────────────────────────────────────────────────┐
│                    SIMULATION RESULTS                                │
├─────────────────────────────────────────────────────────────────────┤
│  FEDERATED LEARNING                                                 │
│    • Final Accuracy: {fl_results['final_accuracy']:.4f}                                        │
│    • Total Rounds: {config['fl_rounds']}                                                │
│    • Communication Cost: {fl_results['total_communication_cost_mb']:.2f} MB                              │
│    • Data Distribution: {config['data_distribution'].upper()}                                       │
├─────────────────────────────────────────────────────────────────────┤
│  CENTRALIZED TRAINING                                               │
│    • Final Accuracy: {centralized_results['final_accuracy']:.4f}                                        │
│    • Total Epochs: {centralized_epochs}                                                 │
│    • Data Transfer: {centralized_results['total_data_transferred_mb']:.2f} MB (one-time)                        │
├─────────────────────────────────────────────────────────────────────┤
│  COMPARISON                                                         │
│    • Accuracy Gap: {abs(fl_results['final_accuracy'] - centralized_results['final_accuracy']):.4f}                                          │
│    • FL Communication Overhead: {'Higher' if fl_results['total_communication_cost_mb'] > centralized_results['total_data_transferred_mb'] else 'Lower'}                             │
│    • Privacy: FL preserves data locality                           │
└─────────────────────────────────────────────────────────────────────┘
""")
    
    print(f"\nResults saved to: {output_dir}")
    print(f"Completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return {
        'fl_results': fl_results,
        'centralized_results': centralized_results,
        'network_stats': overall_network,
        'config': config
    }


def run_quick_demo():
    """Run a quick demo with minimal settings"""
    print("Running quick FL demo...")
    
    from fl_iot.utils import generate_synthetic_data, set_seed
    
    set_seed(42)
    
    # Small dataset
    x_train, y_train, x_test, y_test = generate_synthetic_data(
        n_train=1000, n_test=200, n_classes=5
    )
    
    # Model config
    model_config = {
        'model_type': 'mlp',
        'input_size': 784,
        'num_classes': 5
    }
    
    # Quick FL training
    client_manager = IoTClientManager(
        num_clients=5,
        model_config=model_config,
        local_epochs=2,
        batch_size=32
    )
    
    # Reshape for MLP
    x_train_flat = x_train.reshape(x_train.shape[0], -1)
    x_test_flat = x_test.reshape(x_test.shape[0], -1)
    
    client_manager.distribute_data_iid(x_train_flat, y_train)
    
    fl_server = FederatedServer(
        model_config=model_config,
        aggregation_method='fedavg'
    )
    
    results = fl_server.run_federated_training(
        clients=client_manager.clients,
        num_rounds=10,
        x_test=x_test_flat,
        y_test=y_test,
        client_fraction=1.0,
        verbose=True
    )
    
    print(f"\nDemo complete! Final accuracy: {results['final_accuracy']:.4f}")
    
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Federated Learning IoT Simulation')
    parser.add_argument('--config', type=str, help='Path to config file')
    parser.add_argument('--output', type=str, default='./results', help='Output directory')
    parser.add_argument('--quick', action='store_true', help='Run quick demo')
    
    args = parser.parse_args()
    
    if args.quick:
        run_quick_demo()
    else:
        run_full_simulation(config_path=args.config, output_dir=args.output)
