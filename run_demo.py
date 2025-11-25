"""
Quick Demo Script untuk Federated Learning IoT
"""

import sys
sys.path.insert(0, '.')

print('=' * 60)
print('FEDERATED LEARNING IoT - QUICK DEMO')
print('=' * 60)

from fl_iot.utils import generate_synthetic_data, set_seed
from fl_iot.client import IoTClientManager
from fl_iot.server import FederatedServer
from fl_iot.network import NetworkSimulator, NetworkConfig
from fl_iot.analysis import FLComplexityAnalyzer
from fl_iot.models import create_model

# Setup
set_seed(42)
print('\n[1] Generating synthetic IoT data...')
x_train, y_train, x_test, y_test = generate_synthetic_data(n_train=2000, n_test=500, n_classes=5)
print(f'    Training samples: {len(x_train)}')
print(f'    Test samples: {len(x_test)}')

# Model config - use MLP for faster demo
model_config = {'model_type': 'mlp', 'input_size': 784, 'num_classes': 5}

# Create clients
print('\n[2] Creating IoT clients...')
NUM_CLIENTS = 5
client_manager = IoTClientManager(
    num_clients=NUM_CLIENTS,
    model_config=model_config,
    learning_rate=0.01,
    local_epochs=2,
    batch_size=32
)

# Reshape data for MLP and distribute
x_train_flat = x_train.reshape(x_train.shape[0], -1)
x_test_flat = x_test.reshape(x_test.shape[0], -1)

# Non-IID distribution
print(f'    Distributing data (Non-IID) to {NUM_CLIENTS} clients...')
client_manager.distribute_data_non_iid(x_train_flat, y_train)

# Show data distribution
client_stats = client_manager.get_all_data_statistics()
for i, stats in enumerate(client_stats):
    classes = list(stats['label_distribution'].keys())
    print(f'    Client {i}: {stats["num_samples"]} samples, classes: {classes}')

# Network simulation
print('\n[3] Setting up network simulation...')
network_sim = NetworkSimulator()
network_sim.randomize_conditions(list(range(NUM_CLIENTS)))
for cid in range(NUM_CLIENTS):
    condition = network_sim.get_client_condition(cid)
    print(f'    Client {cid} network: {condition.value}')

# Complexity analysis
print('\n[4] Complexity Analysis...')
temp_model = create_model(**model_config)
model_params = sum(p.numel() for p in temp_model.parameters())
print(f'    Model parameters: {model_params:,}')

analyzer = FLComplexityAnalyzer(
    num_clients=NUM_CLIENTS,
    model_params=model_params,
    samples_per_client=400,
    local_epochs=2,
    batch_size=32,
    num_rounds=10
)
comm = analyzer.analyze_communication()
print(f'    Communication per round: {comm["total_per_round_mb"]:.2f} MB')
print(f'    Total communication (10 rounds): {comm["total_mb"]:.2f} MB')

# FL Training
print('\n[5] Starting Federated Learning...')
fl_server = FederatedServer(
    model_config=model_config,
    aggregation_method='fedavg'
)

# Initial evaluation
init_metrics = fl_server.evaluate(x_test_flat, y_test)
print(f'    Initial accuracy: {init_metrics["accuracy"]:.4f}')

# Train for 10 rounds
NUM_ROUNDS = 10
print(f'\n    Training for {NUM_ROUNDS} rounds (50% client participation)...')
results = fl_server.run_federated_training(
    clients=client_manager.clients,
    num_rounds=NUM_ROUNDS,
    x_test=x_test_flat,
    y_test=y_test,
    client_fraction=0.5,
    eval_frequency=2,
    verbose=False
)

print(f'\n    Training complete!')
print(f'    Final accuracy: {results["final_accuracy"]:.4f}')
print(f'    Total communication: {results["total_communication_cost_mb"]:.2f} MB')

# Summary
print('\n' + '=' * 60)
print('SUMMARY')
print('=' * 60)
print(f'Clients: {NUM_CLIENTS}')
print(f'Rounds: {NUM_ROUNDS}')
print(f'Data distribution: Non-IID')
print(f'Aggregation: FedAvg')
init_acc = init_metrics["accuracy"] * 100
final_acc = results["final_accuracy"] * 100
print(f'Accuracy improvement: {init_acc:.1f}% -> {final_acc:.1f}%')
print(f'Communication cost: {results["total_communication_cost_mb"]:.2f} MB')
print('=' * 60)
