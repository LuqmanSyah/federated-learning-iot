# Federated Learning untuk IoT - Dokumentasi Lengkap

## 📋 Deskripsi Proyek

Proyek ini mengimplementasikan sistem **Federated Learning (FL)** yang efisien untuk lingkungan **Internet of Things (IoT)**. Fokus utama meliputi:

1. **Desain Skema FL**: Local training + Global aggregation
2. **Analisis Kompleksitas**: Jaringan dan sinkronisasi
3. **Evaluasi Komparatif**: FL vs Centralized training
4. **Simulasi Algoritma**: Sequence diagram dan alur sistem

---

## 🏗️ Arsitektur Sistem

```
┌─────────────────────────────────────────────────────────────────────────┐
│                        FEDERATED LEARNING IoT SYSTEM                     │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│    ┌─────────────────────────────────────────────────────────────┐     │
│    │                    CENTRAL SERVER                           │     │
│    │  ┌─────────────┐  ┌─────────────┐  ┌─────────────┐        │     │
│    │  │   Global    │  │ Aggregator  │  │  Evaluator  │        │     │
│    │  │   Model     │  │  (FedAvg)   │  │             │        │     │
│    │  └─────────────┘  └─────────────┘  └─────────────┘        │     │
│    └─────────────────────────────────────────────────────────────┘     │
│                              │                                          │
│               ┌──────────────┼──────────────┐                          │
│               │              │              │                          │
│               ▼              ▼              ▼                          │
│    ┌──────────────┐ ┌──────────────┐ ┌──────────────┐                 │
│    │  IoT Client  │ │  IoT Client  │ │  IoT Client  │                 │
│    │      1       │ │      2       │ │      N       │                 │
│    │ ┌──────────┐ │ │ ┌──────────┐ │ │ ┌──────────┐ │                 │
│    │ │Local Data│ │ │ │Local Data│ │ │ │Local Data│ │                 │
│    │ │  Model   │ │ │ │  Model   │ │ │ │  Model   │ │                 │
│    │ │ Trainer  │ │ │ │ Trainer  │ │ │ │ Trainer  │ │                 │
│    │ └──────────┘ │ │ └──────────┘ │ │ └──────────┘ │                 │
│    └──────────────┘ └──────────────┘ └──────────────┘                 │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 📊 Sequence Diagram - FL Training Round

```
┌─────────┐          ┌──────────────┐          ┌─────────┐          ┌─────────┐
│ Server  │          │   Network    │          │Client 1 │          │Client K │
└────┬────┘          └──────┬───────┘          └────┬────┘          └────┬────┘
     │                      │                       │                     │
     │  1. Select Clients   │                       │                     │
     │─────────────────────>│                       │                     │
     │                      │                       │                     │
     │  2. Broadcast Global Model                   │                     │
     │──────────────────────────────────────────────>────────────────────>│
     │                      │                       │                     │
     │                      │   3. Local Training   │                     │
     │                      │   (E epochs)          │                     │
     │                      │                       │◄────────────────────│
     │                      │                       │                     │
     │  4. Upload Model Updates                     │                     │
     │<──────────────────────────────────────────────<────────────────────│
     │                      │                       │                     │
     │  5. Aggregate Updates│                       │                     │
     │  (FedAvg/FedProx)    │                       │                     │
     │─────────────────────>│                       │                     │
     │                      │                       │                     │
     │  6. Update Global Model                      │                     │
     │◄─────────────────────│                       │                     │
     │                      │                       │                     │
     │  7. Repeat for T rounds                      │                     │
     │                      │                       │                     │
```

---

## 🔄 Skema Federated Learning

### Local Training (Client-Side)

```python
# Pada setiap IoT client:
for epoch in range(local_epochs):
    for batch in local_data:
        # Forward pass
        predictions = model(batch.features)
        loss = criterion(predictions, batch.labels)

        # FedProx: Add proximal term
        if fedprox:
            loss += (mu/2) * ||model.params - global_params||²

        # Backward pass
        loss.backward()
        optimizer.step()

# Return updated model
return model.state_dict()
```

### Global Aggregation (Server-Side)

```python
# FedAvg Aggregation
def aggregate(client_updates):
    global_params = {}
    total_samples = sum(u.num_samples for u in client_updates)

    for param_name in model.param_names:
        weighted_sum = 0
        for update in client_updates:
            weight = update.num_samples / total_samples
            weighted_sum += weight * update.params[param_name]
        global_params[param_name] = weighted_sum

    return global_params
```

---

## 📈 Analisis Kompleksitas

### 1. Computation Complexity

| Component                      | Complexity                 | Description                            |
| ------------------------------ | -------------------------- | -------------------------------------- |
| Client Training (per round)    | O(E × n/B × d)             | E epochs, n samples, B batch, d params |
| Server Aggregation (per round) | O(K × d)                   | K clients, d params                    |
| **Total (T rounds)**           | **O(T × K × E × n/B × d)** | Dominated by client training           |

### 2. Communication Complexity

| Direction                  | Per Round               | Total            |
| -------------------------- | ----------------------- | ---------------- |
| Download (Server → Client) | K × d × 4 bytes         | T × K × d × 4    |
| Upload (Client → Server)   | K × d × 4 bytes         | T × K × d × 4    |
| **Total**                  | **2 × K × d × 4 bytes** | **O(T × K × d)** |

### 3. Memory Complexity

| Component | Complexity | Notes              |
| --------- | ---------- | ------------------ |
| Client    | O(d + B)   | Model + batch      |
| Server    | O(K × d)   | Aggregation buffer |

### 4. Synchronization Overhead

```
Synchronous FL:
┌────────────────────────────────────────────────────────┐
│ Round Time = max(client_training_times)                │
│ Idle Time = Σ (max_time - client_time)                │
│ Efficiency = 1 - (idle_time / total_time)             │
└────────────────────────────────────────────────────────┘

Asynchronous FL:
┌────────────────────────────────────────────────────────┐
│ Round Time ≈ mean(client_training_times)              │
│ Trade-off: Faster but potential staleness issues      │
└────────────────────────────────────────────────────────┘
```

---

## ⚖️ Evaluasi: Federated vs Centralized Training

### Kelebihan Federated Learning

| Aspect              | Federated Learning          | Centralized                 |
| ------------------- | --------------------------- | --------------------------- |
| **Privacy**         | ✅ Data tetap di device     | ❌ Semua data di server     |
| **Bandwidth**       | ✅ Hanya model params       | ❌ Transfer semua data      |
| **Scalability**     | ✅ Horizontal (add clients) | ❌ Vertical (bigger server) |
| **Fault Tolerance** | ✅ Toleran client failure   | ❌ Single point of failure  |
| **Compliance**      | ✅ GDPR/HIPAA friendly      | ❌ May violate regulations  |

### Kekurangan Federated Learning

| Aspect           | Federated Learning       | Centralized             |
| ---------------- | ------------------------ | ----------------------- |
| **Convergence**  | ❌ Slower, more rounds   | ✅ Faster convergence   |
| **Data Quality** | ❌ Non-IID issues        | ✅ Full control         |
| **Complexity**   | ❌ More complex system   | ✅ Simpler architecture |
| **Debugging**    | ❌ Distributed debugging | ✅ Centralized logs     |

### Trade-off Analysis

```
                    Privacy
                       ▲
                       │
                  FL   │
                 ●     │
                       │
    ◄──────────────────┼──────────────────►
    Communication      │           Accuracy
    Efficient          │
                       │     ● Centralized
                       │
                       ▼
                   Convergence
                     Speed
```

---

## 🔧 Algoritma Aggregation

### 1. FedAvg (Federated Averaging)

```
θ_global = Σ (n_k / n_total) × θ_k
```

- **Pro**: Simple, communication-efficient
- **Con**: Struggles with non-IID data

### 2. FedProx

```
Local objective: min F_k(θ) + (μ/2)||θ - θ_global||²
```

- **Pro**: Better for heterogeneous data
- **Con**: Extra hyperparameter μ

### 3. FedAvgM (with Momentum)

```
v_t = β × v_{t-1} + (θ_agg - θ_global)
θ_global = θ_global + v_t
```

- **Pro**: Faster convergence
- **Con**: More server memory

---

## 📁 Struktur Proyek

```
testing-ml/
├── fl_iot/
│   ├── __init__.py        # Package initialization
│   ├── models.py          # Neural network models
│   ├── client.py          # IoT client implementation
│   ├── server.py          # FL server implementation
│   ├── aggregation.py     # Aggregation algorithms
│   ├── network.py         # Network simulation
│   ├── analysis.py        # Complexity analysis
│   ├── centralized.py     # Centralized baseline
│   └── utils.py           # Utilities
├── simulation.py          # Main simulation script
├── config.yaml            # Configuration file
├── requirements.txt       # Dependencies
└── README.md              # This documentation
```

---

## 🚀 Cara Menjalankan

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Quick Demo

```bash
python simulation.py --quick
```

### 3. Full Simulation

```bash
python simulation.py --output ./results
```

### 4. Custom Configuration

```bash
python simulation.py --config config.yaml --output ./results
```

---

## 📊 Output Simulasi

Simulasi menghasilkan:

1. **Training History Plot** (`fl_training_history.png`)

   - Test accuracy over rounds
   - Training loss progression
   - Communication cost accumulation

2. **Data Distribution Plot** (`data_distribution.png`)

   - Samples per client
   - Class distribution heatmap (Non-IID visualization)

3. **Comparison Plot** (`comparison.png`)
   - FL vs Centralized accuracy
   - Convergence curves
   - Communication cost comparison

---

## 📚 Referensi

1. McMahan, B., et al. (2017). "Communication-Efficient Learning of Deep Networks from Decentralized Data" (FedAvg)

2. Li, T., et al. (2020). "Federated Optimization in Heterogeneous Networks" (FedProx)

3. Hsu, T., et al. (2019). "Measuring the Effects of Non-Identical Data Distribution for Federated Visual Classification"

4. Kairouz, P., et al. (2021). "Advances and Open Problems in Federated Learning"

---

## 📝 Lisensi

MIT License - Bebas digunakan untuk keperluan akademik dan penelitian.
