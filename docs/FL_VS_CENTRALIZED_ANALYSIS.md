# Analisis Kelebihan dan Kekurangan: Federated Learning vs Centralized Training

## Executive Summary

Dokumen ini menyajikan evaluasi komprehensif antara **Federated Learning (FL)** dan **Centralized Training** untuk aplikasi IoT, meliputi aspek teknis, operasional, dan praktis.

---

## 1. Perbandingan Arsitektur

### Centralized Training

```
┌─────────────────────────────────────────────────────────────────┐
│                      CENTRALIZED ARCHITECTURE                    │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│     ┌──────────┐     ┌──────────┐     ┌──────────┐             │
│     │ Device 1 │     │ Device 2 │     │ Device N │             │
│     │  (Data)  │     │  (Data)  │     │  (Data)  │             │
│     └────┬─────┘     └────┬─────┘     └────┬─────┘             │
│          │                │                │                    │
│          │    Transfer All Raw Data        │                    │
│          └────────────────┼────────────────┘                    │
│                           ▼                                     │
│                   ┌──────────────┐                              │
│                   │              │                              │
│                   │   CENTRAL    │                              │
│                   │   SERVER     │                              │
│                   │              │                              │
│                   │  - All Data  │                              │
│                   │  - Training  │                              │
│                   │  - Model     │                              │
│                   │              │                              │
│                   └──────────────┘                              │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘

Karakteristik:
✓ Data terpusat di satu lokasi
✓ Training di server dengan full compute power
✓ Simple architecture
✗ Privacy concerns - semua raw data exposed
✗ High bandwidth untuk transfer data
```

### Federated Learning

```
┌─────────────────────────────────────────────────────────────────┐
│                    FEDERATED ARCHITECTURE                        │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│     ┌──────────────────┐                                        │
│     │   CENTRAL SERVER │                                        │
│     │                  │                                        │
│     │  - Global Model  │                                        │
│     │  - Aggregation   │                                        │
│     │  - Coordination  │                                        │
│     └────────┬─────────┘                                        │
│              │                                                   │
│    ┌─────────┴─────────┬─────────────────┐                      │
│    │                   │                 │                      │
│    ▼                   ▼                 ▼                      │
│ ┌──────────┐      ┌──────────┐      ┌──────────┐               │
│ │ Device 1 │      │ Device 2 │      │ Device N │               │
│ │          │      │          │      │          │               │
│ │ - Local  │      │ - Local  │      │ - Local  │               │
│ │   Data   │      │   Data   │      │   Data   │               │
│ │ - Local  │      │ - Local  │      │ - Local  │               │
│ │   Model  │      │   Model  │      │   Model  │               │
│ │ - Local  │      │ - Local  │      │ - Local  │               │
│ │   Train  │      │   Train  │      │   Train  │               │
│ └──────────┘      └──────────┘      └──────────┘               │
│                                                                  │
│   ↑↓ Model Params Only (NOT Raw Data)                           │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘

Karakteristik:
✓ Data tetap di device (privacy preserved)
✓ Only model updates transferred
✓ Scalable - distributed compute
✗ More complex coordination
✗ Non-IID data challenges
```

---

## 2. Kelebihan Federated Learning

### 2.1 Privacy & Data Security 🔒

| Aspect               | FL Advantage                 | Impact                      |
| -------------------- | ---------------------------- | --------------------------- |
| **Data Locality**    | Raw data never leaves device | Eliminates data breach risk |
| **Minimum Exposure** | Only model gradients shared  | Harder to reconstruct data  |
| **Compliance**       | GDPR, HIPAA compatible       | Legal compliance easier     |
| **User Trust**       | Users keep their data        | Higher adoption rates       |

```
Privacy Comparison:

Centralized:        Federated:
┌─────────┐         ┌─────────┐
│ Raw     │         │ Model   │
│ Images  │ ─────>  │ Params  │ ─────>
│ Text    │ Server  │ Only    │ Server
│ Audio   │         │ (∇θ)    │
└─────────┘         └─────────┘
   HIGH                LOW
   RISK               RISK
```

### 2.2 Communication Efficiency 📡

```
Scenario: 10,000 IoT devices, 1MB data each, 100KB model

Centralized Data Transfer:
  Total = 10,000 × 1 MB = 10 GB (one-time)

Federated Model Transfer (100 rounds, 50% participation):
  Per Round = 5,000 × 100 KB × 2 = 1 GB
  Total = 100 × 1 GB = 100 GB

HOWEVER, with compression techniques:
  FL with gradient compression: ~10-20 GB total

PLUS privacy benefit: Raw data never transmitted!
```

### 2.3 Scalability 📈

```
Scaling Comparison:

Centralized:                    Federated:

  ┌─────────────────┐           ┌─────────────────┐
  │     SERVER      │           │     SERVER      │
  │  CPU: 100%      │           │  CPU: 20%       │
  │  RAM: 100%      │           │  RAM: 30%       │
  │  Storage: 100%  │           │  Coordination   │
  └─────────────────┘           └────────┬────────┘
         │                               │
  All computation              Distributed computation
  centralized
                                    ┌────┴────┐
                                    │         │
                               ┌────┴────┐ ┌──┴────┐
                               │Device 1 │ │Device │
                               │Compute  │ │   N   │
                               └─────────┘ └───────┘

Scaling: Add bigger server      Scaling: Add more devices
         (Vertical)                      (Horizontal)
```

### 2.4 Fault Tolerance 🛡️

```
Failure Scenarios:

Centralized - Server Failure:
┌─────────────────────────────────────────┐
│  Server ████ DOWN                       │
│                                         │
│  Result: TOTAL SYSTEM FAILURE           │
│  - All training stops                   │
│  - Potential data loss                  │
│  - Must restart from checkpoint         │
└─────────────────────────────────────────┘

Federated - Client Failure:
┌─────────────────────────────────────────┐
│  Client 3 ████ DOWN                     │
│                                         │
│  Result: PARTIAL DEGRADATION            │
│  - Training continues with K-1 clients  │
│  - No data loss (data on other devices) │
│  - System self-heals when client returns│
└─────────────────────────────────────────┘
```

### 2.5 Edge Computing Benefits 🌐

- **Reduced Latency**: Processing happens closer to data source
- **Bandwidth Saving**: No need to upload raw sensor data
- **Real-time Inference**: Model available locally on device
- **Offline Capability**: Can function without constant connectivity

---

## 3. Kekurangan Federated Learning

### 3.1 Non-IID Data Problem ⚠️

```
IID vs Non-IID Data Distribution:

IID (Ideal):
┌───────────────────────────────────────────────────────┐
│ Client 1: [A B C D E F G H I J] - All classes        │
│ Client 2: [A B C D E F G H I J] - All classes        │
│ Client 3: [A B C D E F G H I J] - All classes        │
└───────────────────────────────────────────────────────┘
→ Easy to train, converges well

Non-IID (Real IoT):
┌───────────────────────────────────────────────────────┐
│ Client 1: [A A A A B B]        - Only class A, B     │
│ Client 2: [C C C C C C D D]    - Only class C, D     │
│ Client 3: [E E F F G G H H]    - Only class E-H      │
└───────────────────────────────────────────────────────┘
→ Client drift, slow convergence, accuracy loss

Impact:
- Convergence 2-5x slower
- Final accuracy 5-15% lower
- Requires techniques like FedProx, Scaffold
```

### 3.2 Communication Overhead 📶

```
Communication Bottleneck Analysis:

Per FL Round:
┌─────────────────────────────────────────┐
│                                         │
│   Server  ←──── K × model_size ─────    │
│     │                                   │
│     └────── K × model_size ────────→    │
│                                         │
│   Total: 2 × K × d × 4 bytes           │
│                                         │
│   Example: K=100, d=1M params          │
│   Per Round: 2 × 100 × 1M × 4 = 800 MB │
│   100 Rounds: 80 GB total              │
│                                         │
└─────────────────────────────────────────┘

Mitigation Strategies:
- Gradient compression
- Sparse updates
- Quantization
- Client subsampling
```

### 3.3 Synchronization Challenges ⏱️

```
Straggler Problem:

Round without stragglers:
Time ──────────────────────────────────────────────>
Client 1: ████████░░░░ Done
Client 2: ████████████ Done
Client 3: ██████░░░░░░ Done
                     ↑
              All finish ~same time

Round with stragglers:
Time ──────────────────────────────────────────────>
Client 1: ████████░░░░░░░░░░░░░░░░ Done (fast device)
Client 2: ████████████████████████████████ Done (slow)
Client 3: ██████░░░░░░░░░░░░░░░░░░ Done
                                        ↑
                          Must wait for slowest!

Impact:
- Round time = max(all clients)
- Fast clients idle, wasting resources
- System efficiency: 40-60% typical
```

### 3.4 Model Complexity Limits 🔧

```
IoT Device Constraints:

Typical IoT Device:
┌─────────────────────────────────────────┐
│  RAM: 512 MB - 4 GB                     │
│  Storage: 4 GB - 32 GB                  │
│  Compute: Low-power CPU/NPU             │
│  Battery: Limited                       │
└─────────────────────────────────────────┘

Model Size Limits:
┌─────────────────────────────────────────┐
│  Small MLP:    ~100 KB   ✓ OK           │
│  LeNet:        ~250 KB   ✓ OK           │
│  MobileNet:    ~14 MB    ⚠ Possible     │
│  ResNet-50:    ~100 MB   ✗ Difficult    │
│  BERT:         ~440 MB   ✗ Not feasible │
│  GPT-2:        ~1.5 GB   ✗ Impossible   │
└─────────────────────────────────────────┘
```

### 3.5 Security Vulnerabilities 🔓

```
Attack Vectors in FL:

1. Model Poisoning Attack
┌─────────────────────────────────────────┐
│  Malicious Client                       │
│  ┌─────────────┐                        │
│  │ Send fake   │                        │
│  │ gradients   │ → Poison global model  │
│  │ Δθ_poison   │                        │
│  └─────────────┘                        │
└─────────────────────────────────────────┘

2. Gradient Leakage Attack
┌─────────────────────────────────────────┐
│  Honest-but-curious Server              │
│  ┌─────────────┐                        │
│  │ Analyze     │                        │
│  │ gradients   │ → Reconstruct          │
│  │ ∇θ          │   training data        │
│  └─────────────┘                        │
└─────────────────────────────────────────┘

Mitigations:
- Secure Aggregation
- Differential Privacy
- Byzantine-resilient aggregation
```

---

## 4. Comparison Summary Table

| Aspect                | Federated Learning       | Centralized          | Winner      |
| --------------------- | ------------------------ | -------------------- | ----------- |
| **Privacy**           | ✅ Data stays local      | ❌ All data exposed  | FL          |
| **Accuracy**          | ⚠️ 5-15% lower (non-IID) | ✅ Optimal           | Centralized |
| **Convergence Speed** | ❌ Slower                | ✅ Faster            | Centralized |
| **Communication**     | ⚠️ Model transfers       | ❌ Raw data transfer | Depends     |
| **Scalability**       | ✅ Horizontal            | ❌ Vertical          | FL          |
| **Fault Tolerance**   | ✅ Distributed           | ❌ Single point      | FL          |
| **Complexity**        | ❌ Complex               | ✅ Simple            | Centralized |
| **Compliance**        | ✅ GDPR friendly         | ❌ May violate       | FL          |
| **Edge Deployment**   | ✅ Native                | ❌ Requires transfer | FL          |
| **Model Freshness**   | ✅ Always local          | ⚠️ Needs deployment  | FL          |

---

## 5. When to Use Which?

### Use Federated Learning When:

```
✓ Data is sensitive (medical, financial, personal)
✓ Data sovereignty is required (cross-border regulations)
✓ Bandwidth is limited or expensive
✓ Real-time local inference is needed
✓ Devices have sufficient compute
✓ Privacy is a key requirement
✓ Data is naturally distributed (IoT sensors)
```

### Use Centralized Training When:

```
✓ Maximum accuracy is critical
✓ Data is not sensitive
✓ Fast convergence is needed
✓ Data is already centralized
✓ Simple deployment is preferred
✓ Limited client compute resources
✓ Data distribution is IID
```

---

## 6. Recommendations for IoT

### Optimal FL Configuration for IoT:

```python
{
    "aggregation": "FedProx",      # Better for non-IID
    "local_epochs": 3-5,           # Balance accuracy/comm
    "client_fraction": 0.3-0.5,    # Handle stragglers
    "model": "MobileNet-like",     # Lightweight
    "compression": True,           # Reduce bandwidth
    "async_updates": True,         # Handle heterogeneity
    "secure_aggregation": True     # Privacy enhancement
}
```

### Communication Optimization Strategies:

1. **Gradient Compression**: 10-100x reduction
2. **Sparse Updates**: Only send changed parameters
3. **Quantization**: 8-bit instead of 32-bit
4. **Federated Dropout**: Train subnetworks
5. **Knowledge Distillation**: Smaller client models

---

## Conclusion

Federated Learning adalah pilihan yang tepat untuk IoT ketika:

- Privacy adalah prioritas utama
- Data tersebar di banyak devices
- Bandwidth terbatas
- Real-time processing diperlukan

Namun, perlu mempertimbangkan:

- Kompleksitas implementasi yang lebih tinggi
- Kemungkinan accuracy yang lebih rendah
- Kebutuhan handling non-IID data
- Overhead synchronization

Rekomendasi: Gunakan **hybrid approach** dengan FL untuk training dan periodic centralized fine-tuning untuk optimal results.
