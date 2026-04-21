# 🧠 Self-Pruning Neural Network — CIFAR-10

A full-stack web application demonstrating **dynamic weight pruning** in neural networks. The system trains a CNN on CIFAR-10 with learnable gate parameters that automatically prune unimportant connections, then provides an interactive dashboard to explore the results.

## 🏗️ Architecture

```
project/
├── backend/
│   ├── model.py          # PrunableLinear layer + SelfPruningCNN
│   ├── train.py          # Training pipeline (saves model.pt + results)
│   ├── api.py            # Flask REST API
│   ├── model.pt          # Trained model weights (generated)
│   └── training_results.json  # Training metrics (generated)
│
├── frontend/             # React + Vite
│   ├── src/
│   │   ├── pages/
│   │   │   ├── Dashboard.jsx       # Stats + charts
│   │   │   ├── Prediction.jsx      # Live image classification
│   │   │   └── Visualization.jsx   # Gate histograms + pie charts
│   │   ├── App.jsx                 # Router + sidebar
│   │   └── index.css               # Dark glassmorphism theme
│   └── index.html
│
├── data/                 # CIFAR-10 dataset (auto-downloaded)
└── README.md
```

## 🔬 How It Works

### Self-Pruning Mechanism

1. **PrunableLinear Layer**: Each weight has a learnable `gate_score`. During forward pass:
   - `gates = sigmoid(gate_scores)` → values in (0, 1)
   - `pruned_weight = weight × gates` → gates near 0 disable weights

2. **Sparsity Regularization**: Total loss includes an L1 penalty:
   - `TotalLoss = CrossEntropy + λ × Σ sigmoid(gate_scores)`
   - Higher λ → more aggressive pruning

3. **Training**: The model is trained for three λ values: `[1e-5, 1e-4, 1e-3]`

## 🚀 Quick Start

### 1. Train the Model

```bash
cd backend
python train.py
```

This generates `model.pt` and `training_results.json`.

### 2. Start the Backend

```bash
cd backend
python api.py
```

Flask server runs on `http://localhost:5000`.

### 3. Start the Frontend

```bash
cd frontend
npm install
npm run dev
```

React app runs on `http://localhost:5173`.

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/predict` | Upload image → CIFAR-10 classification |
| `GET` | `/model-stats` | Training results, sparsity metrics, gate values |
| `GET` | `/health` | Server health check |

## 🛠️ Tech Stack

- **ML**: PyTorch, torchvision
- **Backend**: Flask, Flask-CORS, Pillow
- **Frontend**: React, Vite, Recharts, React Router, Lucide Icons

## 📊 CIFAR-10 Classes

airplane · automobile · bird · cat · deer · dog · frog · horse · ship · truck
