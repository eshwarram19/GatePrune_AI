# -*- coding: utf-8 -*-
"""
Self-Pruning Neural Network — Flask REST API
==============================================

Endpoints:
  POST /predict      — Upload image, get CIFAR-10 prediction
  GET  /model-stats  — Get model accuracy, sparsity, gate values, etc.
"""

import os
import sys
import json
import io

import torch
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS

# Add backend dir to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import SelfPruningCNN, compute_sparsity

# ─── Configuration ───────────────────────────────────────────────────────────
BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BACKEND_DIR, "model.pt")
RESULTS_PATH = os.path.join(BACKEND_DIR, "training_results.json")

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─── App Setup ───────────────────────────────────────────────────────────────
app = Flask(__name__)
CORS(app)

# ─── Model Loading ───────────────────────────────────────────────────────────
model = None
model_metadata = None


def load_model():
    """Load the trained model from disk."""
    global model, model_metadata

    if not os.path.exists(MODEL_PATH):
        print(f"[WARNING] Model file not found at {MODEL_PATH}")
        return False

    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=False)
    model = SelfPruningCNN()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()

    model_metadata = {
        "lambda": checkpoint.get("lambda", 0),
        "accuracy": checkpoint.get("accuracy", 0),
        "classes": checkpoint.get("classes", CIFAR10_CLASSES),
    }

    print(f"[OK] Model loaded — lambda={model_metadata['lambda']}, "
          f"accuracy={model_metadata['accuracy']:.2f}%")
    return True


# ─── Image Preprocessing ────────────────────────────────────────────────────
transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
])


# ─── Routes ──────────────────────────────────────────────────────────────────

@app.route("/predict", methods=["POST"])
def predict():
    """
    POST /predict
    Upload an image, return CIFAR-10 prediction.

    Form data:
      file: image file (JPEG, PNG, etc.)

    Response:
      {
        "predicted_class": "cat",
        "confidence": 0.95,
        "class_index": 3,
        "all_probabilities": { "airplane": 0.01, ... }
      }
    """
    if model is None:
        return jsonify({"error": "Model not loaded"}), 503

    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Use 'file' field."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        # Read and preprocess image
        image_bytes = file.read()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(DEVICE)

        # Inference
        with torch.no_grad():
            outputs = model(input_tensor)
            probabilities = F.softmax(outputs, dim=1)[0]
            confidence, predicted_idx = torch.max(probabilities, 0)

        predicted_class = CIFAR10_CLASSES[predicted_idx.item()]

        # Build probability map for all classes
        all_probs = {}
        for i, cls_name in enumerate(CIFAR10_CLASSES):
            all_probs[cls_name] = round(probabilities[i].item() * 100, 2)

        return jsonify({
            "predicted_class": predicted_class,
            "confidence": round(confidence.item() * 100, 2),
            "class_index": predicted_idx.item(),
            "all_probabilities": all_probs,
        })

    except Exception as e:
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


def _bucket_gate_values(gate_values, num_bins=50):
    """Pre-compute histogram buckets server-side to avoid sending raw arrays."""
    if not gate_values:
        return []
    bin_width = 1.0 / num_bins
    bins = [{"range": f"{(i * bin_width):.2f}",
             "rangeStart": round(i * bin_width, 4),
             "rangeEnd": round((i + 1) * bin_width, 4),
             "count": 0} for i in range(num_bins)]
    for val in gate_values:
        idx = min(int(val / bin_width), num_bins - 1)
        if 0 <= idx < num_bins:
            bins[idx]["count"] += 1
    return bins


def _load_training_results_lightweight():
    """Load training_results.json but strip out raw gate_values to keep response small."""
    if not os.path.exists(RESULTS_PATH):
        return None

    with open(RESULTS_PATH, "r") as f:
        data = json.load(f)

    # For each lambda result, compute histogram from gate_values then remove raw array
    if "results" in data:
        for lam_key, result in data["results"].items():
            if "gate_values" in result:
                result["gate_histogram"] = _bucket_gate_values(result["gate_values"])
                del result["gate_values"]  # Remove the huge array

    return data


# Cache the lightweight results so we don't re-parse 196MB on every request
_cached_results = None
_cached_results_mtime = 0


def _get_cached_results():
    global _cached_results, _cached_results_mtime
    if not os.path.exists(RESULTS_PATH):
        return None
    mtime = os.path.getmtime(RESULTS_PATH)
    if _cached_results is None or mtime != _cached_results_mtime:
        _cached_results = _load_training_results_lightweight()
        _cached_results_mtime = mtime
    return _cached_results


@app.route("/model-stats", methods=["GET"])
def model_stats():
    """
    GET /model-stats
    Return model statistics and training results (lightweight — no raw gate arrays).
    """
    cached = _get_cached_results()
    if cached:
        import copy
        response = copy.deepcopy(cached)
    else:
        response = {"error": "Training results not found. Run train.py first."}

    # Compute live sparsity from loaded model
    if model is not None:
        sparsity_info = compute_sparsity(model)
        response["live_sparsity"] = sparsity_info

        # Collect gate values and bucket them (don't send raw array)
        gate_values = []
        for layer in model.get_prunable_layers():
            gates = layer.get_gates().numpy().flatten().tolist()
            gate_values.extend(gates)
        response["live_gate_histogram"] = _bucket_gate_values(gate_values)

    return jsonify(response)


@app.route("/health", methods=["GET"])
def health():
    """Health check endpoint."""
    return jsonify({
        "status": "ok",
        "model_loaded": model is not None,
        "device": str(DEVICE),
    })


# ─── Main ────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  Self-Pruning Neural Network API")
    print("=" * 50)
    load_model()
    app.run(host="0.0.0.0", port=5000, debug=True)
