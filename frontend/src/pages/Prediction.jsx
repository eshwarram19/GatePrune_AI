import { useState, useRef } from 'react';
import { Upload, Image as ImageIcon, Zap, RotateCcw } from 'lucide-react';

const API_URL = 'http://localhost:5000';

export default function Prediction() {
  const [selectedFile, setSelectedFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState(null);
  const [dragOver, setDragOver] = useState(false);
  const fileInputRef = useRef(null);

  const handleFileSelect = (file) => {
    if (!file) return;
    if (!file.type.startsWith('image/')) {
      setError('Please select an image file (PNG, JPEG, etc.)');
      return;
    }
    setSelectedFile(file);
    setPreview(URL.createObjectURL(file));
    setPrediction(null);
    setError(null);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files[0];
    handleFileSelect(file);
  };

  const handleInputChange = (e) => {
    handleFileSelect(e.target.files[0]);
  };

  const handlePredict = async () => {
    if (!selectedFile) return;
    setLoading(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('file', selectedFile);

      const response = await fetch(`${API_URL}/predict`, {
        method: 'POST',
        body: formData,
      });

      const data = await response.json();
      if (data.error) {
        setError(data.error);
      } else {
        setPrediction(data);
      }
    } catch (err) {
      setError(`Connection failed: ${err.message}. Is the Flask backend running?`);
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setSelectedFile(null);
    setPreview(null);
    setPrediction(null);
    setError(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
  };

  // Sort probabilities descending
  const sortedProbs = prediction?.all_probabilities
    ? Object.entries(prediction.all_probabilities)
        .sort(([, a], [, b]) => b - a)
    : [];

  const maxProb = sortedProbs.length > 0 ? sortedProbs[0][1] : 0;

  return (
    <div>
      <div className="page-header fade-in">
        <h2>Live Prediction</h2>
        <p>Upload an image and classify it using the pruned CIFAR-10 model</p>
      </div>

      {/* ─── Upload Zone ─────────────────────────────── */}
      {!preview && (
        <div
          className={`upload-zone fade-in ${dragOver ? 'drag-over' : ''}`}
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
          onDragLeave={() => setDragOver(false)}
          onDrop={handleDrop}
        >
          <div className="upload-zone-icon">
            <Upload size={28} />
          </div>
          <h3>Drop an image here or click to upload</h3>
          <p>Supports PNG, JPEG, WebP • Images will be resized to 32×32 for CIFAR-10</p>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            onChange={handleInputChange}
            style={{ display: 'none' }}
          />
        </div>
      )}

      {/* ─── Preview + Result ─────────────────────────── */}
      {preview && (
        <div className="fade-in">
          <div style={{ display: 'flex', gap: 12, marginBottom: 20 }}>
            <button className="btn btn-primary" onClick={handlePredict} disabled={loading}>
              <Zap size={16} />
              {loading ? 'Classifying...' : 'Classify Image'}
            </button>
            <button className="btn btn-secondary" onClick={handleReset}>
              <RotateCcw size={16} />
              Reset
            </button>
          </div>

          {error && (
            <div className="card" style={{
              marginBottom: 20,
              borderColor: 'rgba(244, 63, 94, 0.3)',
              background: 'rgba(244, 63, 94, 0.08)',
            }}>
              <p style={{ color: 'var(--accent-rose)', fontSize: '0.9rem' }}>{error}</p>
            </div>
          )}

          <div className="prediction-grid">
            {/* Image Preview */}
            <div className="card">
              <div className="card-header">
                <span className="card-title">Uploaded Image</span>
                <div className="card-icon purple"><ImageIcon size={18} /></div>
              </div>
              <div className="preview-container">
                <img src={preview} alt="Uploaded preview" />
              </div>
            </div>

            {/* Prediction Result */}
            <div className="card">
              <div className="card-header">
                <span className="card-title">Prediction Result</span>
                <div className="card-icon cyan"><Zap size={18} /></div>
              </div>

              {loading && (
                <div className="spinner-container">
                  <div className="spinner"></div>
                  <p className="spinner-text">Running inference...</p>
                </div>
              )}

              {!loading && !prediction && (
                <div className="spinner-container" style={{ padding: 40 }}>
                  <p className="spinner-text">Click "Classify Image" to run the model</p>
                </div>
              )}

              {prediction && !loading && (
                <div className="prediction-result">
                  <div className="predicted-class">{prediction.predicted_class}</div>
                  <div className="confidence-score">
                    Confidence: {prediction.confidence}%
                  </div>
                  <div className="confidence-bar-bg">
                    <div
                      className="confidence-bar-fill"
                      style={{ width: `${prediction.confidence}%` }}
                    ></div>
                  </div>
                </div>
              )}
            </div>
          </div>

          {/* ─── Probability Bars ────────────────────────── */}
          {prediction && (
            <div className="card fade-in" style={{ marginTop: 24 }}>
              <div className="card-header">
                <span className="card-title">All Class Probabilities</span>
              </div>
              <div className="prob-bars">
                {sortedProbs.map(([cls, prob]) => (
                  <div className="prob-bar-row" key={cls}>
                    <span className="prob-bar-label">{cls}</span>
                    <div className="prob-bar-track">
                      <div
                        className={`prob-bar-value ${prob === maxProb ? 'top' : 'other'}`}
                        style={{ width: `${Math.max(prob, 2)}%` }}
                      >
                        {prob > 5 ? `${prob}%` : ''}
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
