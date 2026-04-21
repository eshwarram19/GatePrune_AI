import { useState, useEffect } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Cell
} from 'recharts';
import { Activity, Scissors, Sigma, Cpu, TrendingUp, Clock } from 'lucide-react';

const API_URL = 'http://localhost:5000';

const CustomTooltip = ({ active, payload, label }) => {
  if (active && payload && payload.length) {
    return (
      <div style={{
        background: 'rgba(15, 15, 46, 0.95)',
        border: '1px solid rgba(255,255,255,0.1)',
        borderRadius: '8px',
        padding: '12px 16px',
        fontSize: '0.8rem',
        backdropFilter: 'blur(10px)',
      }}>
        <p style={{ color: '#f1f5f9', fontWeight: 600, marginBottom: 4 }}>{label}</p>
        {payload.map((p, i) => (
          <p key={i} style={{ color: p.color }}>
            {p.name}: {typeof p.value === 'number' ? p.value.toFixed(2) : p.value}%
          </p>
        ))}
      </div>
    );
  }
  return null;
};

export default function Dashboard() {
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetch(`${API_URL}/model-stats`)
      .then(res => res.json())
      .then(data => {
        setStats(data);
        setLoading(false);
      })
      .catch(err => {
        setError(err.message);
        setLoading(false);
      });
  }, []);

  if (loading) {
    return (
      <div className="spinner-container">
        <div className="spinner"></div>
        <p className="spinner-text">Loading model statistics...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="spinner-container">
        <p style={{ color: 'var(--accent-rose)', fontSize: '1rem' }}>
          Failed to connect to API: {error}
        </p>
        <p className="spinner-text">Make sure the Flask backend is running on port 5000</p>
      </div>
    );
  }

  const bestResult = stats?.results?.[String(stats.best_lambda)];
  const liveSparsity = stats?.live_sparsity;

  // Build layer pruning chart data
  const layerData = liveSparsity?.layer_sparsity
    ? Object.entries(liveSparsity.layer_sparsity).map(([name, info]) => ({
        name: info.shape,
        sparsity: info.sparsity_pct,
        active: 100 - info.sparsity_pct,
      }))
    : [];

  // Build comparison chart data
  const comparisonData = stats?.results
    ? Object.entries(stats.results).map(([lam, info]) => ({
        lambda: `λ=${Number(lam).toExponential(0)}`,
        accuracy: info.accuracy,
        sparsity: info.sparsity_pct,
      }))
    : [];

  const barColors = ['#7c3aed', '#06b6d4', '#10b981'];

  return (
    <div>
      <div className="page-header fade-in">
        <h2>Model Dashboard</h2>
        <p>Self-Pruning Neural Network performance overview</p>
      </div>

      {/* ─── Stat Cards ─────────────────────────────────── */}
      <div className="stats-grid">
        <div className="card stat-card purple fade-in fade-in-delay-1">
          <div className="card-header">
            <span className="card-title">Model Accuracy</span>
            <div className="card-icon purple"><Activity size={18} /></div>
          </div>
          <div className="stat-value purple">{bestResult?.accuracy?.toFixed(2)}%</div>
          <div className="stat-label">Test set classification accuracy</div>
        </div>

        <div className="card stat-card cyan fade-in fade-in-delay-2">
          <div className="card-header">
            <span className="card-title">Sparsity</span>
            <div className="card-icon cyan"><Scissors size={18} /></div>
          </div>
          <div className="stat-value cyan">{liveSparsity?.sparsity_pct?.toFixed(2)}%</div>
          <div className="stat-label">Weights pruned (gate &lt; 0.01)</div>
        </div>

        <div className="card stat-card green fade-in fade-in-delay-3">
          <div className="card-header">
            <span className="card-title">Lambda Value</span>
            <div className="card-icon green"><Sigma size={18} /></div>
          </div>
          <div className="stat-value green">{Number(stats?.best_lambda).toExponential(0)}</div>
          <div className="stat-label">Best regularization strength</div>
        </div>

        <div className="card stat-card amber fade-in fade-in-delay-4">
          <div className="card-header">
            <span className="card-title">Active Weights</span>
            <div className="card-icon amber"><Cpu size={18} /></div>
          </div>
          <div className="stat-value amber">{liveSparsity?.active_weights?.toLocaleString()}</div>
          <div className="stat-label">of {liveSparsity?.total_weights?.toLocaleString()} total gated</div>
        </div>
      </div>

      {/* ─── Charts ─────────────────────────────────────── */}
      <div className="charts-grid">
        {/* Per-Layer Pruning */}
        <div className="card chart-card fade-in">
          <div className="card-header">
            <span className="card-title">Per-Layer Pruning Level</span>
            <div className="card-icon rose"><Scissors size={18} /></div>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={layerData} barSize={50}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
              <XAxis
                dataKey="name"
                tick={{ fill: '#94a3b8', fontSize: 12 }}
                axisLine={{ stroke: 'rgba(255,255,255,0.1)' }}
              />
              <YAxis
                tick={{ fill: '#94a3b8', fontSize: 12 }}
                axisLine={{ stroke: 'rgba(255,255,255,0.1)' }}
                domain={[0, 100]}
                tickFormatter={v => `${v}%`}
              />
              <Tooltip content={<CustomTooltip />} />
              <Bar dataKey="sparsity" name="Pruned" radius={[6, 6, 0, 0]}>
                {layerData.map((_, i) => (
                  <Cell key={i} fill={barColors[i % barColors.length]} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Lambda Comparison */}
        <div className="card chart-card fade-in">
          <div className="card-header">
            <span className="card-title">Lambda vs Accuracy & Sparsity</span>
            <div className="card-icon purple"><TrendingUp size={18} /></div>
          </div>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={comparisonData} barGap={8}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
              <XAxis
                dataKey="lambda"
                tick={{ fill: '#94a3b8', fontSize: 12 }}
                axisLine={{ stroke: 'rgba(255,255,255,0.1)' }}
              />
              <YAxis
                tick={{ fill: '#94a3b8', fontSize: 12 }}
                axisLine={{ stroke: 'rgba(255,255,255,0.1)' }}
                domain={[0, 100]}
                tickFormatter={v => `${v}%`}
              />
              <Tooltip content={<CustomTooltip />} />
              <Bar dataKey="accuracy" name="Accuracy" fill="#7c3aed" radius={[6, 6, 0, 0]} barSize={32} />
              <Bar dataKey="sparsity" name="Sparsity" fill="#06b6d4" radius={[6, 6, 0, 0]} barSize={32} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>

      {/* ─── Results Table ──────────────────────────────── */}
      <div className="card fade-in" style={{ marginBottom: 28 }}>
        <div className="card-header">
          <span className="card-title">Training Results Comparison</span>
          <div className="card-icon cyan"><Clock size={18} /></div>
        </div>
        <table className="results-table">
          <thead>
            <tr>
              <th>Lambda (λ)</th>
              <th>Accuracy</th>
              <th>Sparsity</th>
              <th>Active Weights</th>
              <th>Pruned Weights</th>
              <th>Training Time</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
            {stats?.results && Object.entries(stats.results).map(([lam, info]) => (
              <tr key={lam}>
                <td style={{ fontFamily: 'monospace', color: 'var(--accent-purple-light)' }}>
                  {Number(lam).toExponential(0)}
                </td>
                <td>{info.accuracy}%</td>
                <td>{info.sparsity_pct}%</td>
                <td>{info.active_weights?.toLocaleString()}</td>
                <td>{info.pruned_weights?.toLocaleString()}</td>
                <td>{info.training_time}s</td>
                <td>
                  {Number(lam) === stats.best_lambda ? (
                    <span className="badge best">★ Best</span>
                  ) : (
                    <span style={{ color: 'var(--text-muted)', fontSize: '0.8rem' }}>—</span>
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
