import { useState, useEffect } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer,
  PieChart, Pie, Cell, Legend
} from 'recharts';
import { BarChart3, PieChart as PieIcon, Layers, Activity } from 'lucide-react';

const API_URL = 'http://localhost:5000';

const COLORS = {
  purple: '#7c3aed',
  purpleLight: '#a78bfa',
  cyan: '#06b6d4',
  green: '#10b981',
  amber: '#f59e0b',
  rose: '#f43f5e',
};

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
          <p key={i} style={{ color: p.color || p.fill }}>
            {p.name}: {typeof p.value === 'number' ? p.value.toLocaleString() : p.value}
          </p>
        ))}
      </div>
    );
  }
  return null;
};

const PieTooltip = ({ active, payload }) => {
  if (active && payload && payload.length) {
    return (
      <div style={{
        background: 'rgba(15, 15, 46, 0.95)',
        border: '1px solid rgba(255,255,255,0.1)',
        borderRadius: '8px',
        padding: '12px 16px',
        fontSize: '0.8rem',
      }}>
        <p style={{ color: payload[0].payload.fill, fontWeight: 600 }}>
          {payload[0].name}: {payload[0].value?.toLocaleString()}
        </p>
      </div>
    );
  }
  return null;
};

export default function Visualization() {
  const [stats, setStats] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);
  const [selectedLambda, setSelectedLambda] = useState(null);

  useEffect(() => {
    fetch(`${API_URL}/model-stats`)
      .then(res => res.json())
      .then(data => {
        setStats(data);
        setSelectedLambda(String(data.best_lambda));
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
        <p className="spinner-text">Loading visualization data...</p>
      </div>
    );
  }

  if (error) {
    return (
      <div className="spinner-container">
        <p style={{ color: 'var(--accent-rose)' }}>Failed to connect: {error}</p>
        <p className="spinner-text">Make sure the Flask backend is running on port 5000</p>
      </div>
    );
  }

  const currentResult = stats?.results?.[selectedLambda];
  // Use pre-bucketed histogram from API (server-side computed)
  const histogram = currentResult?.gate_histogram || stats?.live_gate_histogram || [];

  // Pie chart data
  const pieData = currentResult ? [
    { name: 'Active Weights', value: currentResult.active_weights, fill: COLORS.green },
    { name: 'Pruned Weights', value: currentResult.pruned_weights, fill: COLORS.rose },
  ] : [];

  // Per-layer breakdown for selected lambda
  const layerData = currentResult?.layer_sparsity
    ? Object.entries(currentResult.layer_sparsity).map(([name, info]) => ({
        name: info.shape,
        active: info.active || info.total - info.pruned,
        pruned: info.pruned,
        total: info.total,
      }))
    : [];

  const lambdaKeys = stats?.results ? Object.keys(stats.results) : [];

  return (
    <div>
      <div className="page-header fade-in">
        <h2>Pruning Visualization</h2>
        <p>Explore gate value distributions and weight pruning analysis</p>
      </div>

      {/* ─── Lambda Selector ──────────────────────────── */}
      <div className="card fade-in" style={{ marginBottom: 24 }}>
        <div className="card-header">
          <span className="card-title">Select Lambda Value</span>
          <div className="card-icon purple"><Layers size={18} /></div>
        </div>
        <div style={{ display: 'flex', gap: 12 }}>
          {lambdaKeys.map(lam => (
            <button
              key={lam}
              className={`btn ${selectedLambda === lam ? 'btn-primary' : 'btn-secondary'}`}
              onClick={() => setSelectedLambda(lam)}
            >
              λ = {Number(lam).toExponential(0)}
              {Number(lam) === stats.best_lambda && ' ★'}
            </button>
          ))}
        </div>
        {currentResult && (
          <div style={{
            display: 'flex', gap: 32, marginTop: 16, fontSize: '0.85rem',
            color: 'var(--text-secondary)'
          }}>
            <span>Accuracy: <strong style={{ color: 'var(--accent-green)' }}>{currentResult.accuracy}%</strong></span>
            <span>Sparsity: <strong style={{ color: 'var(--accent-cyan)' }}>{currentResult.sparsity_pct}%</strong></span>
            <span>Active: <strong style={{ color: 'var(--accent-amber)' }}>{currentResult.active_weights?.toLocaleString()}</strong></span>
            <span>Pruned: <strong style={{ color: 'var(--accent-rose)' }}>{currentResult.pruned_weights?.toLocaleString()}</strong></span>
          </div>
        )}
      </div>

      {/* ─── Charts Grid ──────────────────────────────── */}
      <div className="viz-grid">
        {/* Gate Value Histogram */}
        <div className="card chart-card viz-full fade-in">
          <div className="card-header">
            <span className="card-title">Gate Value Distribution</span>
            <div className="card-icon cyan"><BarChart3 size={18} /></div>
          </div>
          <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)', marginBottom: 16 }}>
            Spike near 0 = successful pruning. Gates near 1 = active weights retained.
          </p>
          <ResponsiveContainer width="100%" height={320}>
            <BarChart data={histogram}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
              <XAxis
                dataKey="range"
                tick={{ fill: '#94a3b8', fontSize: 10 }}
                axisLine={{ stroke: 'rgba(255,255,255,0.1)' }}
                interval={9}
              />
              <YAxis
                tick={{ fill: '#94a3b8', fontSize: 11 }}
                axisLine={{ stroke: 'rgba(255,255,255,0.1)' }}
                tickFormatter={v => v >= 1000 ? `${(v/1000).toFixed(0)}k` : v}
              />
              <Tooltip content={<CustomTooltip />} />
              <Bar dataKey="count" name="Count" radius={[3, 3, 0, 0]}>
                {histogram.map((entry, i) => (
                  <Cell
                    key={i}
                    fill={entry.rangeStart < 0.01 ? COLORS.rose : entry.rangeStart > 0.9 ? COLORS.green : COLORS.purple}
                    fillOpacity={0.85}
                  />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Pie Chart */}
        <div className="card chart-card fade-in">
          <div className="card-header">
            <span className="card-title">Active vs Pruned Weights</span>
            <div className="card-icon green"><PieIcon size={18} /></div>
          </div>
          <ResponsiveContainer width="100%" height={320}>
            <PieChart>
              <Pie
                data={pieData}
                cx="50%"
                cy="50%"
                innerRadius={70}
                outerRadius={110}
                paddingAngle={4}
                dataKey="value"
                stroke="none"
              >
                {pieData.map((entry, i) => (
                  <Cell key={i} fill={entry.fill} />
                ))}
              </Pie>
              <Tooltip content={<PieTooltip />} />
              <Legend
                verticalAlign="bottom"
                iconType="circle"
                formatter={(value) => (
                  <span style={{ color: '#94a3b8', fontSize: '0.8rem' }}>{value}</span>
                )}
              />
            </PieChart>
          </ResponsiveContainer>
          {currentResult && (
            <div style={{ textAlign: 'center', marginTop: 8 }}>
              <span style={{
                fontSize: '1.5rem', fontWeight: 800, color: 'var(--accent-cyan)'
              }}>
                {currentResult.sparsity_pct}%
              </span>
              <p style={{ fontSize: '0.8rem', color: 'var(--text-muted)' }}>Total Sparsity</p>
            </div>
          )}
        </div>

        {/* Per-Layer Breakdown */}
        <div className="card chart-card fade-in">
          <div className="card-header">
            <span className="card-title">Per-Layer Weight Breakdown</span>
            <div className="card-icon amber"><Activity size={18} /></div>
          </div>
          <ResponsiveContainer width="100%" height={320}>
            <BarChart data={layerData} layout="vertical" barGap={4}>
              <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.05)" />
              <XAxis
                type="number"
                tick={{ fill: '#94a3b8', fontSize: 11 }}
                axisLine={{ stroke: 'rgba(255,255,255,0.1)' }}
                tickFormatter={v => v >= 1000 ? `${(v/1000).toFixed(0)}k` : v}
              />
              <YAxis
                type="category"
                dataKey="name"
                tick={{ fill: '#94a3b8', fontSize: 12 }}
                axisLine={{ stroke: 'rgba(255,255,255,0.1)' }}
                width={100}
              />
              <Tooltip content={<CustomTooltip />} />
              <Bar dataKey="active" name="Active" stackId="a" fill={COLORS.green} radius={[0, 0, 0, 0]} />
              <Bar dataKey="pruned" name="Pruned" stackId="a" fill={COLORS.rose} radius={[0, 6, 6, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}
