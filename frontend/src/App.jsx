import { BrowserRouter as Router, Routes, Route, NavLink } from 'react-router-dom';
import { Brain, LayoutDashboard, Crosshair, BarChart3, Zap } from 'lucide-react';
import Dashboard from './pages/Dashboard';
import Prediction from './pages/Prediction';
import Visualization from './pages/Visualization';
import './index.css';

function App() {
  return (
    <Router>
      {/* ─── Sidebar ───────────────────────────────────────────── */}
      <aside className="sidebar">
        <div className="sidebar-header">
          <div className="sidebar-logo">
            <div className="sidebar-logo-icon">
              <Brain size={22} />
            </div>
            <div className="sidebar-logo-text">
              <h1>Neural Pruner</h1>
              <span>CIFAR-10 Dashboard</span>
            </div>
          </div>
        </div>

        <nav className="sidebar-nav">
          <NavLink
            to="/"
            end
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            <LayoutDashboard size={18} />
            <span>Dashboard</span>
          </NavLink>
          <NavLink
            to="/predict"
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            <Crosshair size={18} />
            <span>Prediction</span>
          </NavLink>
          <NavLink
            to="/visualization"
            className={({ isActive }) => `nav-link ${isActive ? 'active' : ''}`}
          >
            <BarChart3 size={18} />
            <span>Visualization</span>
          </NavLink>
        </nav>

        <div className="sidebar-footer">
          <div className="sidebar-badge">
            <span className="dot"></span>
            <Zap size={12} />
            <span>PyTorch Backend</span>
          </div>
        </div>
      </aside>

      {/* ─── Main Content ──────────────────────────────────────── */}
      <main className="main-content">
        <Routes>
          <Route path="/" element={<Dashboard />} />
          <Route path="/predict" element={<Prediction />} />
          <Route path="/visualization" element={<Visualization />} />
        </Routes>
      </main>
    </Router>
  );
}

export default App;
