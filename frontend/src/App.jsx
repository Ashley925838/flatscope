import { useState } from 'react';
import PredictForm from './components/PredictForm';
import Dashboard from './components/Dashboard';
import './App.css';

export default function App() {
  const [tab, setTab] = useState('predict');

  return (
    <div className="app">
      <header className="header">
        <h1><span>Flat</span>Scope</h1>
        <p>Singapore HDB Resale Price Analytics &amp; Prediction</p>
      </header>

      <div className="tabs">
        <button
          className={`tab-btn ${tab === 'predict' ? 'active' : ''}`}
          onClick={() => setTab('predict')}
        >
          Price Predictor
        </button>
        <button
          className={`tab-btn ${tab === 'dashboard' ? 'active' : ''}`}
          onClick={() => setTab('dashboard')}
        >
          Market Dashboard
        </button>
      </div>

      {tab === 'predict' ? <PredictForm /> : <Dashboard />}
    </div>
  );
}
