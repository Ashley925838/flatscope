import { useState, useEffect } from 'react';
import { fetchMetadata, predict } from '../api';
import {
  BarChart, Bar, XAxis, YAxis, Tooltip, Cell,
  ResponsiveContainer, ReferenceLine,
} from 'recharts';

export default function PredictForm() {
  const [metadata, setMetadata] = useState(null);
  const [form, setForm] = useState({
    town: '', flat_type: '', floor_area_sqm: '',
    storey_range: '', flat_model: '', lease_commence_year: '',
  });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');

  useEffect(() => {
    fetchMetadata().then(setMetadata).catch(console.error);
  }, []);

  function handleChange(e) {
    setForm({ ...form, [e.target.name]: e.target.value });
  }

  async function handleSubmit(e) {
    e.preventDefault();
    setLoading(true);
    setError('');
    try {
      const res = await predict({
        ...form,
        floor_area_sqm: parseFloat(form.floor_area_sqm),
        lease_commence_year: parseInt(form.lease_commence_year),
      });
      setResult(res);
    } catch (err) {
      setError(err.message);
    }
    setLoading(false);
  }

  if (!metadata) return <div className="loading">Loading form data...</div>;

  const shapData = result
    ? result.explanation.map((e) => ({ name: e.display_name, value: e.effect }))
    : [];

  return (
    <div className="predict-section">
      <div className="predict-grid">
        <div className="card form-card">
          <h2>Predict HDB Resale Price</h2>
          <p className="subtitle">
            Enter flat details for an AI-powered price estimate with explanation.
          </p>
          <form onSubmit={handleSubmit}>
            <div className="form-group">
              <label>Town</label>
              <select name="town" value={form.town} onChange={handleChange} required>
                <option value="">Select town...</option>
                {metadata.towns.map((t) => (
                  <option key={t} value={t}>{t}</option>
                ))}
              </select>
            </div>
            <div className="form-row">
              <div className="form-group">
                <label>Flat Type</label>
                <select name="flat_type" value={form.flat_type} onChange={handleChange} required>
                  <option value="">Select...</option>
                  {metadata.flat_types.map((t) => (
                    <option key={t} value={t}>{t}</option>
                  ))}
                </select>
              </div>
              <div className="form-group">
                <label>Flat Model</label>
                <select name="flat_model" value={form.flat_model} onChange={handleChange} required>
                  <option value="">Select...</option>
                  {metadata.flat_models.map((t) => (
                    <option key={t} value={t}>{t}</option>
                  ))}
                </select>
              </div>
            </div>
            <div className="form-row">
              <div className="form-group">
                <label>Floor Area (sqm)</label>
                <input
                  type="number" name="floor_area_sqm"
                  value={form.floor_area_sqm} onChange={handleChange}
                  required min="20" max="300" step="0.1" placeholder="e.g. 92"
                />
              </div>
              <div className="form-group">
                <label>Storey Range</label>
                <select name="storey_range" value={form.storey_range} onChange={handleChange} required>
                  <option value="">Select...</option>
                  {metadata.storey_ranges.map((s) => (
                    <option key={s} value={s}>{s}</option>
                  ))}
                </select>
              </div>
            </div>
            <div className="form-group">
              <label>Lease Commence Year</label>
              <input
                type="number" name="lease_commence_year"
                value={form.lease_commence_year} onChange={handleChange}
                required min="1960" max="2030" placeholder="e.g. 1985"
              />
            </div>
            <button type="submit" disabled={loading} className="submit-btn">
              {loading ? 'Predicting...' : 'Predict Price'}
            </button>
          </form>
          {error && <div className="error">{error}</div>}
        </div>

        {result && (
          <div className="card result-card">
            <div className="price-display">
              <span className="price-label">Predicted Price</span>
              <span className="price-value">
                ${result.predicted_price.toLocaleString()}
              </span>
              <span className="price-summary">{result.input_summary}</span>
            </div>
            <div className="shap-section">
              <h3>What Drives This Price?</h3>
              <p className="shap-subtitle">
                Base price: ${result.base_price.toLocaleString()} (market average).
                Each factor pushes the price up or down:
              </p>
              <ResponsiveContainer width="100%" height={280}>
                <BarChart
                  data={shapData}
                  layout="vertical"
                  margin={{ top: 5, right: 30, left: 110, bottom: 5 }}
                >
                  <XAxis
                    type="number"
                    tickFormatter={(v) =>
                      `${v >= 0 ? '+' : ''}$${(v / 1000).toFixed(0)}K`
                    }
                  />
                  <YAxis type="category" dataKey="name" width={105} tick={{ fontSize: 13 }} />
                  <Tooltip
                    formatter={(v) => [
                      `${v >= 0 ? '+' : ''}$${Number(v).toLocaleString()}`,
                      'Effect on price',
                    ]}
                  />
                  <ReferenceLine x={0} stroke="#94a3b8" />
                  <Bar dataKey="value" radius={[0, 4, 4, 0]}>
                    {shapData.map((entry, idx) => (
                      <Cell
                        key={idx}
                        fill={entry.value >= 0 ? '#22c55e' : '#ef4444'}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
            <div className="model-note">
              Model: Gradient Boosting (R&sup2; = {metadata.model_metrics.r2.toFixed(3)},
              MAE = ${Math.round(metadata.model_metrics.mae).toLocaleString()})
              &middot; Trained on 233K transactions (2017&ndash;2026)
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
