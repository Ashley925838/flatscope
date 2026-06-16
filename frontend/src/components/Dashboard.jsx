import { useState, useEffect } from 'react';
import {
  fetchOverview, fetchTrends, fetchTowns,
  fetchLeaseDecay, fetchMillionTrend,
} from '../api';
import {
  LineChart, Line, BarChart, Bar,
  XAxis, YAxis, Tooltip, CartesianGrid,
  ResponsiveContainer, Cell,
} from 'recharts';

const REGION_COLORS = {
  Central: '#ef4444',
  East: '#3b82f6',
  Northeast: '#22c55e',
  West: '#f59e0b',
  North: '#8b5cf6',
};

export default function Dashboard() {
  const [overview, setOverview] = useState(null);
  const [trends, setTrends] = useState([]);
  const [towns, setTowns] = useState([]);
  const [leaseDecay, setLeaseDecay] = useState([]);
  const [million, setMillion] = useState([]);

  useEffect(() => {
    fetchOverview().then(setOverview);
    fetchTrends('quarterly').then((data) =>
      setTrends(
        data.map((d) => ({
          ...d,
          label: formatQuarter(d.period),
        }))
      )
    );
    fetchTowns().then((data) =>
      setTowns(data.sort((a, b) => b.avg_psm - a.avg_psm))
    );
    fetchLeaseDecay().then(setLeaseDecay);
    fetchMillionTrend().then(setMillion);
  }, []);

  if (!overview) return <div className="loading">Loading dashboard...</div>;

  return (
    <div className="dashboard">
      {/* ── Overview Stats ── */}
      <div className="stats-row">
        <StatCard
          value={overview.total_transactions.toLocaleString()}
          label="Total Transactions"
        />
        <StatCard
          value={'$' + overview.median_price.toLocaleString()}
          label="Median Price"
        />
        <StatCard
          value={'$' + overview.max_price.toLocaleString()}
          label="Highest Sale"
        />
        <StatCard
          value={overview.million_dollar_count.toLocaleString()}
          label="Million-Dollar Flats"
          accent
        />
      </div>

      {/* ── Charts ── */}
      <div className="charts-grid">
        {/* Price Trend */}
        <div className="card chart-card">
          <h3>Market Price Trend (Quarterly)</h3>
          <ResponsiveContainer width="100%" height={300}>
            <LineChart data={trends}>
              <CartesianGrid strokeDasharray="3 3" stroke="#eee" />
              <XAxis dataKey="label" tick={{ fontSize: 11 }} interval={3} />
              <YAxis tickFormatter={(v) => `$${(v / 1000).toFixed(0)}K`} />
              <Tooltip
                formatter={(v) => ['$' + Number(v).toLocaleString(), '']}
                labelFormatter={(l) => 'Period: ' + l}
              />
              <Line
                type="monotone" dataKey="median_price" stroke="#2563eb"
                strokeWidth={2} dot={false} name="Median Price"
              />
            </LineChart>
          </ResponsiveContainer>
        </div>

        {/* Town Comparison */}
        <div className="card chart-card">
          <h3>Price by Town ($/sqm, top 15)</h3>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart
              data={towns.slice(0, 15)}
              layout="vertical"
              margin={{ left: 110 }}
            >
              <XAxis
                type="number"
                tickFormatter={(v) => '$' + v.toLocaleString()}
              />
              <YAxis
                type="category" dataKey="town_name" width={110}
                tick={{ fontSize: 11 }}
              />
              <Tooltip
                formatter={(v) => ['$' + Number(v).toLocaleString() + '/sqm', 'Avg Price']}
              />
              <Bar dataKey="avg_psm" radius={[0, 4, 4, 0]}>
                {towns.slice(0, 15).map((t, i) => (
                  <Cell key={i} fill={REGION_COLORS[t.region] || '#94a3b8'} />
                ))}
              </Bar>
            </BarChart>
          </ResponsiveContainer>
          <div className="legend">
            {Object.entries(REGION_COLORS).map(([r, c]) => (
              <span key={r} className="legend-item">
                <span className="legend-dot" style={{ background: c }} />
                {r}
              </span>
            ))}
          </div>
        </div>

        {/* Lease Decay */}
        <div className="card chart-card">
          <h3>Lease Decay Effect (4-Room Flats)</h3>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={leaseDecay}>
              <CartesianGrid strokeDasharray="3 3" stroke="#eee" />
              <XAxis dataKey="lease_bin" tick={{ fontSize: 11 }} />
              <YAxis tickFormatter={(v) => '$' + v.toLocaleString()} />
              <Tooltip
                formatter={(v) => ['$' + Number(v).toLocaleString() + '/sqm', 'Median']}
              />
              <Bar dataKey="median_psm" fill="#8b5cf6" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        {/* Million-Dollar Trend */}
        <div className="card chart-card">
          <h3>Million-Dollar Flat Trend</h3>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={million}>
              <CartesianGrid strokeDasharray="3 3" stroke="#eee" />
              <XAxis dataKey="year" />
              <YAxis tickFormatter={(v) => v.toLocaleString()} />
              <Tooltip
                formatter={(v, name) => [
                  name === 'million_pct'
                    ? v + '% of total'
                    : Number(v).toLocaleString() + ' transactions',
                  name === 'million_pct' ? 'Share' : '$1M+ Count',
                ]}
              />
              <Bar
                dataKey="million_count" fill="#ef4444"
                radius={[4, 4, 0, 0]} name="$1M+ Transactions"
              />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </div>
    </div>
  );
}

function StatCard({ value, label, accent }) {
  return (
    <div className={`stat-card ${accent ? 'accent' : ''}`}>
      <span className="stat-value">{value}</span>
      <span className="stat-label">{label}</span>
    </div>
  );
}

function formatQuarter(dateStr) {
  if (!dateStr) return '';
  const d = new Date(dateStr);
  const q = Math.ceil((d.getMonth() + 1) / 3);
  return d.getFullYear() + ' Q' + q;
}
