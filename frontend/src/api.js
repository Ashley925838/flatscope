const API = 'http://localhost:8000/api';

export async function fetchMetadata() {
  const res = await fetch(`${API}/metadata`);
  return res.json();
}

export async function predict(data) {
  const res = await fetch(`${API}/predict`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(data),
  });
  if (!res.ok) {
    const err = await res.json();
    throw new Error(err.detail || 'Prediction failed');
  }
  return res.json();
}

export async function fetchOverview() {
  const res = await fetch(`${API}/stats/overview`);
  return res.json();
}

export async function fetchTrends(period = 'quarterly') {
  const res = await fetch(`${API}/stats/trends?period=${period}`);
  return res.json();
}

export async function fetchTowns() {
  const res = await fetch(`${API}/stats/towns`);
  return res.json();
}

export async function fetchLeaseDecay() {
  const res = await fetch(`${API}/stats/lease-decay`);
  return res.json();
}

export async function fetchMillionTrend() {
  const res = await fetch(`${API}/stats/million`);
  return res.json();
}
