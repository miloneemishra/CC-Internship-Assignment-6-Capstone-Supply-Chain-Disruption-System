// All calls to the FastAPI backend (main.py) go through here, so the
// base URL only ever needs to change in one place.
const API_BASE = 'http://localhost:8000';

async function postJSON(path, body) {
  const response = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });

  if (!response.ok) {
    // FastAPI sends error details in a "detail" field
    const errorBody = await response.json().catch(() => ({}));
    throw new Error(errorBody.detail || `Request failed (${response.status})`);
  }

  return response.json();
}

export function runTab1Query(payload) {
  return postJSON('/api/tab1/query', payload);
}

export function runTab2Query(payload) {
  return postJSON('/api/tab2/query', payload);
}

export function reportDownloadUrl(filename) {
  return `${API_BASE}/api/tab1/report/${filename}`;
}

export async function checkHealth() {
  const response = await fetch(`${API_BASE}/api/health`);
  if (!response.ok) throw new Error('Backend not reachable');
  return response.json();
}

export async function getCountries() {
  const response = await fetch(`${API_BASE}/api/countries`);
  if (!response.ok) throw new Error('Could not load country list');
  const data = await response.json();
  return data.countries;
}

export async function getMinBudget(origin, destination, volume) {
  const params = new URLSearchParams({ origin, destination, volume });
  const response = await fetch(`${API_BASE}/api/tab1/min-budget?${params}`);
  if (!response.ok) {
    const errorBody = await response.json().catch(() => ({}));
    throw new Error(errorBody.detail || `Request failed (${response.status})`);
  }
  return response.json();
}
