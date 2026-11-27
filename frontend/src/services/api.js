// Base URL: In local development, empty string uses Vite proxy to http://localhost:8000.
// In unified Docker/Render deployment or standalone, VITE_API_URL overrides if provided.
const API_BASE = (import.meta.env.VITE_API_URL || '').replace(/\/+$/, '');

export { API_BASE };

export async function checkHealth() {
  const res = await fetch(`${API_BASE}/health`, { cache: 'no-store' });
  if (!res.ok) throw new Error(`Health check failed: ${res.statusText}`);
  return res.json();
}

export async function getFixtures() {
  const res = await fetch(`${API_BASE}/api/fixtures`);
  if (!res.ok) throw new Error(`Failed to load fixtures: ${res.statusText}`);
  return res.json();
}

export async function getTemporalBenchmark() {
  const res = await fetch(`${API_BASE}/api/temporal-benchmark`);
  if (!res.ok) throw new Error(`Failed to load temporal benchmark: ${res.statusText}`);
  return res.json();
}

export async function getMemoryState() {
  const res = await fetch(`${API_BASE}/memory`, { cache: 'no-store' });
  if (!res.ok) throw new Error(`Failed to fetch memory: ${res.statusText}`);
  return res.json();
}

export async function resetMemory() {
  const res = await fetch(`${API_BASE}/reset-memory`, { method: 'POST' });
  if (!res.ok) throw new Error(`Failed to reset memory: ${res.statusText}`);
  return res.json();
}

export async function evaluateFrame({ frame_id, image_base64, vlm_text }) {
  const res = await fetch(`${API_BASE}/evaluate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ frame_id, image_base64, vlm_text }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Evaluation failed');
  }
  return res.json();
}

export async function generateCaption(image_base64) {
  const res = await fetch(`${API_BASE}/api/caption`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ image_base64 }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Caption generation failed');
  }
  return res.json();
}

export async function getStats() {
  const res = await fetch(`${API_BASE}/api/stats`, { cache: 'no-store' });
  if (!res.ok) throw new Error(`Failed to load stats: ${res.statusText}`);
  return res.json();
}

export async function getHistory(limit = 50) {
  const res = await fetch(`${API_BASE}/api/history?limit=${limit}`, { cache: 'no-store' });
  if (!res.ok) throw new Error(`Failed to load history: ${res.statusText}`);
  return res.json();
}

export async function clearHistory() {
  const res = await fetch(`${API_BASE}/api/history`, { method: 'DELETE' });
  if (!res.ok) throw new Error(`Failed to clear history: ${res.statusText}`);
  return res.json();
}

export async function getPolicy() {
  const res = await fetch(`${API_BASE}/api/policy`, { cache: 'no-store' });
  if (!res.ok) throw new Error(`Failed to load policy: ${res.statusText}`);
  return res.json();
}

export async function updatePolicy(policy) {
  const res = await fetch(`${API_BASE}/api/policy`, {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(policy),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({ detail: res.statusText }));
    throw new Error(err.detail || 'Policy update failed');
  }
  return res.json();
}
