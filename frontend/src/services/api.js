// Base URL: In local development, empty string uses Vite proxy to http://localhost:8000.
// On Vercel / Netlify, set VITE_API_URL environment variable to your deployed FastAPI backend URL.
const API_BASE = (import.meta.env.VITE_API_URL || '').replace(/\/+$/, '');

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
