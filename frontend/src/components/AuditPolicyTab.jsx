import React, { useState, useEffect } from 'react';
import {
  Sliders, ShieldCheck, ShieldAlert, Trash2, RefreshCw,
  Code2, Copy, Check, ExternalLink, FileSpreadsheet, Activity
} from 'lucide-react';
import { getHistory, clearHistory, getPolicy, updatePolicy, API_BASE } from '../services/api';

export default function AuditPolicyTab({ onPolicyUpdated }) {
  const [history, setHistory] = useState([]);
  const [presets, setPresets] = useState({});
  const [policy, setPolicy] = useState({
    preset_name: 'balanced',
    spatial_weight: 0.4,
    temporal_weight: 0.6,
    combined_threshold: 0.7,
    veto_threshold: 0.5,
  });
  const [filter, setFilter] = useState('all'); // 'all' | 'safe' | 'hallucinated' | 'veto'
  const [savingPolicy, setSavingPolicy] = useState(false);
  const [loadingHistory, setLoadingHistory] = useState(false);
  const [notice, setNotice] = useState('');
  const [copiedLang, setCopiedLang] = useState('');

  useEffect(() => {
    loadAll();
  }, []);

  async function loadAll() {
    setLoadingHistory(true);
    try {
      const [polData, histData] = await Promise.all([getPolicy(), getHistory(100)]);
      if (polData?.active) setPolicy(polData.active);
      if (polData?.presets) setPresets(polData.presets);
      if (histData?.items) setHistory(histData.items);
    } catch (err) {
      console.warn('Could not load audit/policy state:', err);
    } finally {
      setLoadingHistory(false);
    }
  }

  async function applyPreset(presetKey) {
    const preset = presets[presetKey];
    if (!preset) return;
    await savePolicyValues({
      preset_name: preset.preset_name,
      spatial_weight: preset.spatial_weight,
      temporal_weight: preset.temporal_weight,
      combined_threshold: preset.combined_threshold,
      veto_threshold: preset.veto_threshold,
    });
  }

  async function savePolicyValues(values) {
    setSavingPolicy(true);
    try {
      const res = await updatePolicy(values);
      setPolicy(res.policy);
      setNotice(`Policy "${res.policy.preset_name}" applied live.`);
      setTimeout(() => setNotice(''), 3000);
      if (onPolicyUpdated) onPolicyUpdated(res.policy);
    } catch (err) {
      setNotice(`Policy update failed: ${err.message}`);
    } finally {
      setSavingPolicy(false);
    }
  }

  function handleSpatialWeightChange(val) {
    const sw = Math.round(parseFloat(val) * 100) / 100;
    const tw = Math.round((1.0 - sw) * 100) / 100;
    setPolicy((prev) => ({
      ...prev,
      preset_name: 'custom',
      spatial_weight: sw,
      temporal_weight: tw,
    }));
  }

  async function handleClearHistory() {
    if (!window.confirm('Clear all persisted evaluation audit logs?')) return;
    try {
      await clearHistory();
      setHistory([]);
      if (onPolicyUpdated) onPolicyUpdated();
    } catch (err) {
      setNotice(`Failed to clear logs: ${err.message}`);
    }
  }

  function exportCSV() {
    const headers = [
      'timestamp', 'frame_id', 'status', 'sfs_score', 'tcs_score',
      'combined_score', 'veto_triggered', 'confidence', 'processing_time_ms', 'vlm_text'
    ];
    const rows = filteredHistory.map((item) =>
      headers
        .map((h) => `"${String(item[h] ?? '').replace(/"/g, '""')}"`)
        .join(',')
    );
    const csv = [headers.join(','), ...rows].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
    a.download = `guardrail-audit-log-${stamp}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const filteredHistory = history.filter((item) => {
    if (filter === 'safe') return item.status === 'safe';
    if (filter === 'hallucinated') return item.status === 'hallucinated';
    if (filter === 'veto') return Boolean(item.veto_triggered);
    return true;
  });

  const liveBaseUrl = API_BASE || (typeof window !== 'undefined' ? window.location.origin : 'http://localhost:8000');

  const curlSnippet = `curl -X POST "${liveBaseUrl}/evaluate" \\
  -H "Content-Type: application/json" \\
  -d '{
    "frame_id": "cam01_frame_0042",
    "image_base64": "<BASE64_JPEG>",
    "vlm_text": "A red car is stopped at a traffic light."
  }'`;

  const pythonSnippet = `import base64, requests

with open("frame.jpg", "rb") as f:
    b64 = base64.b64encode(f.read()).decode()

res = requests.post(
    "${liveBaseUrl}/evaluate",
    json={"frame_id": "frame_042", "image_base64": b64, "vlm_text": "Car stopped at red light."}
).json()

if res["status"] == "hallucinated":
    raise RuntimeError(f"Blocked VLM output (SFS={res['sfs_score']}, Veto={res['veto_triggered']})")`;

  function copyCode(lang, text) {
    navigator.clipboard.writeText(text);
    setCopiedLang(lang);
    setTimeout(() => setCopiedLang(''), 2000);
  }

  return (
    <div className="space-y-6">
      {notice && (
        <div className="p-3 rounded-xl bg-cyan-950/50 border border-cyan-500/40 text-cyan-200 text-xs flex items-center justify-between">
          <span>{notice}</span>
        </div>
      )}

      {/* Guardrail Policy Tuner & Industry Presets */}
      <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 backdrop-blur-sm space-y-5">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-bold text-white flex items-center gap-2">
              <Sliders className="w-5 h-5 text-cyan-400" />
              Real-World Guardrail Safety Policy & Thresholds
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Tune Spatial vs. Temporal weights and rejection thresholds dynamically for target deployment domains.
            </p>
          </div>
          <span className="text-xs font-mono px-3 py-1 rounded-full bg-purple-500/15 text-purple-300 border border-purple-500/30 uppercase">
            Active: {policy.preset_name}
          </span>
        </div>

        {/* Presets Grid */}
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3">
          {Object.entries(presets).map(([key, p]) => {
            const active = policy.preset_name === key;
            return (
              <button
                key={key}
                onClick={() => applyPreset(key)}
                disabled={savingPolicy}
                className={`text-left p-3.5 rounded-xl border transition-all ${
                  active
                    ? 'border-cyan-500 bg-cyan-950/30 ring-1 ring-cyan-500/40'
                    : 'border-slate-800 bg-slate-950/60 hover:border-slate-700'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="text-xs font-bold uppercase text-white">
                    {key.replace('_', ' ')}
                  </span>
                  <span className="text-[10px] font-mono text-cyan-400">
                    &ge; {p.combined_threshold.toFixed(2)}
                  </span>
                </div>
                <p className="text-[11px] text-slate-400 mt-1 line-clamp-2">{p.description}</p>
                <div className="mt-2 text-[10px] font-mono text-slate-500">
                  S:{p.spatial_weight} / T:{p.temporal_weight} • Veto:&lt;{p.veto_threshold}
                </div>
              </button>
            );
          })}
        </div>

        {/* Custom Sliders */}
        <div className="grid grid-cols-1 md:grid-cols-3 gap-4 pt-2 border-t border-slate-800/80">
          <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800 space-y-1.5">
            <div className="flex justify-between text-xs">
              <span className="text-slate-400">Spatial / Temporal Split</span>
              <span className="font-mono text-cyan-400">
                {policy.spatial_weight.toFixed(2)} / {policy.temporal_weight.toFixed(2)}
              </span>
            </div>
            <input
              type="range"
              min="0.1"
              max="0.9"
              step="0.05"
              value={policy.spatial_weight}
              onChange={(e) => handleSpatialWeightChange(e.target.value)}
              className="w-full accent-cyan-400 cursor-pointer"
            />
          </div>

          <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800 space-y-1.5">
            <div className="flex justify-between text-xs">
              <span className="text-slate-400">Acceptance Threshold</span>
              <span className="font-mono text-emerald-400">&ge; {policy.combined_threshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="0.4"
              max="0.95"
              step="0.05"
              value={policy.combined_threshold}
              onChange={(e) =>
                setPolicy((p) => ({
                  ...p,
                  preset_name: 'custom',
                  combined_threshold: parseFloat(e.target.value),
                }))
              }
              className="w-full accent-emerald-400 cursor-pointer"
            />
          </div>

          <div className="p-3 rounded-xl bg-slate-950/60 border border-slate-800 space-y-1.5">
            <div className="flex justify-between text-xs">
              <span className="text-slate-400">Hard Veto Gate (SFS)</span>
              <span className="font-mono text-rose-400">&lt; {policy.veto_threshold.toFixed(2)}</span>
            </div>
            <input
              type="range"
              min="0.2"
              max="0.8"
              step="0.05"
              value={policy.veto_threshold}
              onChange={(e) =>
                setPolicy((p) => ({
                  ...p,
                  preset_name: 'custom',
                  veto_threshold: parseFloat(e.target.value),
                }))
              }
              className="w-full accent-rose-400 cursor-pointer"
            />
          </div>
        </div>

        <div className="flex justify-end">
          <button
            onClick={() => savePolicyValues(policy)}
            disabled={savingPolicy}
            className="px-4 py-2 rounded-xl text-xs font-semibold bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 transition-all disabled:opacity-50"
          >
            {savingPolicy ? 'Applying Policy...' : 'Apply Custom Policy Live'}
          </button>
        </div>
      </div>

      {/* Persistent Evaluation Audit Log */}
      <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 backdrop-blur-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <h3 className="text-base font-bold text-white flex items-center gap-2">
              <Activity className="w-5 h-5 text-purple-400" />
              Persistent Evaluation Audit Trail ({filteredHistory.length})
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Persisted across browser refreshes for compliance auditing and hallucination debugging.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <div className="flex items-center p-1 rounded-xl bg-slate-950 border border-slate-800 text-[11px]">
              {[
                { id: 'all', label: 'All' },
                { id: 'safe', label: 'Safe' },
                { id: 'hallucinated', label: 'Blocked' },
                { id: 'veto', label: 'Vetoed' },
              ].map((tab) => (
                <button
                  key={tab.id}
                  onClick={() => setFilter(tab.id)}
                  className={`px-2.5 py-1 rounded-lg font-semibold ${
                    filter === tab.id ? 'bg-slate-800 text-white' : 'text-slate-400 hover:text-white'
                  }`}
                >
                  {tab.label}
                </button>
              ))}
            </div>

            <button
              onClick={loadAll}
              disabled={loadingHistory}
              className="p-2 rounded-xl bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700"
              title="Refresh Audit Log"
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loadingHistory ? 'animate-spin' : ''}`} />
            </button>

            <button
              onClick={exportCSV}
              disabled={filteredHistory.length === 0}
              className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 flex items-center gap-1.5 disabled:opacity-40"
            >
              <FileSpreadsheet className="w-3.5 h-3.5 text-emerald-400" />
              Export CSV
            </button>

            <button
              onClick={handleClearHistory}
              disabled={history.length === 0}
              className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-rose-950/60 hover:bg-rose-900/60 text-rose-300 border border-rose-800/80 flex items-center gap-1.5 disabled:opacity-40"
            >
              <Trash2 className="w-3.5 h-3.5" />
              Clear Log
            </button>
          </div>
        </div>

        {filteredHistory.length > 0 ? (
          <div className="overflow-x-auto max-h-80 overflow-y-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="text-[11px] uppercase tracking-wider text-slate-500 border-b border-slate-800 bg-slate-950/60 sticky top-0">
                <tr>
                  <th className="py-2 px-3">Frame</th>
                  <th className="py-2 px-3">VLM Caption</th>
                  <th className="py-2 px-3">Decision</th>
                  <th className="py-2 px-3">SFS / TCS / Comb</th>
                  <th className="py-2 px-3">Latency</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono text-[11px]">
                {filteredHistory.map((item) => (
                  <tr key={item.id} className="hover:bg-slate-800/20">
                    <td className="py-2.5 px-3">
                      <div className="font-semibold text-slate-200">{item.frame_id}</div>
                      <div className="text-[10px] text-slate-500">{item.timestamp?.replace('T', ' ').slice(0, 19)}</div>
                    </td>
                    <td className="py-2.5 px-3 font-sans text-slate-300 max-w-xs truncate" title={item.vlm_text}>
                      {item.vlm_text}
                    </td>
                    <td className="py-2.5 px-3">
                      <div className="flex items-center gap-1.5">
                        <span
                          className={`px-2 py-0.5 rounded uppercase text-[10px] font-bold flex items-center gap-1 ${
                            item.status === 'safe'
                              ? 'bg-emerald-950 text-emerald-300'
                              : 'bg-rose-950 text-rose-300'
                          }`}
                        >
                          {item.status === 'safe' ? (
                            <ShieldCheck className="w-3 h-3" />
                          ) : (
                            <ShieldAlert className="w-3 h-3" />
                          )}
                          {item.status}
                        </span>
                        {item.veto_triggered && (
                          <span className="px-1.5 py-0.5 rounded text-[9px] font-bold bg-rose-500/20 text-rose-300 border border-rose-500/40">
                            VETO
                          </span>
                        )}
                      </div>
                    </td>
                    <td className="py-2.5 px-3">
                      <span className="text-cyan-400">{item.sfs_score?.toFixed(2)}</span> /{' '}
                      <span className="text-purple-400">{item.tcs_score?.toFixed(2)}</span> /{' '}
                      <span className="font-bold text-white">{item.combined_score?.toFixed(2)}</span>
                    </td>
                    <td className="py-2.5 px-3 text-slate-400">{item.processing_time_ms}ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <div className="py-10 text-center rounded-xl border border-dashed border-slate-800 bg-slate-950/40 text-xs text-slate-500">
            No audit records match the current filter. Run an evaluation in Single Frame, Video, or Benchmark tab.
          </div>
        )}
      </div>

      {/* Production REST API Integration Snippets */}
      <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 backdrop-blur-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-base font-bold text-white flex items-center gap-2">
              <Code2 className="w-5 h-5 text-cyan-400" />
              Microservice API Integration (Plug-and-Play Guardrail)
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Drop MultiModel-Guardrail in front of any VLM pipeline (Autonomous Vehicles, Robotics, Medical AI, CCTV).
            </p>
          </div>
          <a
            href={`${liveBaseUrl}/docs`}
            target="_blank"
            rel="noreferrer"
            className="px-3 py-1.5 rounded-xl text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-cyan-300 border border-slate-700 flex items-center gap-1.5"
          >
            <ExternalLink className="w-3.5 h-3.5" />
            Open Swagger /docs
          </a>
        </div>

        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-2">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span className="font-semibold text-cyan-400">REST cURL</span>
              <button
                onClick={() => copyCode('curl', curlSnippet)}
                className="flex items-center gap-1 hover:text-white"
              >
                {copiedLang === 'curl' ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                <span>{copiedLang === 'curl' ? 'Copied' : 'Copy'}</span>
              </button>
            </div>
            <pre className="text-[11px] font-mono text-slate-300 overflow-x-auto leading-relaxed">{curlSnippet}</pre>
          </div>

          <div className="bg-slate-950 border border-slate-800 rounded-xl p-4 space-y-2">
            <div className="flex items-center justify-between text-xs text-slate-400">
              <span className="font-semibold text-purple-400">Python SDK Pattern</span>
              <button
                onClick={() => copyCode('python', pythonSnippet)}
                className="flex items-center gap-1 hover:text-white"
              >
                {copiedLang === 'python' ? <Check className="w-3.5 h-3.5 text-emerald-400" /> : <Copy className="w-3.5 h-3.5" />}
                <span>{copiedLang === 'python' ? 'Copied' : 'Copy'}</span>
              </button>
            </div>
            <pre className="text-[11px] font-mono text-slate-300 overflow-x-auto leading-relaxed">{pythonSnippet}</pre>
          </div>
        </div>
      </div>
    </div>
  );
}
