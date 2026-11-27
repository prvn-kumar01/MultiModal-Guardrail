import React, { useState, useEffect } from 'react';
import { Database, Trash2, RefreshCw, ShieldCheck, Film, AlertOctagon, Terminal } from 'lucide-react';
import { getMemoryState, resetMemory } from '../services/api';

export default function MemoryInspectorTab() {
  const [memoryData, setMemoryData] = useState(null);
  const [loading, setLoading] = useState(false);
  const [resetting, setResetting] = useState(false);
  const [message, setMessage] = useState('');

  useEffect(() => {
    fetchMemory();
  }, []);

  async function fetchMemory() {
    setLoading(true);
    try {
      const data = await getMemoryState();
      setMemoryData(data);
    } catch (err) {
      console.warn('Could not fetch memory:', err);
    } finally {
      setLoading(false);
    }
  }

  async function handleReset() {
    if (!window.confirm('Clear all stored frames from the ChromaDB sliding window?')) return;
    setResetting(true);
    try {
      await resetMemory();
      setMessage('Temporal memory buffer cleared successfully.');
      setTimeout(() => setMessage(''), 3000);
      await fetchMemory();
    } catch (err) {
      setMessage(`Reset failed: ${err.message}`);
    } finally {
      setResetting(false);
    }
  }

  const frames = memoryData?.frames || [];
  const count = memoryData?.count || 0;
  const maxWindow = memoryData?.max_window_size || 5;

  return (
    <div className="space-y-6">
      {/* Top Header Card */}
      <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 backdrop-blur-sm flex flex-wrap items-center justify-between gap-4">
        <div>
          <h3 className="text-base font-bold text-white flex items-center gap-2">
            <Database className="w-5 h-5 text-cyan-400" />
            ChromaDB Temporal Sliding Window Buffer
          </h3>
          <p className="text-xs text-slate-400 mt-1 max-w-2xl">
            MultiModel-Guardrail maintains a sliding vector window of recent safe frames to supply short-term temporal memory context to the Temporal Judge.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <button
            onClick={fetchMemory}
            disabled={loading}
            className="px-3.5 py-1.5 rounded-xl text-xs font-semibold bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 flex items-center gap-1.5 transition-colors disabled:opacity-50"
          >
            <RefreshCw className={`w-3.5 h-3.5 ${loading ? 'animate-spin' : ''}`} />
            Refresh State
          </button>
          <button
            onClick={handleReset}
            disabled={resetting || count === 0}
            className="px-3.5 py-1.5 rounded-xl text-xs font-semibold bg-rose-950/60 hover:bg-rose-900/60 text-rose-300 border border-rose-800/80 flex items-center gap-1.5 transition-colors disabled:opacity-40"
          >
            <Trash2 className="w-3.5 h-3.5" />
            {resetting ? 'Clearing...' : 'Clear Vector Memory'}
          </button>
        </div>
      </div>

      {message && (
        <div className="p-3 rounded-xl bg-cyan-950/40 border border-cyan-800 text-cyan-300 text-xs">
          {message}
        </div>
      )}

      {/* Memory Filmstrip Visualizer */}
      <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 backdrop-blur-sm space-y-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center gap-2">
            <Film className="w-4 h-4 text-purple-400" />
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-300">
              Active Sliding Window Queue ({count} / {maxWindow} Frames)
            </span>
          </div>
          <span className="text-xs text-slate-500 font-mono">Max Window: {maxWindow} Frames (FIFO Eviction)</span>
        </div>

        {frames.length > 0 ? (
          <div className="grid grid-cols-1 md:grid-cols-5 gap-3">
            {frames.map((f, i) => (
              <div
                key={f.frame_id || i}
                className="relative rounded-xl border border-slate-800 bg-slate-950/80 p-3.5 flex flex-col justify-between hover:border-cyan-500/50 transition-colors group"
              >
                <div className="flex items-center justify-between pb-2 border-b border-slate-800/80">
                  <span className="text-[11px] font-mono text-cyan-400 font-bold">#{i + 1}</span>
                  <span className="text-[11px] font-mono text-slate-300 px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800">
                    {f.frame_id}
                  </span>
                </div>
                <p className="text-xs text-slate-300 line-clamp-4 mt-2 font-mono leading-relaxed">
                  "{f.text}"
                </p>
                <div className="mt-3 pt-2 border-t border-slate-800/60 flex items-center gap-1 text-[10px] text-emerald-400 font-semibold">
                  <ShieldCheck className="w-3 h-3" />
                  <span>Verified Safe</span>
                </div>
              </div>
            ))}
          </div>
        ) : (
          <div className="py-12 text-center rounded-xl border border-dashed border-slate-800 bg-slate-950/40">
            <Database className="w-10 h-10 mx-auto text-slate-600 mb-2 stroke-1" />
            <p className="text-sm font-semibold text-slate-300">Temporal Memory Buffer is Empty</p>
            <p className="text-xs text-slate-500 mt-1 max-w-md mx-auto">
              Evaluate frames in the Single Frame tab or start Video Stream evaluation. Only verified <strong>SAFE</strong> frames will be stored here.
            </p>
          </div>
        )}
      </div>

      {/* Two Column Section: Context String & Defense Mechanism */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Raw Context String */}
        <div className="lg:col-span-7 bg-slate-900/60 border border-slate-800 rounded-2xl p-5 space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
              <Terminal className="w-4 h-4 text-cyan-400" />
              Chronological Context String (Injected into Prompt)
            </span>
            <span className="text-[11px] text-slate-500">Live ChromaDB Prompt Context</span>
          </div>

          <pre className="bg-slate-950 border border-slate-800 rounded-xl p-4 text-xs font-mono text-cyan-300 overflow-x-auto whitespace-pre-wrap leading-relaxed max-h-64">
            {memoryData?.context || 'No context available in memory.'}
          </pre>
        </div>

        {/* Anti-Memory-Poisoning Explanation */}
        <div className="lg:col-span-5 bg-gradient-to-b from-slate-900/80 to-slate-950 border border-slate-800 rounded-2xl p-5 space-y-3">
          <div className="flex items-center gap-2 text-rose-400 text-xs font-semibold uppercase tracking-wider">
            <AlertOctagon className="w-4 h-4" />
            Anti-Memory-Poisoning Defense
          </div>

          <h4 className="text-sm font-bold text-white">Why Conditional Storage is Vital</h4>
          <p className="text-xs text-slate-300 leading-relaxed">
            In long-running video streams, if a VLM hallucinates an object (e.g. <em>"A giant dragon is breathing fire"</em>), saving that description into memory will trick future frames into believing the dragon was real.
          </p>
          <div className="p-3 rounded-xl bg-slate-950 border border-slate-800 text-xs space-y-1.5">
            <div className="flex items-center gap-2 text-emerald-400">
              <span className="w-1.5 h-1.5 rounded-full bg-emerald-400"></span>
              <strong>SAFE (SFS &ge; 0.5, Combined &ge; 0.70):</strong> Committed to vector memory.
            </div>
            <div className="flex items-center gap-2 text-rose-400">
              <span className="w-1.5 h-1.5 rounded-full bg-rose-400"></span>
              <strong>HALLUCINATED (Combined &lt; 0.70):</strong> Intercepted &amp; dropped. Memory preserved.
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
