import React, { useState, useEffect } from 'react';
import {
  Shield, Eye, Video, Database, BarChart3, Activity, CheckCircle2,
  AlertTriangle, RefreshCw, Zap, Sliders
} from 'lucide-react';
import SingleFrameTab from './components/SingleFrameTab';
import VideoEvaluatorTab from './components/VideoEvaluatorTab';
import MemoryInspectorTab from './components/MemoryInspectorTab';
import BenchmarkTab from './components/BenchmarkTab';
import AuditPolicyTab from './components/AuditPolicyTab';
import { checkHealth, resetMemory } from './services/api';

export default function App() {
  const [activeTab, setActiveTab] = useState('single');
  const [health, setHealth] = useState(null);
  const [backendOnline, setBackendOnline] = useState(false);
  const [healthChecked, setHealthChecked] = useState(false);
  const [globalStats, setGlobalStats] = useState({
    totalEvaluations: 0,
    safeCount: 0,
    hallucinatedCount: 0,
  });

  useEffect(() => {
    fetchHealth();
    const interval = setInterval(fetchHealth, 15000);
    return () => clearInterval(interval);
  }, []);

  async function fetchHealth() {
    try {
      const data = await checkHealth();
      setHealth(data);
      setBackendOnline(true);
      if (data?.stats) {
        setGlobalStats({
          totalEvaluations: data.stats.total_evaluations || 0,
          safeCount: data.stats.safe_count || 0,
          hallucinatedCount: data.stats.hallucinated_count || 0,
        });
      }
    } catch {
      setBackendOnline(false);
    } finally {
      setHealthChecked(true);
    }
  }

  function handleEvaluationDone(evalResult) {
    setGlobalStats((prev) => ({
      totalEvaluations: prev.totalEvaluations + 1,
      safeCount: prev.safeCount + (evalResult.status === 'safe' ? 1 : 0),
      hallucinatedCount: prev.hallucinatedCount + (evalResult.status === 'hallucinated' ? 1 : 0),
    }));
    fetchHealth();
  }

  const tabs = [
    { id: 'single', label: 'Single Frame Evaluator', icon: Eye },
    { id: 'video', label: 'Video Stream Evaluator', icon: Video },
    { id: 'memory', label: 'Temporal Memory (ChromaDB)', icon: Database },
    { id: 'benchmark', label: 'Benchmark Suite', icon: BarChart3 },
    { id: 'policy', label: 'Policy, Audit & API', icon: Sliders },
  ];

  const maxWindow = health?.max_window_size ?? 5;

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col selection:bg-cyan-500/30 selection:text-cyan-200">
      {/* Background radial glow effect */}
      <div className="fixed inset-0 pointer-events-none z-0 overflow-hidden">
        <div className="absolute top-[-10%] left-[20%] w-[600px] h-[600px] bg-cyan-600/10 rounded-full blur-[140px]" />
        <div className="absolute top-[20%] right-[10%] w-[500px] h-[500px] bg-purple-600/10 rounded-full blur-[140px]" />
      </div>

      {/* Top Navbar */}
      <header className="sticky top-0 z-50 bg-slate-950/80 backdrop-blur-md border-b border-slate-800/80 px-4 sm:px-8 py-3.5 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="p-2 rounded-xl bg-gradient-to-tr from-cyan-500 to-blue-600 text-slate-950 shadow-md shadow-cyan-500/20">
            <Shield className="w-5 h-5 fill-current" />
          </div>
          <div>
            <div className="flex items-center gap-2">
              <h1 className="text-base font-bold tracking-tight text-white">MultiModel-Guardrail</h1>
              <span className="text-[10px] uppercase font-bold tracking-wider px-2 py-0.5 rounded-full bg-cyan-500/10 text-cyan-400 border border-cyan-500/20">
                v2.0 Dual-Judge
              </span>
            </div>
            <p className="text-[11px] text-slate-400 hidden sm:block">
              Real-Time Multimodal Guardrail &amp; Temporal Hallucination Interceptor
            </p>
          </div>
        </div>

        {/* Backend Status Pill */}
        <div className="flex items-center gap-3">
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-slate-900/90 border border-slate-800 text-xs">
            <span className={`w-2 h-2 rounded-full ${backendOnline ? 'bg-emerald-400 shadow-[0_0_8px_#34d399]' : 'bg-rose-500'}`} />
            <span className="font-medium text-slate-300">
              {backendOnline ? 'API Connected' : 'API Offline'}
            </span>
            {health?.judges && (
              <span className="text-slate-500 hidden md:inline font-mono text-[11px]">
                • {health.judges.spatial} + {health.judges.temporal?.split('/')[1] || health.judges.temporal || 'Groq'}
              </span>
            )}
          </div>

          <button
            onClick={async () => {
              await resetMemory().catch(() => {});
              fetchHealth();
            }}
            title="Reset Vector Memory"
            className="p-2 rounded-xl bg-slate-900/90 hover:bg-slate-800 border border-slate-800 text-slate-400 hover:text-white transition-colors"
          >
            <RefreshCw className="w-4 h-4" />
          </button>
        </div>
      </header>

      {/* Main Container */}
      <main className="flex-1 z-10 max-w-7xl w-full mx-auto px-4 sm:px-8 py-6 space-y-6">
        {/* Offline / Cold-Start Alert Banner */}
        {healthChecked && !backendOnline && (
          <div className="p-4 rounded-2xl bg-rose-950/50 border border-rose-500/40 flex flex-wrap items-center justify-between gap-3 text-xs text-rose-200">
            <div className="flex items-center gap-2.5">
              <AlertTriangle className="w-5 h-5 text-rose-400 flex-shrink-0" />
              <div>
                <strong className="text-rose-300">FastAPI Guardrail Backend Offline or Waking Up:</strong>{' '}
                If running on Render Free Tier, initial cold-start takes ~30–50 seconds. Locally, ensure Uvicorn is running on port 8000.
              </div>
            </div>
            <button
              onClick={fetchHealth}
              className="px-3 py-1.5 rounded-xl bg-rose-500/20 hover:bg-rose-500/30 border border-rose-500/40 font-semibold text-rose-200 transition-colors"
            >
              Retry Connection
            </button>
          </div>
        )}

        {/* Global Summary Stats Row */}
        <div className="grid grid-cols-2 md:grid-cols-4 gap-3.5">
          <div className="p-4 rounded-2xl bg-slate-900/40 border border-slate-800/80 backdrop-blur-sm">
            <span className="text-[11px] uppercase tracking-wider text-slate-500 block font-semibold mb-1">
              Evaluations
            </span>
            <div className="flex items-baseline justify-between">
              <span className="text-2xl font-bold font-mono text-white">
                {globalStats.totalEvaluations}
              </span>
              <Activity className="w-4 h-4 text-cyan-400" />
            </div>
          </div>

          <div className="p-4 rounded-2xl bg-slate-900/40 border border-slate-800/80 backdrop-blur-sm">
            <span className="text-[11px] uppercase tracking-wider text-slate-500 block font-semibold mb-1">
              Verified Safe
            </span>
            <div className="flex items-baseline justify-between">
              <span className="text-2xl font-bold font-mono text-emerald-400">
                {globalStats.safeCount}
              </span>
              <CheckCircle2 className="w-4 h-4 text-emerald-400" />
            </div>
          </div>

          <div className="p-4 rounded-2xl bg-slate-900/40 border border-slate-800/80 backdrop-blur-sm">
            <span className="text-[11px] uppercase tracking-wider text-slate-500 block font-semibold mb-1">
              Hallucinations Blocked
            </span>
            <div className="flex items-baseline justify-between">
              <span className="text-2xl font-bold font-mono text-rose-400">
                {globalStats.hallucinatedCount}
              </span>
              <AlertTriangle className="w-4 h-4 text-rose-400" />
            </div>
          </div>

          <div className="p-4 rounded-2xl bg-slate-900/40 border border-slate-800/80 backdrop-blur-sm">
            <span className="text-[11px] uppercase tracking-wider text-slate-500 block font-semibold mb-1">
              ChromaDB Context Buffer
            </span>
            <div className="flex items-baseline justify-between">
              <span className="text-2xl font-bold font-mono text-purple-400">
                {health?.memory_frames_count ?? 0} / {maxWindow}
              </span>
              <Database className="w-4 h-4 text-purple-400" />
            </div>
          </div>
        </div>

        {/* Tab Switcher */}
        <div className="flex items-center gap-2 p-1.5 rounded-2xl bg-slate-900/70 border border-slate-800/80 backdrop-blur-sm overflow-x-auto">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() => setActiveTab(tab.id)}
                className={`flex items-center gap-2 px-4 py-2 rounded-xl text-xs font-semibold whitespace-nowrap transition-all ${
                  active
                    ? 'bg-gradient-to-r from-cyan-500 to-blue-600 text-slate-950 shadow-md shadow-cyan-500/20'
                    : 'text-slate-400 hover:text-white hover:bg-slate-800/50'
                }`}
              >
                <Icon className="w-4 h-4" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>

        {/* Tab Content */}
        <div className="transition-all duration-200">
          {activeTab === 'single' && <SingleFrameTab onEvaluationDone={handleEvaluationDone} health={health} />}
          {activeTab === 'video' && <VideoEvaluatorTab onEvaluationDone={handleEvaluationDone} />}
          {activeTab === 'memory' && <MemoryInspectorTab />}
          {activeTab === 'benchmark' && <BenchmarkTab onEvaluationDone={handleEvaluationDone} />}
          {activeTab === 'policy' && <AuditPolicyTab onPolicyUpdated={fetchHealth} />}
        </div>
      </main>

      {/* Footer */}
      <footer className="mt-auto border-t border-slate-900/80 bg-slate-950/60 py-4 px-4 sm:px-8 text-center text-xs text-slate-500 flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2 mx-auto sm:mx-0">
          <Zap className="w-3.5 h-3.5 text-cyan-400" />
          <span>MultiModel-Guardrail Core • FastAPI • Groq • Gemini Vision • ChromaDB • React 19</span>
        </div>
        <div className="text-[11px] text-slate-600 mx-auto sm:mx-0">
          Dual-Judge System (Spatial Faithfulness + Temporal Consistency)
        </div>
      </footer>
    </div>
  );
}
