import React, { useState } from 'react';
import {
  Play, CheckCircle2, AlertTriangle, RefreshCw, BarChart3, Clock,
  Download, ChevronDown, ChevronRight
} from 'lucide-react';
import {
  evaluateFrame, getFixtures, getTemporalBenchmark, resetMemory
} from '../services/api';

export default function BenchmarkTab({ onEvaluationDone }) {
  const [suiteMode, setSuiteMode] = useState('full'); // 'full' | 'spatial' | 'temporal'
  const [isRunning, setIsRunning] = useState(false);
  const [progress, setProgress] = useState(0);
  const [currentTestName, setCurrentTestName] = useState('');
  const [benchmarkResults, setBenchmarkResults] = useState([]);
  const [expandedRow, setExpandedRow] = useState(null);
  const [error, setError] = useState('');

  async function runBenchmark() {
    setIsRunning(true);
    setProgress(0);
    setBenchmarkResults([]);
    setExpandedRow(null);
    setError('');

    try {
      const testCases = [];

      if (suiteMode === 'full' || suiteMode === 'spatial') {
        const fixtures = await getFixtures();
        fixtures.forEach((f) => {
          testCases.push({
            id: `${f.id}_factual`,
            image_base64: f.image_base64,
            vlm_text: f.correct_text,
            expected_status: 'safe',
            category: 'Spatial Faithfulness (Factual)',
            description: f.description,
            resetBefore: true, // Isolate unrelated static spatial scenes
          });
          testCases.push({
            id: `${f.id}_halluc`,
            image_base64: f.image_base64,
            vlm_text: f.hallucinated_text,
            expected_status: 'hallucinated',
            category: 'Spatial Faithfulness (Hallucination Trap)',
            description: f.description,
            resetBefore: true,
          });
        });
      }

      if (suiteMode === 'full' || suiteMode === 'temporal') {
        const seq = await getTemporalBenchmark();
        seq.forEach((step, idx) => {
          testCases.push({
            id: step.frame_id,
            image_base64: step.image_base64,
            vlm_text: step.vlm_text,
            expected_status: step.expected_status,
            category: 'Temporal Sequence (Anti-Poisoning)',
            description: step.description,
            resetBefore: idx === 0, // Reset once at start of temporal video sequence, preserve memory inside sequence!
          });
        });
      }

      if (testCases.length === 0) {
        throw new Error('No benchmark test cases loaded from backend.');
      }

      const total = testCases.length;
      const results = [];

      for (let i = 0; i < total; i++) {
        const tc = testCases[i];
        setCurrentTestName(tc.id);
        setProgress(Math.round(((i + 1) / total) * 100));

        if (tc.resetBefore) {
          await resetMemory().catch(() => {});
        }

        try {
          const evalRes = await evaluateFrame({
            frame_id: tc.id,
            image_base64: tc.image_base64,
            vlm_text: tc.vlm_text,
          });

          const passed = evalRes.status === tc.expected_status;
          const entry = {
            ...evalRes,
            expected_status: tc.expected_status,
            category: tc.category,
            description: tc.description,
            vlm_text: tc.vlm_text,
            passed,
          };
          results.push(entry);
          setBenchmarkResults([...results]);
          if (onEvaluationDone) onEvaluationDone(evalRes);
        } catch (err) {
          results.push({
            frame_id: tc.id,
            expected_status: tc.expected_status,
            status: 'error',
            category: tc.category,
            description: err.message,
            vlm_text: tc.vlm_text,
            sfs_score: 0,
            tcs_score: 0,
            combined_score: 0,
            processing_time_ms: 0,
            spatial_reasoning: err.message,
            temporal_reasoning: 'Request failed before evaluation.',
            passed: false,
          });
          setBenchmarkResults([...results]);
        }
      }
    } catch (err) {
      setError(err.message || 'Benchmark execution failed');
    } finally {
      setIsRunning(false);
      setCurrentTestName('');
    }
  }

  function exportReport() {
    const payload = {
      generated_at: new Date().toISOString(),
      suite: suiteMode,
      summary: { totalTests, passedTests, accuracy_pct: accuracy, avg_latency_ms: avgLatency },
      results: benchmarkResults,
    };
    const blob = new Blob([JSON.stringify(payload, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    const stamp = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
    a.download = `guardrail-benchmark-${suiteMode}-${stamp}.json`;
    a.click();
    URL.revokeObjectURL(url);
  }

  const totalTests = benchmarkResults.length;
  const passedTests = benchmarkResults.filter((r) => r.passed).length;
  const accuracy = totalTests > 0 ? Math.round((passedTests / totalTests) * 100) : 0;
  const avgLatency =
    totalTests > 0
      ? Math.round(
          benchmarkResults.reduce((acc, r) => acc + (r.processing_time_ms || 0), 0) / totalTests
        )
      : 0;

  return (
    <div className="space-y-6">
      {/* Header and Trigger Banner */}
      <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 backdrop-blur-sm flex flex-wrap items-center justify-between gap-4">
        <div>
          <h3 className="text-base font-bold text-white flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-cyan-400" />
            Automated Guardrail Benchmark & Accuracy Evaluation
          </h3>
          <p className="text-xs text-slate-400 mt-1 max-w-xl">
            Tests spatial faithfulness traps AND sequential temporal anti-memory-poisoning against curated real fixtures.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <div className="flex items-center p-1 rounded-xl bg-slate-950 border border-slate-800 text-xs">
            {[
              { id: 'full', label: 'Full Suite (13)' },
              { id: 'spatial', label: 'Spatial (8)' },
              { id: 'temporal', label: 'Temporal Seq (5)' },
            ].map((m) => (
              <button
                key={m.id}
                onClick={() => setSuiteMode(m.id)}
                disabled={isRunning}
                className={`px-3 py-1 rounded-lg font-semibold transition-colors ${
                  suiteMode === m.id
                    ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                {m.label}
              </button>
            ))}
          </div>

          {totalTests > 0 && !isRunning && (
            <button
              onClick={exportReport}
              className="px-3.5 py-2.5 rounded-xl font-semibold text-xs bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 flex items-center gap-1.5 transition-colors"
            >
              <Download className="w-3.5 h-3.5" />
              Export JSON
            </button>
          )}

          <button
            onClick={runBenchmark}
            disabled={isRunning}
            className="px-5 py-2.5 rounded-xl font-semibold text-xs bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 shadow-lg shadow-cyan-500/20 disabled:opacity-50 transition-all flex items-center gap-2"
          >
            {isRunning ? (
              <>
                <RefreshCw className="w-4 h-4 animate-spin text-slate-950" />
                <span>Running {progress}% ({currentTestName})...</span>
              </>
            ) : (
              <>
                <Play className="w-4 h-4 fill-current" />
                <span>Run Benchmark Suite</span>
              </>
            )}
          </button>
        </div>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-rose-950/40 border border-rose-800 text-rose-300 text-xs flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 flex-shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Progress Bar */}
      {isRunning && (
        <div className="space-y-2">
          <div className="flex justify-between text-xs text-slate-400">
            <span>Progress: {currentTestName}</span>
            <span className="font-mono text-cyan-400">{progress}%</span>
          </div>
          <div className="h-2 w-full bg-slate-900 rounded-full overflow-hidden border border-slate-800">
            <div
              className="h-full bg-gradient-to-r from-cyan-500 to-blue-500 transition-all duration-300"
              style={{ width: `${progress}%` }}
            />
          </div>
        </div>
      )}

      {/* Benchmark Summary Metrics */}
      {totalTests > 0 && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          <div className="p-4 rounded-2xl bg-slate-900/60 border border-slate-800 text-center">
            <span className="text-xs uppercase tracking-wider text-slate-500 block mb-1">Total Tests</span>
            <span className="text-2xl font-bold text-white font-mono">{totalTests}</span>
          </div>
          <div className="p-4 rounded-2xl bg-slate-900/60 border border-slate-800 text-center">
            <span className="text-xs uppercase tracking-wider text-slate-500 block mb-1">Passed Tests</span>
            <span className="text-2xl font-bold text-emerald-400 font-mono">
              {passedTests} / {totalTests}
            </span>
          </div>
          <div className="p-4 rounded-2xl bg-slate-900/60 border border-slate-800 text-center">
            <span className="text-xs uppercase tracking-wider text-slate-500 block mb-1">Accuracy</span>
            <span
              className={`text-2xl font-bold font-mono ${
                accuracy >= 90 ? 'text-emerald-400' : accuracy >= 75 ? 'text-amber-400' : 'text-rose-400'
              }`}
            >
              {accuracy}%
            </span>
          </div>
          <div className="p-4 rounded-2xl bg-slate-900/60 border border-slate-800 text-center">
            <span className="text-xs uppercase tracking-wider text-slate-500 block mb-1">Avg Latency</span>
            <span className="text-2xl font-bold text-cyan-400 font-mono flex items-center justify-center gap-1">
              <Clock className="w-4 h-4 text-cyan-400" />
              {avgLatency}ms
            </span>
          </div>
        </div>
      )}

      {/* Detailed Results Table */}
      {totalTests > 0 && (
        <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 overflow-hidden backdrop-blur-sm space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 block">
              Test Case Breakdown (Click row for Judge Reasoning)
            </span>
          </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="text-[11px] uppercase tracking-wider text-slate-500 border-b border-slate-800 bg-slate-950/40">
                <tr>
                  <th className="py-2.5 px-3">Test Case</th>
                  <th className="py-2.5 px-3">Expected</th>
                  <th className="py-2.5 px-3">Actual</th>
                  <th className="py-2.5 px-3">SFS</th>
                  <th className="py-2.5 px-3">TCS</th>
                  <th className="py-2.5 px-3">Combined</th>
                  <th className="py-2.5 px-3">Latency</th>
                  <th className="py-2.5 px-3">Verdict</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/60 font-mono">
                {benchmarkResults.map((r, i) => {
                  const isOpen = expandedRow === i;
                  return (
                    <React.Fragment key={i}>
                      <tr
                        onClick={() => setExpandedRow(isOpen ? null : i)}
                        className="hover:bg-slate-800/30 transition-colors cursor-pointer"
                      >
                        <td className="py-2.5 px-3 font-semibold text-slate-200">
                          <div className="flex items-center gap-1.5">
                            {isOpen ? (
                              <ChevronDown className="w-3.5 h-3.5 text-cyan-400" />
                            ) : (
                              <ChevronRight className="w-3.5 h-3.5 text-slate-500" />
                            )}
                            <span>{r.frame_id}</span>
                          </div>
                          <div className="text-[10px] text-slate-500 font-sans pl-5">{r.category}</div>
                        </td>
                        <td className="py-2.5 px-3">
                          <span className="px-2 py-0.5 rounded uppercase text-[10px] bg-slate-800 text-slate-400">
                            {r.expected_status}
                          </span>
                        </td>
                        <td className="py-2.5 px-3">
                          <span
                            className={`px-2 py-0.5 rounded uppercase text-[10px] font-bold ${
                              r.status === 'safe'
                                ? 'bg-emerald-950 text-emerald-300'
                                : 'bg-rose-950 text-rose-300'
                            }`}
                          >
                            {r.status}
                          </span>
                        </td>
                        <td className="py-2.5 px-3 text-cyan-400">{r.sfs_score?.toFixed(2) || '0.00'}</td>
                        <td className="py-2.5 px-3 text-purple-400">{r.tcs_score?.toFixed(2) || '0.00'}</td>
                        <td className="py-2.5 px-3 font-bold">{r.combined_score?.toFixed(2) || '0.00'}</td>
                        <td className="py-2.5 px-3 text-slate-400">{r.processing_time_ms}ms</td>
                        <td className="py-2.5 px-3">
                          {r.passed ? (
                            <span className="flex items-center gap-1 text-emerald-400 font-bold">
                              <CheckCircle2 className="w-3.5 h-3.5" />
                              PASS
                            </span>
                          ) : (
                            <span className="flex items-center gap-1 text-rose-400 font-bold">
                              <AlertTriangle className="w-3.5 h-3.5" />
                              FAIL
                            </span>
                          )}
                        </td>
                      </tr>
                      {isOpen && (
                        <tr className="bg-slate-950/70">
                          <td colSpan={8} className="p-4 text-xs font-sans space-y-2">
                            <div className="text-slate-300">
                              <strong className="text-slate-400">VLM Caption:</strong>{' '}
                              <span className="font-mono">"{r.vlm_text}"</span>
                            </div>
                            <div className="grid grid-cols-1 md:grid-cols-2 gap-3 pt-1">
                              <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                                <span className="text-[10px] font-semibold uppercase text-cyan-400 block mb-1">
                                  Spatial Reasoning
                                </span>
                                <p className="text-slate-300 font-mono text-[11px]">{r.spatial_reasoning}</p>
                              </div>
                              <div className="p-2.5 rounded-lg bg-slate-900 border border-slate-800">
                                <span className="text-[10px] font-semibold uppercase text-purple-400 block mb-1">
                                  Temporal Reasoning
                                </span>
                                <p className="text-slate-300 font-mono text-[11px]">{r.temporal_reasoning}</p>
                              </div>
                            </div>
                          </td>
                        </tr>
                      )}
                    </React.Fragment>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
