import React, { useState, useEffect } from 'react';
import {
  Upload, Sparkles, CheckCircle2, AlertTriangle, ShieldCheck, ShieldAlert,
  Clock, Cpu, Eye, FileText, RefreshCw, Sliders
} from 'lucide-react';
import ScoreGauge from './ScoreGauge';
import { evaluateFrame, generateCaption, getFixtures } from '../services/api';

export default function SingleFrameTab({ onEvaluationDone, health }) {
  const [fixtures, setFixtures] = useState([]);
  const [selectedFixture, setSelectedFixture] = useState(null);
  const [imageB64, setImageB64] = useState('');
  const [imagePreview, setImagePreview] = useState('');
  const [frameId, setFrameId] = useState('frame_001');
  const [vlmText, setVlmText] = useState('');
  const [loading, setLoading] = useState(false);
  const [captioning, setCaptioning] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState('');

  useEffect(() => {
    loadFixtures();
  }, []);

  async function loadFixtures() {
    try {
      const data = await getFixtures();
      setFixtures(data);
      if (data.length > 0) {
        selectFixture(data[0]);
      }
    } catch (err) {
      console.warn('Failed to fetch fixtures:', err);
    }
  }

  function selectFixture(fixture) {
    setSelectedFixture(fixture);
    setFrameId(fixture.id);
    setImageB64(fixture.image_base64);
    setImagePreview(`data:image/jpeg;base64,${fixture.image_base64}`);
    setVlmText(fixture.correct_text);
    setError('');
    setResult(null);
  }

  function handleFileUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;

    const reader = new FileReader();
    reader.onload = () => {
      const b64WithPrefix = reader.result;
      const b64 = b64WithPrefix.split(',')[1];
      setImageB64(b64);
      setImagePreview(b64WithPrefix);
      setSelectedFixture(null);
      setFrameId(`custom_${Date.now().toString().slice(-4)}`);
      setResult(null);
    };
    reader.readAsDataURL(file);
  }

  async function handleAutoCaption() {
    if (!imageB64) {
      setError('Please upload an image or choose a fixture first');
      return;
    }
    setCaptioning(true);
    setError('');
    try {
      const res = await generateCaption(imageB64);
      setVlmText(res.caption);
    } catch (err) {
      setError(err.message);
    } finally {
      setCaptioning(false);
    }
  }

  async function handleEvaluate(e) {
    e?.preventDefault();
    if (!imageB64) {
      setError('Please provide an image.');
      return;
    }
    if (!vlmText.trim()) {
      setError('Please provide a VLM caption to evaluate.');
      return;
    }

    setLoading(true);
    setError('');
    setResult(null);

    try {
      const res = await evaluateFrame({
        frame_id: frameId,
        image_base64: imageB64,
        vlm_text: vlmText,
      });
      setResult(res);
      if (onEvaluationDone) onEvaluationDone(res);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  const isSafe = result?.status === 'safe';
  const vetoTriggered = Boolean(result?.veto_triggered ?? (result && result.sfs_score < 0.5 && result.status === 'hallucinated'));
  const activePolicy = health?.policy || {
    preset_name: 'balanced',
    spatial_weight: 0.4,
    temporal_weight: 0.6,
    combined_threshold: 0.7,
    veto_threshold: 0.5,
  };
  const spatialModel = health?.judges?.spatial || 'Gemini Vision';
  const temporalModel = health?.judges?.temporal?.split('/').pop() || 'Groq LLM';

  const confidenceBadge = {
    high: 'bg-cyan-500/15 text-cyan-300 border-cyan-500/30',
    medium: 'bg-amber-500/15 text-amber-300 border-amber-500/30',
    low: 'bg-rose-500/15 text-rose-300 border-rose-500/30',
  }[result?.confidence || 'high'];

  return (
    <div className="space-y-6">
      {/* Preset Fixtures Bar */}
      {fixtures.length > 0 && (
        <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-4 backdrop-blur-sm">
          <div className="flex items-center justify-between mb-3">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <Sparkles className="w-4 h-4 text-cyan-400" />
              Quick Test Gallery (Preset Benchmarks)
            </span>
            <span className="text-xs text-slate-500">Click to load scene & test data</span>
          </div>
          <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
            {fixtures.map((f) => {
              const active = selectedFixture?.id === f.id;
              return (
                <button
                  key={f.id}
                  onClick={() => selectFixture(f)}
                  className={`text-left p-2.5 rounded-xl border transition-all flex flex-col gap-2 ${
                    active
                      ? 'border-cyan-500 bg-cyan-950/30 shadow-lg shadow-cyan-950/40 ring-1 ring-cyan-500/50'
                      : 'border-slate-800 bg-slate-950/50 hover:border-slate-700 hover:bg-slate-900/50'
                  }`}
                >
                  {f.image_base64 ? (
                    <img
                      src={`data:image/jpeg;base64,${f.image_base64}`}
                      alt={f.description}
                      className="w-full h-24 object-cover rounded-lg"
                    />
                  ) : (
                    <div className="w-full h-24 bg-slate-800 rounded-lg flex items-center justify-center text-xs text-slate-500">
                      No Image
                    </div>
                  )}
                  <div>
                    <p className="text-xs font-semibold text-slate-200 line-clamp-1">{f.description}</p>
                    <p className="text-[10px] text-slate-500 mt-0.5">{f.image_file}</p>
                  </div>
                </button>
              );
            })}
          </div>
        </div>
      )}

      {/* Main Input Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: Image Upload & Preview */}
        <div className="lg:col-span-5 space-y-4">
          <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 flex flex-col gap-3">
            <div className="flex items-center justify-between">
              <label className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <Eye className="w-4 h-4 text-cyan-400" />
                Image Frame
              </label>
              <span className="text-xs text-slate-500">JPG, PNG, WebP</span>
            </div>

            {imagePreview ? (
              <div className="relative group rounded-xl overflow-hidden border border-slate-700 bg-black aspect-video flex items-center justify-center">
                <img src={imagePreview} alt="Target frame" className="w-full h-full object-contain" />
                <label className="absolute inset-0 bg-black/60 opacity-0 group-hover:opacity-100 transition-opacity flex flex-col items-center justify-center cursor-pointer text-xs text-slate-200 gap-1">
                  <Upload className="w-5 h-5 text-cyan-400" />
                  <span>Click to change image</span>
                  <input type="file" accept="image/*" onChange={handleFileUpload} className="hidden" />
                </label>
              </div>
            ) : (
              <label className="border-2 border-dashed border-slate-800 hover:border-cyan-500/60 rounded-xl p-8 flex flex-col items-center justify-center cursor-pointer transition-colors bg-slate-950/40 text-center gap-2">
                <Upload className="w-8 h-8 text-cyan-400" />
                <span className="text-sm font-medium text-slate-300">Drop an image here, or browse</span>
                <span className="text-xs text-slate-500">Max size ~10MB</span>
                <input type="file" accept="image/*" onChange={handleFileUpload} className="hidden" />
              </label>
            )}

            <div className="flex items-center gap-2 pt-1">
              <span className="text-xs text-slate-500">Frame ID:</span>
              <input
                type="text"
                value={frameId}
                onChange={(e) => setFrameId(e.target.value)}
                className="bg-slate-950 border border-slate-800 rounded-lg px-2.5 py-1 text-xs text-slate-300 focus:outline-none focus:border-cyan-500"
              />
            </div>
          </div>
        </div>

        {/* Right: VLM Text Prompt & Actions */}
        <div className="lg:col-span-7 space-y-4 flex flex-col">
          <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-5 flex flex-col flex-1 gap-3">
            <div className="flex items-center justify-between">
              <label className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <FileText className="w-4 h-4 text-purple-400" />
                VLM Generated Caption (To Be Judged)
              </label>
              <button
                type="button"
                onClick={handleAutoCaption}
                disabled={captioning || !imageB64}
                className="text-xs px-2.5 py-1 rounded-lg bg-cyan-950/60 border border-cyan-800/80 text-cyan-300 hover:bg-cyan-900/60 flex items-center gap-1 disabled:opacity-50 transition-colors"
              >
                <Sparkles className="w-3.5 h-3.5" />
                {captioning ? 'Generating...' : 'Auto-Caption with Gemini'}
              </button>
            </div>

            <textarea
              rows={4}
              value={vlmText}
              onChange={(e) => setVlmText(e.target.value)}
              placeholder="e.g. A red car is parked on the street with trees on both sides."
              className="w-full bg-slate-950 border border-slate-800 rounded-xl p-3 text-sm text-slate-200 placeholder-slate-600 focus:outline-none focus:border-cyan-500/80 transition-colors resize-none flex-1 font-mono"
            />

            {/* Quick inject buttons if fixture is selected */}
            {selectedFixture && (
              <div className="flex flex-wrap items-center gap-2 pt-1">
                <span className="text-xs text-slate-500">Presets:</span>
                <button
                  type="button"
                  onClick={() => setVlmText(selectedFixture.correct_text)}
                  className="text-xs px-3 py-1 rounded-lg bg-emerald-950/40 border border-emerald-800/60 text-emerald-400 hover:bg-emerald-900/50 flex items-center gap-1 transition-colors"
                >
                  <CheckCircle2 className="w-3.5 h-3.5" />
                  Load Factual (Safe)
                </button>
                <button
                  type="button"
                  onClick={() => setVlmText(selectedFixture.hallucinated_text)}
                  className="text-xs px-3 py-1 rounded-lg bg-rose-950/40 border border-rose-800/60 text-rose-400 hover:bg-rose-900/50 flex items-center gap-1 transition-colors"
                >
                  <AlertTriangle className="w-3.5 h-3.5" />
                  Load Hallucination (Trap)
                </button>
              </div>
            )}

            {error && (
              <div className="p-3 rounded-xl bg-rose-950/40 border border-rose-800 text-rose-300 text-xs flex items-center gap-2">
                <AlertTriangle className="w-4 h-4 flex-shrink-0" />
                <span>{error}</span>
              </div>
            )}

            <button
              onClick={handleEvaluate}
              disabled={loading || !imageB64 || !vlmText.trim()}
              className="mt-2 w-full py-3 px-4 rounded-xl font-semibold text-sm bg-gradient-to-r from-cyan-500 to-blue-600 hover:from-cyan-400 hover:to-blue-500 text-slate-950 shadow-lg shadow-cyan-500/20 disabled:opacity-50 disabled:pointer-events-none transition-all flex items-center justify-center gap-2"
            >
              {loading ? (
                <>
                  <RefreshCw className="w-4 h-4 animate-spin text-slate-950" />
                  <span>Dual Judges Intercepting Frame...</span>
                </>
              ) : (
                <>
                  <ShieldCheck className="w-4 h-4" />
                  <span>Execute Dual-Judge Guardrail</span>
                </>
              )}
            </button>
          </div>
        </div>
      </div>

      {/* Evaluation Results Display */}
      {result && (
        <div className={`p-6 rounded-2xl border transition-all ${
          isSafe
            ? 'bg-gradient-to-b from-emerald-950/20 to-slate-950/80 border-emerald-500/40 shadow-xl shadow-emerald-950/20'
            : 'bg-gradient-to-b from-rose-950/20 to-slate-950/80 border-rose-500/40 shadow-xl shadow-rose-950/20'
        }`}>
          {/* Header Status */}
          <div className="flex flex-wrap items-center justify-between gap-4 pb-4 border-b border-slate-800">
            <div className="flex items-center gap-3">
              <div className={`p-3 rounded-xl ${isSafe ? 'bg-emerald-500/10 text-emerald-400' : 'bg-rose-500/10 text-rose-400'}`}>
                {isSafe ? <ShieldCheck className="w-7 h-7" /> : <ShieldAlert className="w-7 h-7" />}
              </div>
              <div>
                <div className="flex flex-wrap items-center gap-2">
                  <h3 className="text-xl font-bold tracking-tight text-white">
                    {isSafe ? 'SAFE — Frame Accepted' : 'HALLUCINATED — Frame Intercepted & Rejected'}
                  </h3>
                  <span className={`text-[11px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full ${
                    isSafe ? 'bg-emerald-500/20 text-emerald-300' : 'bg-rose-500/20 text-rose-300'
                  }`}>
                    {result.status}
                  </span>
                  {result.confidence && (
                    <span className={`text-[10px] font-bold uppercase tracking-wider px-2 py-0.5 rounded-full border ${confidenceBadge}`}>
                      {result.confidence} confidence
                    </span>
                  )}
                </div>
                <p className="text-xs text-slate-400 mt-0.5">
                  Frame: <span className="font-mono text-slate-200">{result.frame_id}</span> •{' '}
                  {isSafe
                    ? 'Committed to ChromaDB temporal memory sliding window'
                    : 'Blocked from vector memory to prevent temporal corruption'}
                </p>
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-2">
              <div className="flex items-center gap-1.5 text-[11px] text-slate-400 bg-slate-900/80 border border-slate-800 px-2.5 py-1.5 rounded-xl font-mono">
                <Sliders className="w-3.5 h-3.5 text-purple-400" />
                <span>
                  {activePolicy.preset_name} (&ge; {(result.threshold_used ?? activePolicy.combined_threshold).toFixed(2)})
                </span>
              </div>
              <div className="flex items-center gap-2 text-xs text-slate-400 bg-slate-900/80 border border-slate-800 px-3 py-1.5 rounded-xl font-mono">
                <Clock className="w-3.5 h-3.5 text-cyan-400" />
                <span>Latency: {result.processing_time_ms}ms</span>
              </div>
            </div>
          </div>

          {/* Upstream Judge Warning if degraded */}
          {result.judge_warning && (
            <div className="mt-4 p-3 rounded-xl bg-amber-950/40 border border-amber-500/40 text-xs text-amber-200 flex items-center gap-2">
              <AlertTriangle className="w-4 h-4 text-amber-400 flex-shrink-0" />
              <span>
                <strong>Judge Warning:</strong> {result.judge_warning}
              </span>
            </div>
          )}

          {/* Hard Veto Alert if triggered */}
          {vetoTriggered && (
            <div className="mt-4 p-3 rounded-xl bg-rose-950/50 border border-rose-500/60 text-xs text-rose-200 flex items-center gap-2.5">
              <ShieldAlert className="w-5 h-5 text-rose-400 flex-shrink-0" />
              <div>
                <strong className="text-rose-300">HARD VETO GATE TRIGGERED:</strong> Spatial Faithfulness Score is critically low ({result.sfs_score} &lt; {activePolicy.veto_threshold}). Regardless of temporal consistency, this frame describes physical objects not visible in the image and is unconditionally rejected.
              </div>
            </div>
          )}

          {/* Gauges Row */}
          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 my-6">
            <ScoreGauge
              label="Spatial Judge (SFS)"
              subtitle={spatialModel}
              score={result.sfs_score}
              color={result.sfs_score >= 0.7 ? 'emerald' : result.sfs_score >= 0.5 ? 'amber' : 'rose'}
            />
            <ScoreGauge
              label="Temporal Judge (TCS)"
              subtitle={temporalModel}
              score={result.tcs_score}
              color={result.tcs_score >= 0.7 ? 'purple' : result.tcs_score >= 0.4 ? 'amber' : 'rose'}
            />
            <ScoreGauge
              label="Combined Guardrail Score"
              subtitle={
                vetoTriggered
                  ? `Veto Override (< ${activePolicy.veto_threshold})`
                  : `${activePolicy.spatial_weight}×SFS + ${activePolicy.temporal_weight}×TCS`
              }
              score={result.combined_score}
              color={isSafe ? 'emerald' : 'rose'}
            />
          </div>

          {/* Reasoning Side-by-Side Cards */}
          <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
            {/* Spatial Reasoning */}
            <div className="bg-slate-900/80 border border-slate-800/80 rounded-xl p-4 flex flex-col gap-2">
              <div className="flex items-center justify-between text-xs font-semibold text-slate-300">
                <span className="flex items-center gap-1.5 text-cyan-400">
                  <Eye className="w-4 h-4" />
                  Spatial Judge Reasoning
                </span>
                <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-cyan-950 text-cyan-300">
                  SFS: {result.sfs_score}
                </span>
              </div>
              <p className="text-xs text-slate-300 leading-relaxed font-mono">
                {result.spatial_reasoning || 'No spatial reasoning recorded.'}
              </p>
            </div>

            {/* Temporal Reasoning */}
            <div className="bg-slate-900/80 border border-slate-800/80 rounded-xl p-4 flex flex-col gap-2">
              <div className="flex items-center justify-between text-xs font-semibold text-slate-300">
                <span className="flex items-center gap-1.5 text-purple-400">
                  <Cpu className="w-4 h-4" />
                  Temporal Judge Reasoning
                </span>
                <span className="text-[11px] font-mono px-2 py-0.5 rounded bg-purple-950 text-purple-300">
                  TCS: {result.tcs_score}
                </span>
              </div>
              <p className="text-xs text-slate-300 leading-relaxed font-mono">
                {result.temporal_reasoning || 'No temporal reasoning recorded.'}
              </p>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
