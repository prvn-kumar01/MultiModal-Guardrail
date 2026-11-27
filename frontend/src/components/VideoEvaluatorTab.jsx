import React, { useState, useRef, useEffect, useCallback } from 'react';
import {
  Video, Camera, Play, Pause, ShieldCheck, ShieldAlert,
  Sliders, Layers, Activity, AlertTriangle
} from 'lucide-react';
import { evaluateFrame, generateCaption, resetMemory } from '../services/api';

export default function VideoEvaluatorTab({ onEvaluationDone }) {
  const [sourceMode, setSourceMode] = useState('upload'); // 'upload' | 'webcam'
  const [videoUrl, setVideoUrl] = useState('');
  const [sampleRate, setSampleRate] = useState(2); // seconds between frames
  const [isProcessing, setIsProcessing] = useState(false);
  const [currentFrameInfo, setCurrentFrameInfo] = useState(null);
  const [history, setHistory] = useState([]);
  const [error, setError] = useState('');

  const videoRef = useRef(null);
  const canvasRef = useRef(null);
  const timerRef = useRef(null);
  const frameCountRef = useRef(0);
  const webcamStreamRef = useRef(null);
  const isProcessingRef = useRef(false);
  const inFlightRef = useRef(false);
  const sampleRateRef = useRef(sampleRate);

  useEffect(() => {
    sampleRateRef.current = sampleRate;
  }, [sampleRate]);

  const stopWebcam = useCallback(() => {
    if (webcamStreamRef.current) {
      webcamStreamRef.current.getTracks().forEach((track) => track.stop());
      webcamStreamRef.current = null;
    }
  }, []);

  const stopProcessing = useCallback(() => {
    isProcessingRef.current = false;
    setIsProcessing(false);
    if (timerRef.current) {
      clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (videoRef.current && sourceMode !== 'webcam') {
      videoRef.current.pause();
    }
  }, [sourceMode]);

  useEffect(() => {
    return () => {
      isProcessingRef.current = false;
      if (timerRef.current) clearTimeout(timerRef.current);
      stopWebcam();
    };
  }, [stopWebcam]);

  async function handleModeChange(mode) {
    stopProcessing();
    stopWebcam();
    setSourceMode(mode);
    setError('');
    frameCountRef.current = 0;

    if (mode === 'webcam') {
      try {
        const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 360 } });
        webcamStreamRef.current = stream;
        if (videoRef.current) {
          videoRef.current.srcObject = stream;
          videoRef.current.play();
        }
      } catch (err) {
        setError(`Webcam access denied: ${err.message}`);
      }
    } else {
      if (videoRef.current) videoRef.current.srcObject = null;
      setVideoUrl('');
    }
  }

  function handleVideoUpload(e) {
    const file = e.target.files?.[0];
    if (!file) return;
    stopProcessing();
    setError('');
    frameCountRef.current = 0;
    const url = URL.createObjectURL(file);
    setVideoUrl(url);
    if (videoRef.current) {
      videoRef.current.srcObject = null;
      videoRef.current.src = url;
    }
    // Clear old temporal memory when loading a distinct video file
    resetMemory().catch(() => {});
  }

  function captureCurrentFrame() {
    const video = videoRef.current;
    const canvas = canvasRef.current;
    if (!video || !canvas || video.readyState < 2) return null;

    canvas.width = video.videoWidth || 640;
    canvas.height = video.videoHeight || 360;
    const ctx = canvas.getContext('2d');
    ctx.drawImage(video, 0, 0, canvas.width, canvas.height);

    const dataUrl = canvas.toDataURL('image/jpeg', 0.85);
    return dataUrl.split(',')[1];
  }

  async function runLoopStep() {
    if (!isProcessingRef.current) return;

    const video = videoRef.current;
    if (!video || (sourceMode !== 'webcam' && video.ended)) {
      stopProcessing();
      return;
    }

    if (!inFlightRef.current) {
      const b64 = captureCurrentFrame();
      if (b64) {
        inFlightRef.current = true;
        frameCountRef.current += 1;
        const fid = `stream_f${frameCountRef.current.toString().padStart(4, '0')}`;

        try {
          const captionRes = await generateCaption(b64);
          const text = captionRes.caption;

          const evalRes = await evaluateFrame({
            frame_id: fid,
            image_base64: b64,
            vlm_text: text,
          });

          const entry = {
            ...evalRes,
            text,
            preview: `data:image/jpeg;base64,${b64}`,
            timestamp: new Date().toLocaleTimeString(),
          };

          setCurrentFrameInfo(entry);
          setHistory((prev) => [entry, ...prev.slice(0, 19)]);
          setError('');
          if (onEvaluationDone) onEvaluationDone(evalRes);
        } catch (err) {
          setError(`Stream frame ${fid} failed: ${err.message}`);
        } finally {
          inFlightRef.current = false;
        }
      }
    }

    // Schedule next frame ONLY after previous finishes — preserves strict temporal sequence
    if (isProcessingRef.current) {
      timerRef.current = setTimeout(runLoopStep, sampleRateRef.current * 1000);
    }
  }

  function startProcessing() {
    const video = videoRef.current;
    if (!video) return;
    if (sourceMode === 'upload' && !videoUrl) {
      setError('Please upload an MP4 or WebM video file first.');
      return;
    }

    if (sourceMode !== 'webcam' && video.paused) {
      video.play().catch((e) => setError(`Playback blocked: ${e.message}`));
    }

    isProcessingRef.current = true;
    setIsProcessing(true);
    setError('');
    runLoopStep();
  }

  const safeCount = history.filter((h) => h.status === 'safe').length;
  const hallucinatedCount = history.filter((h) => h.status === 'hallucinated').length;

  return (
    <div className="space-y-6">
      <canvas ref={canvasRef} className="hidden" />

      {/* Top Source Mode Selector */}
      <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-4 backdrop-blur-sm flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-2">
          <button
            onClick={() => handleModeChange('upload')}
            className={`px-3.5 py-1.5 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition-all ${
              sourceMode === 'upload'
                ? 'bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/20'
                : 'bg-slate-950/60 text-slate-400 hover:text-white border border-slate-800'
            }`}
          >
            <Video className="w-3.5 h-3.5" />
            Upload Video File (MP4/WebM)
          </button>
          <button
            onClick={() => handleModeChange('webcam')}
            className={`px-3.5 py-1.5 rounded-xl text-xs font-semibold flex items-center gap-1.5 transition-all ${
              sourceMode === 'webcam'
                ? 'bg-cyan-500 text-slate-950 shadow-md shadow-cyan-500/20'
                : 'bg-slate-950/60 text-slate-400 hover:text-white border border-slate-800'
            }`}
          >
            <Camera className="w-3.5 h-3.5" />
            Live Camera Stream
          </button>
        </div>

        <div className="flex items-center gap-3">
          <span className="text-xs text-slate-400 flex items-center gap-1 font-medium">
            <Sliders className="w-3.5 h-3.5 text-cyan-400" />
            Interval: <strong className="text-white font-mono">{sampleRate}s</strong>
          </span>
          <input
            type="range"
            min="1"
            max="5"
            step="0.5"
            value={sampleRate}
            onChange={(e) => setSampleRate(parseFloat(e.target.value))}
            className="w-24 accent-cyan-400 cursor-pointer"
          />
        </div>
      </div>

      {error && (
        <div className="p-3 rounded-xl bg-rose-950/40 border border-rose-800 text-rose-300 text-xs flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 flex-shrink-0" />
          <span>{error}</span>
        </div>
      )}

      {/* Main Stream + Telemetry Grid */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        <div className="lg:col-span-7 space-y-4">
          <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-4 flex flex-col gap-3">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
                <Activity className="w-4 h-4 text-cyan-400" />
                Live Video Ingestion Feed
              </span>
              {isProcessing && (
                <span className="flex items-center gap-1.5 text-xs text-emerald-400 bg-emerald-950/60 px-2 py-0.5 rounded-full border border-emerald-800/80 animate-pulse">
                  <span className="w-2 h-2 rounded-full bg-emerald-400"></span>
                  Sequential Sampling Active
                </span>
              )}
            </div>

            {sourceMode === 'upload' && (
              <div className="p-2 border border-slate-800 rounded-xl bg-slate-950">
                <input
                  type="file"
                  accept="video/mp4,video/webm,video/ogg"
                  onChange={handleVideoUpload}
                  className="text-xs text-slate-400 file:mr-3 file:py-1 file:px-3 file:rounded-lg file:border-0 file:text-xs file:font-semibold file:bg-cyan-500 file:text-slate-950 hover:file:bg-cyan-400 cursor-pointer"
                />
              </div>
            )}

            <div className="relative aspect-video rounded-xl overflow-hidden bg-black border border-slate-800 flex items-center justify-center">
              <video
                ref={videoRef}
                src={sourceMode === 'upload' ? videoUrl || undefined : undefined}
                controls={sourceMode !== 'webcam'}
                onEnded={stopProcessing}
                crossOrigin="anonymous"
                playsInline
                muted
                className="w-full h-full object-contain"
              />

              {currentFrameInfo && (
                <div className="absolute top-3 right-3 flex items-center gap-2">
                  <div
                    className={`px-3 py-1 rounded-xl text-xs font-bold uppercase tracking-wider flex items-center gap-1.5 backdrop-blur-md shadow-lg ${
                      currentFrameInfo.status === 'safe'
                        ? 'bg-emerald-950/80 border border-emerald-500/80 text-emerald-300'
                        : 'bg-rose-950/80 border border-rose-500/80 text-rose-300'
                    }`}
                  >
                    {currentFrameInfo.status === 'safe' ? (
                      <ShieldCheck className="w-4 h-4" />
                    ) : (
                      <ShieldAlert className="w-4 h-4" />
                    )}
                    {currentFrameInfo.status}
                  </div>
                </div>
              )}
            </div>

            <div className="flex items-center justify-between pt-1">
              <div className="flex items-center gap-2">
                {!isProcessing ? (
                  <button
                    onClick={startProcessing}
                    className="px-4 py-2 rounded-xl text-xs font-semibold bg-emerald-500 hover:bg-emerald-400 text-slate-950 flex items-center gap-1.5 shadow-md shadow-emerald-500/20 transition-all"
                  >
                    <Play className="w-3.5 h-3.5 fill-current" />
                    Start Guardrail Evaluation
                  </button>
                ) : (
                  <button
                    onClick={stopProcessing}
                    className="px-4 py-2 rounded-xl text-xs font-semibold bg-rose-500 hover:bg-rose-400 text-slate-950 flex items-center gap-1.5 shadow-md shadow-rose-500/20 transition-all"
                  >
                    <Pause className="w-3.5 h-3.5 fill-current" />
                    Pause Interception
                  </button>
                )}
              </div>

              <div className="flex items-center gap-3 text-xs font-mono">
                <span className="text-slate-400">Processed: {history.length}</span>
                <span className="text-emerald-400 font-semibold">Safe: {safeCount}</span>
                <span className="text-rose-400 font-semibold">Hallucinated: {hallucinatedCount}</span>
              </div>
            </div>
          </div>
        </div>

        {/* Live Frame Telemetry Card */}
        <div className="lg:col-span-5 space-y-4">
          <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-4 flex flex-col gap-3 min-h-[380px]">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 flex items-center gap-1.5">
              <Layers className="w-4 h-4 text-purple-400" />
              Latest Frame Telemetry
            </span>

            {currentFrameInfo ? (
              <div className="space-y-3 flex-1 flex flex-col">
                <div className="flex items-center justify-between pb-2 border-b border-slate-800">
                  <span className="text-xs font-mono text-cyan-400 font-bold">{currentFrameInfo.frame_id}</span>
                  <span className="text-[11px] text-slate-500">{currentFrameInfo.timestamp}</span>
                </div>

                <div className="grid grid-cols-3 gap-2">
                  <div className="p-2 rounded-xl bg-slate-950 border border-slate-800 text-center">
                    <span className="text-[10px] text-slate-500 uppercase block">Spatial (SFS)</span>
                    <span className="text-sm font-bold text-cyan-400 font-mono">
                      {currentFrameInfo.sfs_score.toFixed(2)}
                    </span>
                  </div>
                  <div className="p-2 rounded-xl bg-slate-950 border border-slate-800 text-center">
                    <span className="text-[10px] text-slate-500 uppercase block">Temporal (TCS)</span>
                    <span className="text-sm font-bold text-purple-400 font-mono">
                      {currentFrameInfo.tcs_score.toFixed(2)}
                    </span>
                  </div>
                  <div className="p-2 rounded-xl bg-slate-950 border border-slate-800 text-center">
                    <span className="text-[10px] text-slate-500 uppercase block">Combined</span>
                    <span
                      className={`text-sm font-bold font-mono ${
                        currentFrameInfo.status === 'safe' ? 'text-emerald-400' : 'text-rose-400'
                      }`}
                    >
                      {currentFrameInfo.combined_score.toFixed(2)}
                    </span>
                  </div>
                </div>

                <div className="p-2.5 rounded-xl bg-slate-950/80 border border-slate-800 text-xs">
                  <span className="text-[10px] text-slate-500 uppercase block mb-1 font-semibold">
                    Generated VLM Description
                  </span>
                  <p className="text-slate-300 font-mono text-xs">{currentFrameInfo.text}</p>
                </div>

                <div className="p-2.5 rounded-xl bg-slate-950/80 border border-slate-800 text-xs space-y-2 flex-1">
                  <div>
                    <span className="text-[10px] text-cyan-400 uppercase font-semibold block">Spatial Judge</span>
                    <p className="text-slate-400 text-[11px] leading-tight mt-0.5">
                      {currentFrameInfo.spatial_reasoning}
                    </p>
                  </div>
                  <div>
                    <span className="text-[10px] text-purple-400 uppercase font-semibold block">Temporal Judge</span>
                    <p className="text-slate-400 text-[11px] leading-tight mt-0.5">
                      {currentFrameInfo.temporal_reasoning}
                    </p>
                  </div>
                </div>
              </div>
            ) : (
              <div className="flex-1 flex flex-col items-center justify-center text-center p-6 text-slate-500">
                <Video className="w-10 h-10 mb-2 stroke-1 text-slate-600" />
                <p className="text-xs">Press "Start Guardrail Evaluation" to extract frames and observe live scores.</p>
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Frame History Stream Ticker */}
      {history.length > 0 && (
        <div className="bg-slate-900/60 border border-slate-800 rounded-2xl p-4 backdrop-blur-sm space-y-3">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Evaluated Frames Timeline (Recent {history.length})
            </span>
            <button
              onClick={() => setHistory([])}
              className="text-xs text-slate-500 hover:text-slate-300 transition-colors"
            >
              Clear Feed
            </button>
          </div>

          <div className="flex items-center gap-3 overflow-x-auto pb-2">
            {history.map((h, i) => (
              <div
                key={i}
                className={`flex-shrink-0 w-44 rounded-xl border p-2.5 bg-slate-950/70 transition-all ${
                  h.status === 'safe'
                    ? 'border-emerald-500/40 hover:border-emerald-500'
                    : 'border-rose-500/40 hover:border-rose-500'
                }`}
              >
                <img
                  src={h.preview}
                  alt={h.frame_id}
                  className="w-full h-20 object-cover rounded-lg bg-black"
                />
                <div className="mt-2 flex items-center justify-between text-[11px]">
                  <span className="font-mono text-slate-300 font-semibold">{h.frame_id}</span>
                  <span
                    className={`font-bold px-1.5 py-0.2 rounded text-[10px] ${
                      h.status === 'safe'
                        ? 'bg-emerald-950 text-emerald-300'
                        : 'bg-rose-950 text-rose-300'
                    }`}
                  >
                    {h.status.toUpperCase()}
                  </span>
                </div>
                <div className="mt-1 flex justify-between text-[10px] text-slate-400 font-mono">
                  <span>SFS: {h.sfs_score.toFixed(2)}</span>
                  <span>TCS: {h.tcs_score.toFixed(2)}</span>
                </div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
