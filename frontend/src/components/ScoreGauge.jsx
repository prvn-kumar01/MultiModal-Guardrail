import React from 'react';

export default function ScoreGauge({ label, score = 0, color = 'cyan', size = 120, subtitle = '' }) {
  const radius = size * 0.38;
  const circumference = 2 * Math.PI * radius;
  const clampedScore = Math.min(Math.max(score, 0), 1);
  const strokeDashoffset = circumference - clampedScore * circumference;

  const colorMap = {
    cyan: { stroke: '#06b6d4', glow: 'rgba(6, 182, 212, 0.4)', text: 'text-cyan-400' },
    purple: { stroke: '#a855f7', glow: 'rgba(168, 85, 247, 0.4)', text: 'text-purple-400' },
    amber: { stroke: '#f59e0b', glow: 'rgba(245, 158, 11, 0.4)', text: 'text-amber-400' },
    emerald: { stroke: '#10b981', glow: 'rgba(16, 185, 129, 0.4)', text: 'text-emerald-400' },
    rose: { stroke: '#f43f5e', glow: 'rgba(244, 63, 94, 0.4)', text: 'text-rose-400' },
  };

  const scheme = colorMap[color] || colorMap.cyan;

  return (
    <div className="flex flex-col items-center justify-center p-3 rounded-2xl bg-slate-900/60 border border-slate-800/80 backdrop-blur-sm">
      <div className="relative" style={{ width: size, height: size }}>
        <svg className="transform -rotate-90" width={size} height={size}>
          {/* Background circle */}
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            stroke="#1e293b"
            strokeWidth="8"
            fill="transparent"
          />
          {/* Progress circle */}
          <circle
            cx={size / 2}
            cy={size / 2}
            r={radius}
            stroke={scheme.stroke}
            strokeWidth="8"
            strokeLinecap="round"
            fill="transparent"
            strokeDasharray={circumference}
            strokeDashoffset={strokeDashoffset}
            style={{
              transition: 'stroke-dashoffset 0.6s ease-in-out',
              filter: `drop-shadow(0 0 6px ${scheme.glow})`,
            }}
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center">
          <span className={`text-2xl font-bold tracking-tight ${scheme.text}`}>
            {Number(score).toFixed(2)}
          </span>
          <span className="text-[10px] uppercase tracking-wider text-slate-400 font-medium">
            {(score * 100).toFixed(0)}%
          </span>
        </div>
      </div>
      <div className="mt-2 text-center">
        <h4 className="text-xs font-semibold uppercase tracking-wider text-slate-300">{label}</h4>
        {subtitle && <p className="text-[11px] text-slate-500 mt-0.5">{subtitle}</p>}
      </div>
    </div>
  );
}
