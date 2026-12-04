"use client";

import React, { useState } from "react";

export interface ShapFeature {
  name: string;
  value: string | number;
  shapValue: number;
  description: string;
}

export interface ShapWaterfallProps {
  features?: ShapFeature[];
  baseValue?: number | null;
  finalScore?: number | null;
  unit?: string;
  isLogOddsScale?: boolean;
  title?: string;
  subtitle?: string;
  outcomeLabel?: string;
  targetClass?: string;
}

const DEFAULT_FEATURES: ShapFeature[] = [
  { name: "Peak G-Force", value: "8.4g", shapValue: +0.28, description: "High impact telemetry increased triage severity" },
  { name: "Pain Score", value: "8 / 10", shapValue: +0.22, description: "Patient reported severe localized pain" },
  { name: "Affected Area Ratio", value: "14.2%", shapValue: +0.18, description: "Wound ROI covers significant surface area" },
  { name: "Crack/Pop Reported", value: "Yes", shapValue: +0.15, description: "Fracture risk indicator present" },
  { name: "Stabilization Time", value: "1.2s", shapValue: -0.09, description: "Rapid stabilization reduced prolonged trauma probability" },
  { name: "Optical Lux Drop", value: "Normal", shapValue: -0.04, description: "No sudden occlusion detected" },
];

export const ShapWaterfall: React.FC<ShapWaterfallProps> = ({
  features = DEFAULT_FEATURES,
  baseValue = null,
  finalScore = null,
  unit = "margin log-odds",
  isLogOddsScale = false,
  title = "TreeExplainer SHAP Waterfall (Decision Margin)",
  subtitle = "Multimodal feature contribution breakdown for classical XGBoost decision",
  outcomeLabel = "Total Decision Margin (f(x) = E[f(x)] + \u2211 \u03c6\u1d62)",
  targetClass = "HIGH",
}) => {
  const [hoveredIdx, setHoveredIdx] = useState<number | null>(null);

  const hasBase = typeof baseValue === "number" && !isNaN(baseValue);
  const hasFinal = typeof finalScore === "number" && !isNaN(finalScore);
  const netAttribution = features.reduce((acc, f) => acc + (f.shapValue || 0), 0);

  // Find max absolute value for scaling bars
  const maxAbs = Math.max(...features.map((f) => Math.abs(f.shapValue)), isLogOddsScale ? 1.0 : 0.35);

  // Precompute waterfall cumulative steps functionally
  const featuresWithSteps = features.reduce<{
    items: Array<(typeof features)[0] & { startVal: number; endVal: number }>;
    acc: number;
  }>(
    (res, feat) => {
      const startVal = res.acc;
      const endVal = startVal + feat.shapValue;
      return {
        items: [...res.items, { ...feat, startVal, endVal }],
        acc: endVal,
      };
    },
    { items: [], acc: hasBase ? (baseValue as number) : 0.0 }
  ).items;

  const formatVal = (v: number) => {
    if (isLogOddsScale) {
      return `${v >= 0 ? "+" : ""}${v.toFixed(3)}`;
    }
    return `${v >= 0 ? "+" : ""}${(v * 100).toFixed(1)}%`;
  };

  const formatBase = (v: number) => {
    if (isLogOddsScale) {
      return `${v.toFixed(3)} ${unit}`;
    }
    return `${(v * 100).toFixed(1)}%`;
  };

  const formatFinal = (v: number) => {
    if (isLogOddsScale) {
      return `${v.toFixed(3)} ${unit}`;
    }
    return `${(v * 100).toFixed(1)}%`;
  };

  return (
    <div className="rounded-2xl border border-slate-700/60 bg-slate-900/90 p-6 shadow-2xl backdrop-blur-xl">
      <div className="mb-4 flex flex-col sm:flex-row sm:items-center justify-between gap-2">
        <div>
          <h3 className="text-lg font-bold text-slate-100 flex items-center gap-2">
            <span className="inline-block h-3 w-3 rounded-full bg-cyan-400 animate-pulse"></span>
            {title}
          </h3>
          <p className="text-xs text-slate-400 mt-0.5">
            {subtitle}
          </p>
        </div>
        <div className="flex items-center gap-4 text-xs font-medium">
          <div className="flex items-center gap-1.5">
            <div className="h-3 w-3 rounded bg-rose-500/80"></div>
            <span className="text-slate-300">Increases {targetClass}-class attribution</span>
          </div>
          <div className="flex items-center gap-1.5">
            <div className="h-3 w-3 rounded bg-emerald-500/80"></div>
            <span className="text-slate-300">Decreases {targetClass}-class attribution</span>
          </div>
        </div>
      </div>

      {/* Base Value Line */}
      <div className="mb-3 flex items-center justify-between rounded-lg bg-slate-800/60 px-3 py-1.5 text-xs text-slate-300 border border-slate-700/40">
        <span>Base Expected Value (E[f(x)]):</span>
        <span className={`font-mono font-bold ${hasBase ? "text-cyan-300" : "text-amber-300 italic font-sans"}`}>
          {hasBase ? formatBase(baseValue as number) : "Baseline unavailable"}
        </span>
      </div>

      {/* Waterfall Bars */}
      <div className="space-y-3">
        {featuresWithSteps.map((feat, idx) => {
          const isPositive = feat.shapValue >= 0;
          const absVal = Math.abs(feat.shapValue);
          const barWidthPercent = Math.min(100, (absVal / maxAbs) * 100);

          return (
            <div
              key={idx}
              onMouseEnter={() => setHoveredIdx(idx)}
              onMouseLeave={() => setHoveredIdx(null)}
              className={`group relative rounded-xl border p-3 transition-all duration-200 ${
                hoveredIdx === idx
                  ? "border-cyan-500/50 bg-slate-800/90 shadow-lg scale-[1.01]"
                  : "border-slate-800 bg-slate-800/40 hover:border-slate-700"
              }`}
            >
              <div className="flex items-center justify-between mb-1.5">
                <div className="flex items-center gap-2">
                  <span className="text-sm font-semibold text-slate-200">{feat.name}</span>
                  <span className="rounded bg-slate-700/80 px-2 py-0.5 font-mono text-xs text-slate-300">
                    {feat.value}
                  </span>
                </div>
                <span
                  className={`font-mono text-xs font-bold ${
                    isPositive ? "text-rose-400" : "text-emerald-400"
                  }`}
                >
                  {formatVal(feat.shapValue)}
                </span>
              </div>

              {/* Bar Container */}
              <div className="relative h-3.5 w-full rounded-full bg-slate-950/80 overflow-hidden border border-slate-800">
                <div
                  className={`h-full rounded-full transition-all duration-500 ease-out ${
                    isPositive
                      ? "bg-gradient-to-r from-rose-600 via-rose-500 to-pink-400 shadow-[0_0_10px_rgba(244,63,94,0.4)]"
                      : "bg-gradient-to-r from-emerald-600 via-emerald-500 to-teal-400 shadow-[0_0_10px_rgba(16,185,129,0.4)]"
                  }`}
                  style={{ width: `${barWidthPercent}%` }}
                />
              </div>

              {/* Tooltip on hover */}
              {hoveredIdx === idx && (
                <div className="mt-2 rounded-lg bg-slate-950 p-2.5 text-xs text-slate-300 border border-cyan-500/30 animate-in fade-in slide-in-from-top-1">
                  <p className="text-cyan-300 font-medium">{feat.description}</p>
                  <p className="mt-0.5 text-[11px] text-slate-400 font-mono">
                    {hasBase
                      ? `Shift: ${formatVal(feat.startVal)} \u2192 ${formatVal(feat.endVal)}`
                      : `Contribution: ${formatVal(feat.shapValue)} (cumulative sum: ${formatVal(feat.endVal)})`}
                  </p>
                </div>
              )}
            </div>
          );
        })}
      </div>

      {/* Final Outcome */}
      <div className="mt-4 space-y-2">
        <div className="flex items-center justify-between rounded-xl bg-gradient-to-r from-slate-800 via-slate-800 to-cyan-950/40 p-3 text-sm font-bold text-slate-100 border border-cyan-500/30">
          <span>{hasBase && hasFinal ? outcomeLabel : `SHAP Contribution Sum (\u2211 \u03c6\u1d62)`}</span>
          <span className="font-mono text-base text-cyan-300">
            {hasBase && hasFinal
              ? formatFinal(finalScore as number)
              : `${netAttribution >= 0 ? "+" : ""}${netAttribution.toFixed(3)} ${unit}`}
          </span>
        </div>
        <p className="text-[10px] text-slate-400 font-mono italic">
          {hasBase && hasFinal
            ? `* Genuine TreeExplainer SHAP sum: Base margin (${formatBase(baseValue as number)}) + net attributions (${formatVal((finalScore as number) - (baseValue as number))}) = ${formatFinal(finalScore as number)}. Decision margin for predicted research category. Distinct from posterior softmax classification probability.`
            : `* Local feature contributions sum to ${netAttribution >= 0 ? "+" : ""}${netAttribution.toFixed(3)} ${unit}. Base expected value is unavailable in this case record, so a total model margin is not calculated.`}
        </p>
      </div>
    </div>
  );
};
