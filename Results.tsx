"use client";
import { useState } from "react";
import type { Benchmark, Row } from "@/lib/api";

type MetricKey = "f1" | "minority_f1" | "roc_auc" | "pr_auc" | "precision" | "recall";
const METRICS: { key: MetricKey; label: string; help: string }[] = [
  { key: "f1", label: "Macro F1", help: "Average F1 across classes. The headline metric for imbalanced data." },
  { key: "minority_f1", label: "Minority F1", help: "F1 on the rarest class only." },
  { key: "roc_auc", label: "ROC-AUC", help: "Ranking quality across thresholds. Can look optimistic when negatives dominate." },
  { key: "pr_auc", label: "PR-AUC", help: "Precision-recall area (binary only). Stricter than ROC-AUC under imbalance." },
  { key: "precision", label: "Precision", help: "Macro-averaged precision." },
  { key: "recall", label: "Recall", help: "Macro-averaged recall." },
];
const COLORS = ["#8a94a6", "#2f7de1", "#12a37f", "#e8912d", "#a259d9"];

const fmt = (v: number | null, d = 3) => (v === null || v === undefined ? "n/a" : v.toFixed(d));

export default function Results({ data }: { data: Benchmark }) {
  const [metric, setMetric] = useState<MetricKey>("f1");
  const m = METRICS.find((x) => x.key === metric)!;
  const get = (s: string, c: string) => data.results.find((r) => r.strategy === s && r.classifier === c)!;
  const unavailable = data.results.every((r) => r[metric] === null);

  const W = 760, H = 280, padL = 40, padB = 28, padT = 12;
  const gw = (W - padL) / data.classifiers.length;
  const bw = Math.min(26, (gw - 24) / data.strategies.length);
  const y = (v: number) => padT + (1 - v) * (H - padT - padB);

  return (
    <div>
      <div className="cards">
        <div className="card-hl">
          <span>Best overall (macro F1)</span>
          <b>{data.best.classifier} + {data.best.strategy}</b>
          <em>{data.best.f1.toFixed(3)}</em>
        </div>
        <div className="card-hl">
          <span>Biggest gain over baseline</span>
          {data.best_gain && data.best_gain.f1_gain_pct > 0 ? (
            <><b>{data.best_gain.classifier} + {data.best_gain.strategy}</b><em>+{data.best_gain.f1_gain_pct.toFixed(1)}% F1</em></>
          ) : (<><b>No strategy beat the baseline</b><em>0%</em></>)}
        </div>
        <div className="card-hl">
          <span>Evaluation</span>
          <b>{data.folds}-fold stratified CV</b>
          <em>{data.rows_used.toLocaleString()} rows</em>
        </div>
      </div>

      <div className="tabs" role="tablist">
        {METRICS.map((x) => (
          <button key={x.key} role="tab" aria-selected={x.key === metric}
            className={x.key === metric ? "tab on" : "tab"} onClick={() => setMetric(x.key)}>{x.label}</button>
        ))}
      </div>
      <p className="hint">{m.help}</p>

      {unavailable ? <p className="warn">{m.label} is not available for this dataset type.</p> : (
        <>
          <svg viewBox={`0 0 ${W} ${H}`} className="chart" role="img" aria-label={`${m.label} by classifier and strategy`}>
            {[0, 0.25, 0.5, 0.75, 1].map((t) => (
              <g key={t}>
                <line x1={padL} x2={W} y1={y(t)} y2={y(t)} stroke="#e6e9ef" />
                <text x={padL - 6} y={y(t) + 4} textAnchor="end" fontSize="11" fill="#6b7587">{t.toFixed(2)}</text>
              </g>
            ))}
            {data.classifiers.map((c, ci) => {
              const x0 = padL + ci * gw + (gw - bw * data.strategies.length) / 2;
              return (
                <g key={c}>
                  {data.strategies.map((s, si) => {
                    const r = get(s, c); const v = r[metric]; if (v === null) return null;
                    const sd = (r[`${metric}_std` as keyof Row] as number | null) ?? 0;
                    const cx = x0 + si * bw + bw / 2;
                    return (
                      <g key={s}>
                        <rect x={x0 + si * bw + 1} y={y(v)} width={bw - 2} height={H - padB - y(v)} rx="3" fill={COLORS[si]}>
                          <title>{`${c} / ${s}: ${v.toFixed(3)} ± ${sd.toFixed(3)}`}</title>
                        </rect>
                        {sd > 0 && <g stroke="#2b3342" strokeWidth="1.2">
                          <line x1={cx} x2={cx} y1={y(Math.min(1, v + sd))} y2={y(Math.max(0, v - sd))} />
                          <line x1={cx - 3} x2={cx + 3} y1={y(Math.min(1, v + sd))} y2={y(Math.min(1, v + sd))} />
                          <line x1={cx - 3} x2={cx + 3} y1={y(Math.max(0, v - sd))} y2={y(Math.max(0, v - sd))} />
                        </g>}
                      </g>
                    );
                  })}
                  <text x={padL + ci * gw + gw / 2} y={H - 8} textAnchor="middle" fontSize="12" fill="#2b3342">{c}</text>
                </g>
              );
            })}
          </svg>
          <div className="legend">
            {data.strategies.map((s, i) => <span key={s}><i style={{ background: COLORS[i] }} />{s}</span>)}
            <span className="muted">Whiskers show ±1 std across folds</span>
          </div>
        </>
      )}

      <h3>Full results</h3>
      <div className="table-wrap">
        <table>
          <thead>
            <tr><th>Classifier</th><th>Strategy</th><th>Macro F1</th><th>Δ vs baseline</th><th>Minority F1</th>
              <th>ROC-AUC</th><th>PR-AUC</th><th>Precision</th><th>Recall</th><th>Time</th></tr>
          </thead>
          <tbody>
            {data.classifiers.flatMap((c) => data.strategies.map((s) => {
              const r = get(s, c);
              const top = data.best.classifier === c && data.best.strategy === s;
              const g = r.f1_gain_pct;
              return (
                <tr key={c + s} className={top ? "top" : ""}>
                  <td>{c}</td><td>{s}</td>
                  <td>{fmt(r.f1)} <small>±{fmt(r.f1_std)}</small></td>
                  <td className={g === null ? "" : g > 0 ? "pos" : g < 0 ? "neg" : ""}>{g === null ? "n/a" : `${g > 0 ? "+" : ""}${g.toFixed(1)}%`}</td>
                  <td>{fmt(r.minority_f1)}</td><td>{fmt(r.roc_auc)}</td><td>{fmt(r.pr_auc)}</td>
                  <td>{fmt(r.precision)}</td><td>{fmt(r.recall)}</td><td>{r.seconds.toFixed(1)}s</td>
                </tr>
              );
            }))}
          </tbody>
        </table>
      </div>
      {data.truncated_to && <p className="warn">Large dataset: a stratified sample of {data.truncated_to.toLocaleString()} rows was used to keep the benchmark fast.</p>}
      {data.notes.map((n) => <p className="warn" key={n}>{n}</p>)}
      <p className="hint">Resampling and preprocessing are fit on each training fold only, so test folds never see synthetic or duplicated rows. "Cost-sensitive" uses balanced class weights instead of resampling.</p>
    </div>
  );
}
