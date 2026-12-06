import type { Analysis } from "@/lib/api";

const SEVERITY_COPY: Record<Analysis["severity"], string> = {
  balanced: "Classes are close to even. Resampling is unlikely to matter.",
  mild: "Slight skew. Accuracy still works, but check per-class metrics.",
  moderate: "The minority class is noticeably under-represented. Resampling is worth testing.",
  severe: "Accuracy will mislead here. Use F1, PR-AUC and recall on the minority class.",
  extreme: "Very few minority examples. Expect high variance and treat results with caution.",
};

export default function DistributionChart({ a }: { a: Analysis }) {
  const max = Math.max(...a.classes.map((c) => c.count));
  return (
    <div>
      <div className="stats">
        <div className="stat"><span>Rows</span><b>{a.rows.toLocaleString()}</b></div>
        <div className="stat"><span>Features</span><b>{a.features}</b></div>
        <div className="stat"><span>Imbalance ratio</span><b>{a.imbalance_ratio}:1</b></div>
        <div className="stat"><span>Severity</span><b className={`sev sev-${a.severity}`}>{a.severity}</b></div>
      </div>
      <div className="bars" role="img" aria-label="Class distribution">
        {a.classes.map((c) => (
          <div className="bar-row" key={c.label}>
            <div className="bar-label" title={c.label}>{c.label}</div>
            <div className="bar-track"><div className="bar-fill" style={{ width: `${(c.count / max) * 100}%` }} /></div>
            <div className="bar-val">{c.count.toLocaleString()} <small>({(c.share * 100).toFixed(1)}%)</small></div>
          </div>
        ))}
      </div>
      <p className="hint">{SEVERITY_COPY[a.severity]}</p>
      {a.missing_target > 0 && <p className="warn">{a.missing_target} rows with a missing target were dropped.</p>}
    </div>
  );
}
