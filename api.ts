// Empty = same origin (production). Dev points at localhost via .env.development.
export const API = process.env.NEXT_PUBLIC_API_URL ?? "";

export type ClassInfo = { label: string; count: number; share: number };
export type Analysis = {
  rows: number; features: number; target: string; classes: ClassInfo[];
  majority_class: string; minority_class: string; imbalance_ratio: number;
  severity: "balanced" | "mild" | "moderate" | "severe" | "extreme"; missing_target: number;
};
export type Row = {
  strategy: string; classifier: string; train_size: number; seconds: number; f1_gain_pct: number | null;
  f1: number | null; f1_std: number | null; precision: number | null; precision_std: number | null;
  recall: number | null; recall_std: number | null; minority_f1: number | null; minority_f1_std: number | null;
  roc_auc: number | null; roc_auc_std: number | null; pr_auc: number | null; pr_auc_std: number | null;
};
export type Benchmark = {
  analysis: Analysis; task: "binary" | "multiclass"; folds: number; rows_used: number; truncated_to: number | null;
  strategies: string[]; classifiers: string[]; results: Row[]; notes: string[];
  best: { strategy: string; classifier: string; f1: number };
  best_gain: { strategy: string; classifier: string; f1_gain_pct: number } | null;
};
export type Sample = { id: string; title: string; target: string; blurb: string };
export type Source = { kind: "sample"; id: string } | { kind: "file"; file: File; target: string };

async function handle<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let msg = `Request failed (${res.status})`;
    try { const j = await res.json(); if (j.detail) msg = typeof j.detail === "string" ? j.detail : JSON.stringify(j.detail); } catch {}
    throw new Error(msg);
  }
  return res.json();
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  try {
    return await handle<T>(await fetch(`${API}${path}`, init));
  } catch (e) {
    if (e instanceof TypeError) throw new Error(`Cannot reach the API${API ? ` at ${API}` : ""}. Is the backend running?`);
    throw e;
  }
}

const form = (file: File, target?: string) => {
  const f = new FormData(); f.append("file", file); if (target) f.append("target", target); return f;
};

export const getSamples = () => request<Sample[]>("/api/samples");
export const getColumns = (file: File) =>
  request<{ columns: string[]; rows: number; guess: string }>("/api/columns", { method: "POST", body: form(file) });
export const analyze = (s: Source) =>
  s.kind === "sample" ? request<Analysis>(`/api/samples/${s.id}/analyze`)
    : request<Analysis>("/api/analyze", { method: "POST", body: form(s.file, s.target) });
export const benchmark = (s: Source) =>
  s.kind === "sample" ? request<Benchmark>(`/api/samples/${s.id}/benchmark`)
    : request<Benchmark>("/api/benchmark", { method: "POST", body: form(s.file, s.target) });
