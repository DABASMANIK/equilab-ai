"use client";
import { useEffect, useRef, useState } from "react";
import DistributionChart from "@/components/DistributionChart";
import Results from "@/components/Results";
import { Analysis, Benchmark, Sample, Source, analyze, benchmark, getColumns, getSamples } from "@/lib/api";

type Stage = "idle" | "analyzing" | "ready" | "benchmarking" | "done";

export default function Home() {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [source, setSource] = useState<Source | null>(null);
  const [label, setLabel] = useState("");
  const [columns, setColumns] = useState<string[]>([]);
  const [pendingFile, setPendingFile] = useState<File | null>(null);
  const [target, setTarget] = useState("");
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [result, setResult] = useState<Benchmark | null>(null);
  const [stage, setStage] = useState<Stage>("idle");
  const [error, setError] = useState("");
  const [elapsed, setElapsed] = useState(0);
  const runId = useRef(0);

  useEffect(() => { getSamples().then(setSamples).catch((e) => setError(e.message)); }, []);
  useEffect(() => {
    if (stage !== "benchmarking") return;
    setElapsed(0);
    const t = setInterval(() => setElapsed((s) => s + 1), 1000);
    return () => clearInterval(t);
  }, [stage]);

  async function pick(src: Source, name: string) {
    const id = ++runId.current;
    setSource(src); setLabel(name); setError(""); setResult(null); setAnalysis(null); setStage("analyzing");
    try {
      const a = await analyze(src);
      if (id !== runId.current) return;
      setAnalysis(a); setStage("ready");
    } catch (e) {
      if (id !== runId.current) return;
      setError((e as Error).message); setStage("idle");
    }
  }

  async function onFile(file: File | undefined) {
    if (!file) return;
    setError(""); setAnalysis(null); setResult(null); setSource(null); setStage("idle");
    try {
      const c = await getColumns(file);
      setPendingFile(file); setColumns(c.columns); setTarget(c.guess);
    } catch (e) { setError((e as Error).message); setPendingFile(null); setColumns([]); }
  }

  async function run() {
    if (!source) return;
    const id = ++runId.current;
    setError(""); setStage("benchmarking");
    try {
      const r = await benchmark(source);
      if (id !== runId.current) return;
      setResult(r); setStage("done");
    } catch (e) {
      if (id !== runId.current) return;
      setError((e as Error).message); setStage("ready");
    }
  }

  const busy = stage === "analyzing" || stage === "benchmarking";

  return (
    <main>
      <header>
        <h1>EquiLab <span>AI</span></h1>
        <p>Find out how imbalanced your dataset is, then benchmark four ways of fixing it across three classifiers.</p>
      </header>

      {error && <div className="alert" role="alert">{error}</div>}

      <section>
        <h2><i>1</i> Choose a dataset</h2>
        <div className="samples">
          {samples.map((s) => (
            <button key={s.id} className={source?.kind === "sample" && source.id === s.id ? "sample on" : "sample"}
              disabled={busy} onClick={() => pick({ kind: "sample", id: s.id }, s.title)}>
              <b>{s.title}</b><span>{s.blurb}</span>
            </button>
          ))}
        </div>
        <div className="upload">
          <label className="file">
            <input type="file" accept=".csv,text/csv" disabled={busy} onChange={(e) => onFile(e.target.files?.[0])} />
            Upload your own CSV
          </label>
          {pendingFile && (
            <>
              <span className="muted">{pendingFile.name}</span>
              <label>Target column{" "}
                <select value={target} onChange={(e) => setTarget(e.target.value)} disabled={busy}>
                  {columns.map((c) => <option key={c}>{c}</option>)}
                </select>
              </label>
              <button className="primary" disabled={busy}
                onClick={() => pick({ kind: "file", file: pendingFile, target }, pendingFile.name)}>Analyze</button>
            </>
          )}
        </div>
      </section>

      {stage === "analyzing" && <p className="status">Analyzing class balance…</p>}

      {analysis && (
        <section>
          <h2><i>2</i> Imbalance report <small>{label}</small></h2>
          <DistributionChart a={analysis} />
          <button className="primary big" onClick={run} disabled={busy}>
            {stage === "benchmarking" ? `Benchmarking… ${elapsed}s` : result ? "Run benchmark again" : "Run benchmark"}
          </button>
          {stage === "benchmarking" && <p className="hint">Training 15 models × 5 folds. Larger datasets can take up to a minute.</p>}
        </section>
      )}

      {result && (
        <section>
          <h2><i>3</i> Benchmark</h2>
          <Results data={result} />
        </section>
      )}
    </main>
  );
}
