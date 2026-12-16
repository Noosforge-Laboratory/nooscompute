import { useEffect, useState } from "react";
import { api, type Gpu, type Job, type Runtime, type Targets } from "./api";
import { ago, gib } from "./format";
import { useLocal } from "./local";
import { Card, Empty } from "./ui";

type Box = { title: string; state: string; live: boolean; rows: string[]; from: number; carries: string; id?: string };
const ROW = 22, HEAD = 56, GAP = 20, LEFT = 290, RIGHT = 500, WIDE = 360, PART = 72;

/** Only draws what has answered. A solid line carries something now; a dashed one does not. */
export function SystemMap({ targets, runtimes, gpus, tick }: { targets?: Targets; runtimes: Runtime[]; gpus: Gpu[]; tick: number }) {
  const { session, services } = useLocal();
  const [jobs, setJobs] = useState<Job[]>([]);
  useEffect(() => { api<Job[]>("/jobs").then(setJobs).catch(() => {}); }, [tick]);
  if (!session || !services) return <Empty>Loading…</Empty>;
  const { ollama, jupyter } = services, up = (s: string) => s === "ready";
  const checked = session.checked, reached = checked?.ok === true;
  const active = jobs.filter((j) => ["submitting", "queued", "running", "collecting"].includes(j.state));

  const parts = [
    { name: "Controller", text: active.length ? `${active.length} active training job(s)` : "No active training jobs", on: true },
    { name: "Jupyter", text: up(jupyter.state) ? "127.0.0.1:8890" : jupyter.state, on: up(jupyter.state) },
    { name: "Ollama API", text: up(ollama.state) ? `${ollama.url!.slice(7)}${ollama.model ? ` · ${ollama.model}` : ""}` : ollama.state, on: up(ollama.state) },
  ];
  const ollamaLive = up(ollama.state) && ollama.via_kaggle;
  const session_: Box = {
    title: "Kaggle session", live: reached || ollamaLive, from: 2, carries: "",
    state: !session.saved ? "Not connected" : checked ? `${reached ? "Answered" : "Did not answer"} ${ago(checked.at)}` : "Saved link, not checked yet",
    rows: [...(reached ? checked!.gpus!.map((g, i) => `GPU ${i} ${g.name} · ${gib(g.used_mib)} of ${gib(g.total_mib)}`) : []),
      ...(ollamaLive ? [`Ollama${ollama.model ? ` · ${ollama.model}` : ""}`] : [])],
  };
  const boxes: Box[] = [session_,
    ...active.filter((j) => j.spec.provider === "kaggle").map((j): Box => ({ title: "Kaggle job", state: j.state, live: j.state === "running", from: 0, carries: "training", rows: [j.spec.name, `${j.spec.strategy.toUpperCase()} on ${j.spec.data_parallel * j.spec.pipeline_parallel} GPU(s)`] })),
    ...runtimes.filter((r) => r.state !== "expired").map((r): Box => ({
      id: `colab:${r.id}`, title: `Colab runtime · ${r.accelerator === "NONE" ? "CPU" : r.accelerator}`, state: r.state, live: r.state === "connected", from: 0, carries: "telemetry",
      rows: gpus.filter((g) => g.runtime_id === r.id).map((g) => `GPU ${g.index} ${g.name} · ${gib(g.memory_used_mib)} of ${gib(g.memory_total_mib)}`) }))];

  const chosen = targets?.targets.find((t) => t.id === targets.active);
  for (const t of targets?.targets ?? []) {
    if (t.kind === "ssh" || (t.kind === "local" && t.id === targets!.active)) boxes.push({
      title: t.kind === "ssh" ? `Rented · ${t.label}` : "Training on this computer", state: t.state, live: t.live, from: 1, carries: t.id === chosen?.id ? "notebook cells" : "",
      rows: t.gpus.length ? t.gpus.map((g) => `GPU ${g.index} ${g.name} · ${gib(g.memory_used_mib)} of ${gib(g.memory_total_mib)}`) : t.kind === "local" ? [`CPU, ${t.cpu_cores ?? "?"} cores`] : [] });
  }

  let y = 0;
  const placed = boxes.map((b) => { const h = HEAD + b.rows.length * ROW + 8, at = y; y += h + GAP; return { ...b, y: at, h }; });
  const leftHeight = 44 + parts.length * PART, height = Math.max(y - GAP, leftHeight) + 4;
  const partY = (i: number) => 44 + i * PART + 28;
  const line = (from: number, to: (typeof placed)[number], live: boolean, label: string, shift = 0) => {
    const a = partY(from), b = to.y + to.h / 2 + shift, middle = (LEFT + RIGHT) / 2;
    return <g key={`${label}-${to.y}`}>
      <path d={`M${LEFT - 12} ${a} C${middle} ${a} ${middle} ${b} ${RIGHT} ${b}`} fill="none" stroke={live ? "var(--s1)" : "var(--ink-2)"} strokeWidth={live ? 2 : 1} strokeDasharray={live ? undefined : "4 4"} />
      <text x={middle} y={(a + b) / 2 - 7} textAnchor="middle" fontSize={12} fill="var(--ink-2)" stroke="var(--surface)" strokeWidth={5} paintOrder="stroke">{label}</text></g>;
  };
  const cut = (s: string, n: number) => s.length > n ? `${s.slice(0, n - 1)}…` : s;

  return <Card title="How things are connected" aside={<span className="text-sm text-ink2">Solid: in use or ready · Dashed: not connected</span>}>
    <div className="overflow-x-auto"><svg width={RIGHT + WIDE + 2} height={height} viewBox={`-1 -1 ${RIGHT + WIDE + 2} ${height}`} role="img"
      aria-label={`This computer: ${parts.map((p) => `${p.name}, ${p.text}`).join("; ")}. ${boxes.map((b) => `${b.title}: ${b.state}${b.rows.length ? `, ${b.rows.join(", ")}` : ""}`).join(". ")}`}>
      {chosen?.kind === "kaggle" && line(1, placed[0], up(jupyter.state) && reached, "notebook cells", -14)}
      {chosen?.kind === "colab" && placed.filter((b) => b.id === chosen.id).map((b) => line(1, b, b.live, "notebook cells", 12))}
      {line(2, placed[0], ollamaLive, "prompts", 14)}
      {placed.slice(1).map((b) => line(b.from, b, b.live, b.carries))}
      <rect width={LEFT} height={leftHeight} rx={8} fill="var(--page)" stroke="var(--line)" />
      <text x={14} y={26} fontSize={14} fontWeight={600} fill="var(--ink)">This computer</text>
      {parts.map((p, i) => <g key={p.name} transform={`translate(12 ${44 + i * PART})`}>
        <rect width={LEFT - 24} height={56} rx={6} fill="var(--surface)" stroke="var(--line)" />
        <circle cx={16} cy={20} r={4} fill={p.on ? "var(--good)" : "none"} stroke={p.on ? "var(--good)" : "var(--ink-2)"} />
        <text x={28} y={24} fontSize={13} fontWeight={600} fill="var(--ink)">{p.name}</text>
        <text x={28} y={43} fontSize={12} fill="var(--ink-2)">{cut(p.text.replace(/^./, (c) => c.toUpperCase()), 36)}</text></g>)}
      {placed.map((b) => <g key={b.y} transform={`translate(${RIGHT} ${b.y})`}>
        <rect width={WIDE} height={b.h} rx={8} fill="var(--page)" stroke="var(--line)" />
        <circle cx={18} cy={22} r={4} fill={b.live ? "var(--good)" : "none"} stroke={b.live ? "var(--good)" : "var(--ink-2)"} />
        <text x={30} y={26} fontSize={14} fontWeight={600} fill="var(--ink)">{cut(b.title, 40)}</text>
        <text x={30} y={45} fontSize={12} fill="var(--ink-2)">{b.state.replace(/^./, (c) => c.toUpperCase())}</text>
        {b.rows.map((r, i) => <text key={i} x={30} y={HEAD + 14 + i * ROW} fontSize={13} fill="var(--ink)">{cut(r, 48)}</text>)}</g>)}
    </svg></div>
    <p className="mt-3 text-sm text-ink2">GPU memory of the Kaggle session is from its last check. Use "Check now" on the Connect page for a new reading.</p>
  </Card>;
}
