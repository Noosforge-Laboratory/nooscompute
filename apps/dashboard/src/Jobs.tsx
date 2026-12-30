import { useEffect, useState } from "react";
import { api, type GpuEvent, type Job, type Kaggle, type Metric } from "./api";
import type { Act } from "./App";
import { Chart } from "./charts";
import { Compare } from "./Compare";
import { MAX_RUNS, toggle } from "./runs";
import { ago, num, type Point } from "./format";
import { Button, Card, Empty, Status } from "./ui";
import { ColabRecovery } from "./ColabRecovery";

const PROVIDER: Record<string, string> = { kaggle: "Kaggle 2× T4", colab: "Colab", ssh: "Rented machine", local_cpu: "Local CPU test" };
type Detail = { id: string; metrics: Metric[]; gpus: GpuEvent[]; log: string };

/** tick changes on every job event; reloading at most once a second keeps fast jobs cheap. */
function useThrottled(tick: number) {
  const [value, setValue] = useState(tick);
  useEffect(() => {
    if (value === tick) return;
    const t = setTimeout(() => setValue(tick), 1000);
    return () => clearTimeout(t);
  }, [value === tick]); // eslint-disable-line -- later ticks must not restart the timer
  return value;
}

/** e.g. "DDP × 2", "Pipeline × 2", "Hybrid 2 data × 2 stages" */
function layout(s: Job["spec"]) {
  if (s.strategy === "hybrid") return `Hybrid ${s.data_parallel} data × ${s.pipeline_parallel} stages`;
  if (s.strategy === "pipeline") return `Pipeline × ${s.pipeline_parallel}`;
  return `${s.strategy.toUpperCase()} × ${s.data_parallel}`;
}

export function Jobs({ tick, act }: { tick: number; act: Act }) {
  const reload = useThrottled(tick);
  const [jobs, setJobs] = useState<Job[]>(), [selected, setSelected] = useState<string>();
  const [kaggle, setKaggle] = useState<Kaggle | string>(), [detail, setDetail] = useState<Detail>();
  const [picked, setPicked] = useState<(string | null)[]>(Array(MAX_RUNS).fill(null)), many = picked.filter(Boolean).length;
  const current = jobs?.find((j) => j.id === selected) ?? jobs?.[0];

  useEffect(() => void api<Kaggle>("/providers/kaggle").then(setKaggle, (e: Error) => setKaggle(e.message)), []);
  useEffect(() => {
    let stale = false;
    void api<Job[]>("/jobs").then((list) => { if (!stale) setJobs(list); }, () => {});
    return () => { stale = true; };
  }, [reload]);
  useEffect(() => {
    const id = current?.id;
    if (!id) return;
    let stale = false;
    Promise.all([api<Metric[]>(`/jobs/${id}/events?type=metric`), api<GpuEvent[]>(`/jobs/${id}/events?type=gpu`), api<{ text: string }>(`/jobs/${id}/logs?tail=200`)])
      .then(([metrics, gpus, log]) => stale || setDetail({ id, metrics, gpus, log: log.text }), () => {});
    return () => { stale = true; };
  }, [current?.id, reload]);

  if (!jobs) return <Empty>Loading…</Empty>;
  const d = detail?.id === current?.id ? detail : undefined;
  const line = (f: (m: Metric) => number | null): Point[] => (d?.metrics ?? []).map((m) => ({ t: m.step, a: f(m), b: null }));
  const gpu = (f: (g: GpuEvent["gpus"][number]) => number | null): Point[] =>
    (d?.gpus ?? []).map((e) => ({ t: e.at * 1000, a: e.gpus[0] ? f(e.gpus[0]) : null, b: e.gpus[1] ? f(e.gpus[1]) : null }));

  return <>
    <p className="text-ink2">{kaggle == null ? "Checking Kaggle…" : typeof kaggle === "string" ? kaggle
      : `Kaggle: ${kaggle.user} · GPU quota this week: ${num(kaggle.gpu_hours_used, "", 1)} of ${num(kaggle.gpu_hours_total, " h", 1)} used`}</p>
    <Card title="Jobs" aside={jobs.length > 1 && <span className="text-sm text-ink2">Tick 2 to {MAX_RUNS} jobs to compare them</span>}>
      {!jobs.length ? <Empty>No jobs yet. Submit one from JupyterLab with compute.submit(…).</Empty> :
        <div className="overflow-x-auto"><table className="w-full max-lg:block lg:[&_td]:px-2 lg:[&_th]:px-2"><thead className="text-left text-ink2 max-lg:sr-only"><tr><th>Name</th><th>Runs on</th><th>Layout</th><th>State</th><th>Created</th><th /></tr></thead>
          <tbody className="max-lg:block">{jobs.map((j) => <tr key={j.id} className={`border-t border-line max-lg:grid max-lg:grid-cols-[1fr_auto] max-lg:gap-x-3 max-lg:gap-y-1 max-lg:p-3 ${j.id === current?.id ? "bg-page" : ""}`}>
            <td className="min-w-0 wrap-anywhere lg:py-2">
              {jobs.length > 1 && <input type="checkbox" className="mr-2 size-4 align-middle" aria-label={`Compare ${j.spec.name} ${j.id.slice(0, 8)}`} checked={picked.includes(j.id)}
                disabled={many === MAX_RUNS && !picked.includes(j.id)} onChange={() => setPicked((p) => toggle(p, j.id))} />}
              <button className="text-left font-medium underline" aria-current={j.id === current?.id} onClick={() => setSelected(j.id)}>{j.spec.name}</button>
              {j.spec.resume_from && <div className="text-xs text-ink2">From <button className="underline" onClick={() => setSelected(j.spec.resume_from ?? undefined)}>{j.spec.resume_from.slice(0, 8)}</button></div>}
            </td>
            <td className="wrap-anywhere">{PROVIDER[j.spec.provider] ?? j.spec.provider}{j.spec.machine && !j.spec.machine.startsWith("ssh:") && `: ${j.spec.machine}`}</td>
            <td className="max-lg:text-right">{layout(j.spec)}, {j.spec.mixed_precision === "no" ? "fp32" : j.spec.mixed_precision}</td>
            <td className="wrap-anywhere max-lg:col-span-2"><Status value={j.state} />{j.error && <div className="text-xs text-ink2">{j.error}</div>}</td>
            <td className="whitespace-nowrap max-lg:col-start-2 max-lg:row-start-1 max-lg:text-right max-lg:text-ink2">{ago(j.created_at)}</td>
            <td className="space-x-2 text-right whitespace-nowrap max-lg:col-span-2 max-lg:empty:hidden">{j.url && <a className="underline" href={j.url} target="_blank" rel="noreferrer">Open on Kaggle</a>}
              {j.state === "created" && <Button onClick={() => act(() => api(`/jobs/${j.id}/start`, "POST"))}>Start</Button>}
              {j.spec.provider !== "kaggle" && j.state === "running" && <Button onClick={() => act(() => api(`/jobs/${j.id}/cancel`, "POST"))}>Cancel</Button>}</td>
          </tr>)}</tbody></table></div>}
    </Card>
    {many > 1 && <Compare jobs={jobs} picked={picked} reload={reload} clear={() => setPicked(Array(MAX_RUNS).fill(null))} />}
    {current?.spec.provider === "colab" && ["running", "failed"].includes(current.state) &&
      <ColabRecovery key={current.id + current.state} job={current} act={act} select={setSelected}
        onStarted={(child) => {
          setJobs((list) => [child, ...(list ?? []).filter((j) => j.id !== child.id)]);
          setSelected(child.id);
        }} />}
    {current && d && <>
      <div className="grid gap-4 lg:grid-cols-3">
        <Chart steps title="Loss" unit="" digits={2} data={line((m) => m.loss)} />
        <Chart steps title="Throughput" unit="/s" data={line((m) => m.samples_per_s)} />
        <Chart steps title="Step time" unit=" ms" digits={1} data={line((m) => m.step_time_s == null ? null : m.step_time_s * 1000)} />
        <Chart steps title="Learning rate" unit="" digits={5} data={line((m) => m.lr)} />
        <Chart title="GPU utilization" unit="%" max={100} names={["GPU 0", "GPU 1"]} data={gpu((g) => g.utilization_pct)} />
        <Chart title="VRAM used per GPU" unit=" GiB" digits={1} names={["GPU 0", "GPU 1"]} data={gpu((g) => g.memory_used_mib == null ? null : g.memory_used_mib / 1024)} />
      </div>
      <Card title="Log (last 200 lines)"><pre className="max-h-96 overflow-auto text-xs whitespace-pre-wrap">{d.log || "No output yet."}</pre></Card>
    </>}
  </>;
}
