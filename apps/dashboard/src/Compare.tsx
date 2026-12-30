import { useEffect, useState } from "react";
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { api, type Job, type Metric } from "./api";
import { keys, rows, short, summary, type Run } from "./runs";
import { Button, Card, Empty } from "./ui";

const LABEL: Record<string, string> = { loss: "Loss", lr: "Learning rate", samples_per_s: "Samples per second", step_time_s: "Step time (s)" };
const colour = (slot: number) => `var(--s${slot + 1})`;
const Swatch = ({ slot }: { slot: number }) => <span aria-hidden className="mr-1.5 inline-block h-0.5 w-3 align-middle" style={{ background: colour(slot) }} />;

/** One metric of several runs in one chart. `picked` holds job ids by colour. */
export function Compare({ jobs, picked, reload, clear }: { jobs: Job[]; picked: (string | null)[]; reload: number; clear: () => void }) {
  const [loaded, setLoaded] = useState<Record<string, Metric[]>>({}), [wanted, setWanted] = useState("loss");
  const ids = picked.filter((p) => p != null);
  useEffect(() => {
    let stale = false;
    for (const id of ids) void api<Metric[]>(`/jobs/${id}/events?type=metric`).then((m) => { if (!stale) setLoaded((l) => ({ ...l, [id]: m })); }, () => {});
    return () => { stale = true; };
  }, [ids.join(), reload]); // eslint-disable-line -- ids is a new array every time

  const runs = picked.flatMap((id, slot) => {
    const job = jobs.find((j) => j.id === id);
    return job ? [{ slot, job, metrics: loaded[job.id] ?? [] }] : [];
  });
  const offered = keys(runs as Run[]), key = offered.includes(wanted) ? wanted : offered[0];
  return <Card title={`Compare ${runs.length} runs`} aside={<span className="flex items-center gap-2">
    {key && <label className="text-sm text-ink2">Metric <select className="ml-1 rounded-md border border-line bg-page px-2 py-1 text-ink" value={key} onChange={(e) => setWanted(e.target.value)}>
      {offered.map((k) => <option key={k} value={k}>{LABEL[k] ?? k}</option>)}</select></label>}
    <Button onClick={clear}>Clear</Button></span>}>
    {!key ? <Empty>These runs have not logged any metrics.</Empty> : <>
      <ResponsiveContainer width="100%" height={260}>
        <LineChart data={rows(runs, key)} margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
          <CartesianGrid vertical={false} stroke="var(--line)" />
          <XAxis dataKey="step" type="number" domain={["dataMin", "dataMax"]} tick={{ fill: "var(--ink-2)", fontSize: 11 }} stroke="var(--line)" minTickGap={30} />
          <YAxis width={60} domain={["auto", "auto"]} tickFormatter={short} tick={{ fill: "var(--ink-2)", fontSize: 11 }} axisLine={false} tickLine={false} />
          <Tooltip isAnimationActive={false} labelFormatter={(s) => `Step ${s}`} formatter={(v) => short(Number(v))}
            contentStyle={{ background: "var(--surface)", border: "1px solid var(--line)", borderRadius: 6 }} itemStyle={{ color: "var(--ink)" }} />
          {runs.map((r) => <Line key={r.job.id} dataKey={r.job.id} name={`${r.job.spec.name} (${r.job.id.slice(0, 8)})`} stroke={colour(r.slot)} strokeWidth={2}
            dot={r.metrics.length === 1} connectNulls isAnimationActive={false} />)}
        </LineChart>
      </ResponsiveContainer>
      <div className="mt-3 overflow-x-auto"><table className="w-full text-right tabular-nums [&_td]:px-2 [&_td]:py-1.5 [&_th]:px-2">
        <thead className="text-ink2"><tr><th className="text-left">Run</th><th className="text-left">Arguments</th><th>Last</th><th>Lowest</th><th>Highest</th></tr></thead>
        <tbody>{runs.map((r) => {
          const s = summary(r, key);
          const at = (v: number, step: number) => <>{short(v)} <span className="text-xs whitespace-nowrap text-ink2">step {step}</span></>;
          return <tr key={r.job.id} className="border-t border-line">
            <td className="text-left"><Swatch slot={r.slot} />{r.job.spec.name} <span className="text-xs text-ink2">{r.job.id.slice(0, 8)}</span></td>
            <td className="text-left text-xs wrap-anywhere text-ink2">{r.job.spec.args.join(" ") || "none"}</td>
            <td>{s ? short(s.last) : "N/A"}</td><td>{s ? at(s.low, s.lowStep) : "N/A"}</td><td>{s ? at(s.high, s.highStep) : "N/A"}</td></tr>;
        })}</tbody>
      </table></div>
    </>}
  </Card>;
}
