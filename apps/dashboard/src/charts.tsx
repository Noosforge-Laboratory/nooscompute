import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from "recharts";
import { num, points, type Point } from "./format";
import type { Sample } from "./api";
import { Card, Empty } from "./ui";

const clock = (t: number) => new Date(t).toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });

export function Chart({ title, unit, data, max, names, digits = 0, steps }: { title: string; unit: string; data: Point[]; max?: number; names?: string[]; digits?: number; steps?: boolean }) {
  const measured = data.some((p) => p.a != null || p.b != null);
  return (
    <Card title={title} aside={names && (
      <span className="flex gap-3 text-xs text-ink2">
        {names.map((n, i) => <span key={n} className="flex items-center gap-1"><span className="h-0.5 w-3" style={{ background: `var(--s${i + 1})` }} />{n}</span>)}
      </span>
    )}>
      {!measured ? <Empty>No readings in this period</Empty> : (
        <ResponsiveContainer width="100%" height={170}>
          <LineChart data={data} margin={{ top: 4, right: 8, bottom: 0, left: 0 }}>
            <CartesianGrid vertical={false} stroke="var(--line)" />
            <XAxis dataKey="t" type="number" domain={["dataMin", "dataMax"]} tickFormatter={steps ? String : clock} tick={{ fill: "var(--ink-2)", fontSize: 11 }} stroke="var(--line)" minTickGap={30} />
            <YAxis width={60} domain={[0, max ?? "auto"]} tickFormatter={(v) => v >= 10_000 ? num(v / 1000, `k${unit}`) : num(v, unit, digits)} tick={{ fill: "var(--ink-2)", fontSize: 11 }} axisLine={false} tickLine={false} />
            <Tooltip isAnimationActive={false} labelFormatter={(t) => steps ? `Step ${t}` : new Date(Number(t)).toLocaleTimeString()} formatter={(v) => num(Number(v), unit, Math.max(1, digits))}
              contentStyle={{ background: "var(--surface)", border: "1px solid var(--line)", borderRadius: 6 }} itemStyle={{ color: "var(--ink)" }} />
            <Line dataKey="a" name={names?.[0] ?? title} stroke="var(--s1)" strokeWidth={2} dot={false} isAnimationActive={false} />
            {names?.[1] && <Line dataKey="b" name={names[1]} stroke="var(--s2)" strokeWidth={2} dot={false} isAnimationActive={false} />}
          </LineChart>
        </ResponsiveContainer>
      )}
    </Card>
  );
}

export function HostCharts({ samples }: { samples: Sample[] }) {
  const ram = (s: Sample) => s.ram_total_mib == null || s.ram_available_mib == null ? null : (s.ram_total_mib - s.ram_available_mib) / 1024;
  const mbps = (v: number | null) => (v == null ? null : (v * 8) / 1e6);
  const recent = samples.slice(-20).reverse();
  return (
    <>
      <div className="grid gap-4 lg:grid-cols-3">
        <Chart title="CPU utilization" unit="%" max={100} data={points(samples, (s) => s.cpu_pct)} />
        <Chart title="RAM used" unit=" GiB" data={points(samples, ram)} />
        <Chart title="Network" unit=" Mb/s" digits={1} names={["Received", "Sent"]} data={points(samples, (s) => mbps(s.net_rx_bytes_per_s), (s) => mbps(s.net_tx_bytes_per_s))} />
      </div>
      <details className="mt-4 rounded-lg border border-line bg-surface p-4">
        <summary className="cursor-pointer font-medium">Latest readings as a table</summary>
        <div className="overflow-x-auto"><table className="mt-2 w-full text-right tabular-nums">
          <thead className="text-ink2"><tr><th className="text-left">Time</th><th>CPU</th><th>RAM used</th><th>Received</th><th>Sent</th><th>Latency</th></tr></thead>
          <tbody>{recent.map((s) => <tr key={s.at} className="border-t border-line">
            <td className="text-left">{new Date(s.at).toLocaleTimeString()}</td><td>{num(s.cpu_pct, "%")}</td><td>{num(ram(s), " GiB", 1)}</td>
            <td>{num(mbps(s.net_rx_bytes_per_s), " Mb/s", 2)}</td><td>{num(mbps(s.net_tx_bytes_per_s), " Mb/s", 2)}</td><td>{num(s.latency_ms, " ms")}</td></tr>)}</tbody>
        </table></div>
      </details>
    </>
  );
}
