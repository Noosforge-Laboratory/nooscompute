import type { Job, Metric } from "./api";

export const MAX_RUNS = 4;
export type Run = { job: Job; metrics: Metric[] };
export type Row = { step: number } & Record<string, number | null>;

const value = (m: Metric, key: string) => {
  const v = (m as unknown as Record<string, unknown>)[key];
  return typeof v === "number" && Number.isFinite(v) ? v : null;
};

/** Everything the runs logged that is a number, the loss first. */
export function keys(runs: Run[]): string[] {
  const found = new Set(runs.flatMap((r) => r.metrics.flatMap((m) => Object.keys(m).filter((k) => value(m, k) != null))));
  for (const k of ["step", "at"]) found.delete(k);
  return [...found].sort((a, b) => Number(b === "loss") - Number(a === "loss") || a.localeCompare(b));
}

/** One row per step. A run that logged nothing at a step has no value there, never a made-up one. */
export function rows(runs: Run[], key: string): Row[] {
  const all = new Map<number, Row>();
  for (const { job, metrics } of runs) {
    for (const m of metrics) {
      const row = all.get(m.step) ?? { step: m.step } as Row;
      row[job.id] = value(m, key);
      all.set(m.step, row);
    }
  }
  return [...all.values()].sort((a, b) => a.step - b.step);
}

export type Summary = { last: number; low: number; lowStep: number; high: number; highStep: number };

export function summary({ metrics }: Run, key: string): Summary | null {
  let s: Summary | null = null;
  for (const m of metrics) {
    const v = value(m, key);
    if (v == null) continue;
    s ??= { last: v, low: v, lowStep: m.step, high: v, highStep: m.step };
    s.last = v;
    if (v < s.low) [s.low, s.lowStep] = [v, m.step];
    if (v > s.high) [s.high, s.highStep] = [v, m.step];
  }
  return s;
}

/** Adds or removes a run. Each keeps its place, and so its colour, while others come and go. */
export function toggle(picked: (string | null)[], id: string): (string | null)[] {
  if (picked.includes(id)) return picked.map((p) => (p === id ? null : p));
  const free = picked.indexOf(null);
  return free < 0 ? picked : picked.map((p, i) => (i === free ? id : p));
}

/** Short enough for an axis, exact enough to tell runs apart. */
export const short = (v: number) => (v !== 0 && (Math.abs(v) < 0.001 || Math.abs(v) >= 1e6) ? v.toExponential(2) : String(Number(v.toPrecision(4))));
