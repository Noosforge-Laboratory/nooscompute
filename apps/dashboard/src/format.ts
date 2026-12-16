import type { Sample } from "./api";

/** Missing readings stay visibly missing. */
export const num = (v: number | null | undefined, unit = "", digits = 0) =>
  v == null ? "N/A" : `${v.toFixed(digits)}${unit}`;
export const gib = (mib: number | null | undefined) => num(mib == null ? null : mib / 1024, " GiB", 1);
export const ago = (iso: string | null, now = Date.now()) => {
  if (!iso) return "never";
  const s = Math.max(0, Math.round((now - Date.parse(iso)) / 1000));
  return s < 60 ? `${s}s ago` : s < 3600 ? `${Math.floor(s / 60)}m ago` : s < 86400 ? `${Math.floor(s / 3600)}h ago` : `${Math.floor(s / 86400)}d ago`;
};
export const uptime = (s: number | null | undefined) =>
  s == null ? "N/A" : `${Math.floor(s / 3600)}h ${Math.floor((s % 3600) / 60)}m`;

export type Point = { t: number; a: number | null; b: number | null };
const GAP_MS = 60_000;

/** Builds chart points and breaks the line where telemetry was not collected. */
export function points(samples: Sample[], a: (s: Sample) => number | null | undefined, b?: (s: Sample) => number | null | undefined): Point[] {
  const out: Point[] = [];
  for (const s of samples) {
    const t = Date.parse(s.at), last = out.at(-1);
    if (last && t - last.t > GAP_MS) out.push({ t: last.t + 1, a: null, b: null });
    out.push({ t, a: a(s) ?? null, b: b?.(s) ?? null });
  }
  return out;
}
