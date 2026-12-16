import { useState, type ButtonHTMLAttributes, type ReactNode } from "react";
import type { Service } from "./api";

export const Field = "w-full rounded-md border border-line bg-page px-3 py-2";

export const Card = ({ title, aside, children }: { title?: ReactNode; aside?: ReactNode; children: ReactNode }) => (
  <section className="rounded-lg border border-line bg-surface p-4">
    {(title || aside) && <header className="mb-3 flex flex-wrap items-center justify-between gap-2"><h2 className="font-semibold">{title}</h2>{aside}</header>}
    {children}
  </section>
);

export const Button = ({ primary, className = "", ...p }: ButtonHTMLAttributes<HTMLButtonElement> & { primary?: boolean }) => (
  <button {...p} className={`rounded-md border px-3 py-1.5 text-sm font-medium disabled:opacity-50 ${primary ? "border-transparent bg-[#1b64be] text-white hover:bg-[#1757ac]" : "border-line hover:bg-page"} ${className}`} />
);

const TONES: Record<string, [string, string]> = {
  connected: ["✓", "bg-good"], ready: ["✓", "bg-good"], syncing: ["↻", "bg-accent"], connecting: ["↻", "bg-accent"],
  starting: ["↻", "bg-accent"], stopping: ["↻", "bg-accent"],
  succeeded: ["✓", "bg-good"], running: ["↻", "bg-accent"], collecting: ["↻", "bg-accent"], submitting: ["↻", "bg-accent"], failed: ["×", "bg-bad"],
  lost: ["×", "bg-bad"], untrusted: ["!", "bg-warn"], "needs setup": ["!", "bg-warn"],
  degraded: ["!", "bg-warn"], auth_required: ["!", "bg-warn"], error: ["×", "bg-bad"],
};
export const Status = ({ value }: { value: string }) => {
  const [icon, color] = TONES[value.toLowerCase()] ?? ["–", "bg-ink2"];
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-sm">
      <span aria-hidden className={`grid size-4 place-items-center rounded-full text-[10px] font-bold text-black ${color}`}>{icon}</span>
      {value.replaceAll("_", " ").replace(/^./, (c) => c.toUpperCase())}
    </span>
  );
};

export const Stat = ({ label, value, note }: { label: string; value: ReactNode; note?: ReactNode }) => (
  <div className="rounded-lg border border-line bg-surface p-4">
    <div className="text-ink2">{label}</div>
    <div className="text-2xl font-semibold">{value}</div>
    {note && <div className="text-xs text-ink2">{note}</div>}
  </div>
);

export const Meter = ({ label, used, total }: { label: string; used: number | null; total: number | null }) => (
  <div role="meter" aria-label={label} aria-valuemin={0} aria-valuemax={total ?? undefined} aria-valuenow={used ?? undefined} className="h-2 overflow-hidden rounded bg-line">
    {used != null && total ? <div className="h-full rounded bg-accent" style={{ width: `${(100 * used) / total}%` }} /> : null}
  </div>
);

export const Empty = ({ children }: { children: ReactNode }) => <p className="py-6 text-center text-ink2">{children}</p>;

export function Copy({ label, value, secret }: { label: string; value: string; secret?: boolean }) {
  const [copied, setCopied] = useState(false);
  return <label className="block">{label}<span className="flex gap-2">
    <input readOnly className={Field} type={secret ? "password" : "text"} value={value} onFocus={(e) => e.target.select()} />
    <Button type="button" onClick={() => navigator.clipboard.writeText(value).then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500); })}>{copied ? "Copied" : "Copy"}</Button>
  </span></label>;
}

export const Log = ({ service: { log, state } }: { service: Service }) => log.length ? (
  <details className="mt-3" open={state === "starting" || state === "failed"}><summary className="cursor-pointer text-sm text-ink2">Messages</summary>
    <pre className="mt-2 max-h-56 overflow-auto rounded-md bg-page p-3 text-xs whitespace-pre-wrap">{log.join("\n")}</pre></details>) : null;
