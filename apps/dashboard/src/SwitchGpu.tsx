import { useEffect, useRef, useState } from "react";
import { api, type Target, type Targets } from "./api";
import type { Act } from "./App";
import { gib, num } from "./format";
import { Button, Status } from "./ui";

export const SOURCE: Record<Target["kind"], string> = { kaggle: "Kaggle", colab: "Colab", local: "Local", ssh: "Rented" };
export const hardware = (t: Target) => t.gpus.length ? t.gpus.map((g) => `${g.name}${g.memory_total_mib ? ` ${gib(g.memory_total_mib)}` : ""}`).join(" + ") : t.kind === "local" ? `CPU only, ${t.cpu_cores ?? "?"} cores` : "No GPU seen yet";

/** What a session uses, in the unit its provider really counts. */
export function usage(t: Target, data: Targets): string {
  const time = t.session_hours == null ? "Session time N/A" : `Session ${num(t.session_hours, " h", 1)}${t.session_limit_hours ? ` of ${t.session_limit_hours} h` : ""}`;
  if (t.kind === "kaggle") return `${time} · ${data.quota?.gpu_hours_used == null ? "weekly GPU hours N/A" : `${num(data.quota.gpu_hours_used, "", 1)} of ${num(data.quota.gpu_hours_total, "", 0)} GPU hours used this week`}`;
  if (t.kind === "colab") return `${time} · at most 12 h, can end earlier · paid units: ${num(t.paid_units, "", 1)}`;
  if (t.kind === "ssh") return t.price ? `${num(t.price, "", 2)} per hour · about ${num(t.cost, "", 2)} so far (estimate from machine uptime)` : `${time} · no price entered`;
  const watts = t.gpus.map((g) => g.power_w).filter((w) => w != null);
  return watts.length ? `Power ${num(watts.reduce((a, b) => a + b, 0), " W")}` : "Free · power N/A";
}

export function Reminders({ data, onSwitch }: { data: Targets; onSwitch: () => void }) {
  const [hidden, setHidden] = useState<string[]>([]), [permission, setPermission] = useState(() => "Notification" in window ? Notification.permission : "denied");
  const all = data.targets.flatMap((t) => t.reminders.filter((r) => t.id === data.active || r.key.startsWith("budget")).map((r) => ({ ...r, t, id: `${t.id}/${r.key}` })));
  const ids = all.map((r) => r.id).join();
  useEffect(() => {
    if (permission !== "granted") return;
    for (const r of all) {
      const key = `noos-told/${r.id}`, last = Number(localStorage.getItem(key) ?? 0);
      if (Date.now() - last < 3 * 3600_000) continue;
      localStorage.setItem(key, String(Date.now()));
      new Notification(`NoosCompute: ${r.t.label}`, { body: r.text });
    }
  }, [ids, permission]); // eslint-disable-line -- ids stands for all
  return <>{all.filter((r) => !hidden.includes(r.id)).map((r) => <div key={r.id} role="alert" className={`flex flex-wrap items-center gap-3 rounded-md border p-3 ${r.urgent ? "border-bad" : "border-warn"}`}>
    <span className="min-w-0 flex-1"><b>{r.t.label}:</b> {r.text}</span>
    {r.t.id === data.active && <Button primary onClick={onSwitch}>Switch GPU</Button>}
    {permission === "default" && <Button onClick={() => Notification.requestPermission().then(setPermission)}>Also notify me outside this page</Button>}
    <button aria-label="Dismiss" className="px-1" onClick={() => setHidden((h) => [...h, r.id])}>×</button></div>)}</>;
}

export function SwitchGpu({ data, act, reload, close, openConnect }: { data: Targets; act: Act; reload: () => Promise<void>; close: () => void; openConnect: () => void }) {
  const box = useRef<HTMLDialogElement>(null), [busy, setBusy] = useState(false);
  useEffect(() => { box.current?.showModal(); }, []);
  const use = async (t: Target) => { setBusy(true); const ok = await act(() => api("/targets/active", "POST", { id: t.id })); await reload(); setBusy(false); if (ok) close(); };
  return <dialog ref={box} onClose={close} className="m-auto w-full max-w-xl rounded-lg border border-line bg-surface p-5 text-ink backdrop:bg-black/50">
    <h2 className="text-lg font-semibold">Switch GPU</h2>
    <p className="mt-1 mb-4 text-ink2">{data.save.mode === "variables" ? "Open notebooks save their variables, move, and continue from the last finished cell. A running cell finishes first."
      : "Automatic saving of variables is off, so variables do not move. Press Save now on the Jupyter page first if you need them."}</p>
    <ul className="space-y-2">{data.targets.map((t) => <li key={t.id} className={`flex flex-wrap items-center gap-3 rounded-md border p-3 ${t.id === data.active ? "border-accent" : "border-line"}`}>
      <div className="min-w-0 flex-1"><b>{t.label}</b> <span className="text-ink2">{hardware(t)}</span><div className="text-xs text-ink2">{t.id === data.active ? "In use. " : ""}{t.note ?? usage(t, data)}</div></div>
      {t.kind === "kaggle" && t.state !== "ready" ? <Button onClick={openConnect}>{t.state === "lost" ? "Paste a new link" : "Connect"}</Button>
        : t.id === data.active ? <Status value={t.state} /> : <Button disabled={!t.selectable || busy} onClick={() => use(t)}>Use</Button>}
    </li>)}</ul>
    <div className="mt-4 text-right"><Button onClick={() => box.current?.close()}>Close</Button></div>
  </dialog>;
}
