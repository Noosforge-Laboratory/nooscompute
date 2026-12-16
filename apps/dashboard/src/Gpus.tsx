import { useEffect, useState } from "react";
import { api, type Sample, type Target, type Targets } from "./api";
import type { Act } from "./App";
import { Chart } from "./charts";
import { ago, gib, num, points } from "./format";
import { GpuArt } from "./GpuArt";
import { SOURCE, usage } from "./SwitchGpu";
import { Button, Card, Empty, Field, Meter, Status } from "./ui";

type Kind = Target["kind"];

export function Gpus({ act, data, reload, openConnect, openColab }: { act: Act; data?: Targets; reload: () => Promise<void>; openConnect: () => void; openColab: () => void }) {
  const [filter, setFilter] = useState<Kind | "all">("all"), [open, setOpen] = useState<string>(), [adding, setAdding] = useState(false), [busy, setBusy] = useState<string>();
  if (!data) return <Empty>Loading…</Empty>;
  const run = async (what: string, f: () => Promise<unknown>) => { setBusy(what); const ok = await act(f); await reload(); setBusy(undefined); return ok; };
  const shown = data.targets.filter((t) => filter === "all" || t.kind === filter);
  const charted = data.targets.find((t) => t.id === (open ?? data.active));
  return <>
    <div className="flex flex-wrap items-center gap-2">
      {(["all", "kaggle", "colab", "local", "ssh"] as const).map((k) => <button key={k} aria-pressed={filter === k} onClick={() => setFilter(k)}
        className={`rounded-full border px-3 py-1 text-sm ${filter === k ? "border-accent font-semibold" : "border-line text-ink2 hover:text-ink"}`}>{k === "all" ? "All" : SOURCE[k]}</button>)}
      <span className="ml-auto flex gap-2"><Button onClick={openColab}>Add Colab</Button><Button onClick={() => setAdding(true)}>Add rented machine</Button></span>
    </div>
    {adding && <AddMachine run={run} busy={!!busy} done={() => setAdding(false)} />}
    {!shown.length && <Card><Empty>{filter === "colab" ? "No Colab runtimes. Add your Google account, then create or sync a runtime." : "No machines here yet."}</Empty></Card>}
    <div className="grid gap-4 xl:grid-cols-2">{shown.map((t) => <Card key={t.id} title={<>{t.label} {t.id === data.active && <span className="ml-1 rounded-full border border-accent px-2 py-0.5 text-xs font-medium">In use</span>}</>} aside={<Status value={t.state} />}>
      <p className="mb-3 text-sm text-ink2">{[SOURCE[t.kind], t.account, t.sampled_at && (t.live ? "live" : `read ${ago(t.sampled_at)}`)].filter(Boolean).join(" · ")}</p>
      <div className="space-y-3">
        {t.gpus.map((g) => <div key={g.index} className="flex items-center gap-4"><GpuArt name={g.name} />
          <div className="min-w-0 flex-1"><div className="flex flex-wrap justify-between gap-x-3"><b>{g.name}</b><span className="text-sm">{g.memory_total_mib ? `${gib(g.memory_used_mib)} of ${gib(g.memory_total_mib)}` : "Memory N/A"}</span></div>
            <Meter label={`GPU ${g.index} memory used`} used={g.memory_used_mib ?? null} total={g.memory_total_mib ?? null} />
            {t.live && <div className="mt-1 text-sm text-ink2">GPU {num(g.utilization_pct, "%")} · {num(g.temperature_c, "°C")} · {num(g.power_w, " W")}</div>}</div></div>)}
        {t.kind === "local" && <>
          {t.other_gpus?.map((n) => <div key={n} className="flex items-center gap-4 opacity-70"><GpuArt name="GPU" /><div><b>{n}</b><div className="text-sm text-ink2">Cannot train: PyTorch here needs an NVIDIA GPU.</div></div></div>)}
          {!t.gpus.length && <div className="flex items-center gap-4"><GpuArt name="CPU" /><div><b>CPU, {t.cpu_cores ?? "?"} cores</b><div className="text-sm text-ink2">Works for small tests. Training is much slower than on a GPU.</div></div></div>}</>}
        {t.kind !== "local" && !t.gpus.length && <p className="text-ink2">{t.state === "not connected" ? "Connect a session to see its GPUs." : t.state === "ready" ? "This session has no GPU." : "GPUs are shown after a check."}</p>}
      </div>
      {t.note && <p className="mt-3">{t.note}</p>}
      {t.fingerprints && <div className="mt-3 space-y-2"><p>First connection. Compare with the fingerprint your provider shows. Continue only if one of them matches:</p>
        <ul className="font-mono text-xs break-all">{t.fingerprints.map((f) => <li key={f}>{f}</li>)}</ul></div>}
      <p className="mt-3 text-sm">{usage(t, data)}</p>
      <div className="mt-3 flex flex-wrap gap-2">
        {t.kind === "kaggle" && t.state !== "ready" ? <Button primary onClick={openConnect}>{t.state === "not connected" ? "Connect" : "Open Connect"}</Button>
          : t.state === "untrusted" ? <Button primary disabled={!!busy} onClick={() => run(t.id, () => api(`/targets/${t.id}/trust`, "POST"))}>{busy === t.id ? "Connecting…" : "It matches, connect"}</Button>
          : t.state === "needs setup" ? <Button primary disabled={!!busy} onClick={() => run(t.id, () => api(`/targets/${t.id}/install`, "POST"))}>{busy === t.id ? "Installing…" : "Install Jupyter on this machine (~/.nooscompute)"}</Button>
          : t.id !== data.active && <Button primary disabled={!t.selectable || !!busy} onClick={() => run(t.id, () => api("/targets/active", "POST", { id: t.id }))}>Use {t.gpus.length > 1 ? "these GPUs" : t.gpus.length ? "this GPU" : "this"}</Button>}
        {t.kind === "ssh" && t.state !== "untrusted" && <Button disabled={!!busy} onClick={() => run(t.id, () => api(`/targets/${t.id}/check`, "POST"))}>Check now</Button>}
        {(t.kind !== "colab" || t.selectable) && t.state !== "untrusted" && t.state !== "not connected" && <Button aria-pressed={charted?.id === t.id} onClick={() => setOpen(t.id)}>Charts</Button>}
        {t.kind === "ssh" && <Button disabled={!!busy} onClick={() => run(t.id, () => api(`/targets/${t.id}`, "DELETE"))}>Remove from list</Button>}
      </div>
    </Card>)}</div>
    {charted && <Charts key={charted.id} t={charted} data={data} resume={() => run("watch", () => api(`/targets/${charted.id}/watch`, "POST"))} />}
    <p className="text-sm text-ink2">Pictures are illustrations. Colab runs on one of your Google accounts; runtimes of the others are listed but cannot be chosen, because changing accounts to get around usage limits is against Colab's rules.</p>
  </>;
}

type Reading = Sample & { session_s?: number | null };

function Charts({ t, data, resume }: { t: Target; data: Targets; resume: () => void }) {
  const [samples, setSamples] = useState<Reading[]>([]), [minutes, setMinutes] = useState(30), [first, setFirst] = useState(0);
  useEffect(() => {
    let live = true;
    api<Reading[]>(`/targets/${t.id}/samples?minutes=${minutes}`).then((s) => live && setSamples(s)).catch(() => {});
    return () => { live = false; };
  }, [t.id, minutes, t.sampled_at]);
  const gpu = (s: Sample, i: number) => s.gpus.find((g) => g.index === i), two = t.gpus.length > first + 1;
  const names = t.gpus.length > 1 ? [`GPU ${first}`, ...(two ? [`GPU ${first + 1}`] : [])] : undefined;
  const pair = (f: (g: NonNullable<ReturnType<typeof gpu>>) => number | null) => {
    const read = (i: number) => (s: Sample) => { const g = gpu(s, i); return g ? f(g) : null; };
    return points(samples, read(first), two ? read(first + 1) : undefined);
  };
  const total = t.gpus[first]?.memory_total_mib, hours = (s: Sample) => { const v = (s as Reading).session_s; return v == null ? null : v / 3600; };
  const watched = t.id === data.active;
  return <section className="space-y-4">
    <div className="flex flex-wrap items-center gap-3"><h2 className="text-lg font-semibold">{t.label}</h2>
      <span className="text-sm text-ink2">{t.live ? "Live, every 5 to 10 seconds" : watched ? "Paused: watching stops 15 minutes after the last activity, so it never keeps an unused session alive." : "Only the GPU in use is watched live."}</span>
      {watched && !t.live && t.state !== "lost" && <Button onClick={resume}>Watch now</Button>}
      <select aria-label="Time range" className="ml-auto rounded-md border border-line bg-surface px-2 py-1.5" value={minutes} onChange={(e) => setMinutes(+e.target.value)}><option value={10}>10 minutes</option><option value={30}>30 minutes</option><option value={180}>3 hours</option><option value={720}>12 hours</option></select>
      {t.gpus.length > 2 && <select aria-label="GPUs" className="rounded-md border border-line bg-surface px-2 py-1.5" value={first} onChange={(e) => setFirst(+e.target.value)}>{t.gpus.filter((_, i) => i % 2 === 0).map((g) => <option key={g.index} value={g.index}>GPU {g.index}{g.index + 1 < t.gpus.length && ` and ${g.index + 1}`}</option>)}</select>}
    </div>
    <div className="grid gap-4 lg:grid-cols-2">
      {t.gpus.length ? <>
        <Chart title="GPU utilization" unit="%" max={100} names={names} data={pair((g) => g.utilization_pct)} />
        <Chart title="GPU memory used" unit=" GiB" digits={1} names={names} max={total ? Math.ceil(total / 1024) : undefined} data={pair((g) => g.memory_used_mib == null ? null : g.memory_used_mib / 1024)} />
        <Chart title="Temperature" unit="°C" names={names} data={pair((g) => g.temperature_c)} />
      </> : <Chart title="CPU utilization" unit="%" max={100} data={points(samples, (s) => s.cpu_pct)} />}
      {t.kind === "ssh" && t.price ? <Chart title="Cost so far (estimate)" unit="" digits={2} data={points(samples, (s) => { const h = hours(s); return h == null ? null : h * t.price!; })} />
        : t.kind === "local" ? t.gpus.length > 0 && <Chart title="Power" unit=" W" names={names} data={pair((g) => g.power_w)} />
        : <Chart title={t.kind === "kaggle" ? "Session time (Kaggle ends it at 12 h)" : "Session time"} unit=" h" digits={1} data={points(samples, hours)} />}
    </div>
  </section>;
}

function AddMachine({ run, busy, done }: { run: (what: string, f: () => Promise<unknown>) => Promise<boolean>; busy: boolean; done: () => void }) {
  const [f, setF] = useState({ label: "", host: "", port: "22", user: "root", key: "", price: "", budget: "" });
  const field = (k: keyof typeof f, label: string, extra: React.InputHTMLAttributes<HTMLInputElement> = {}) => <label className="block">{label}<input className={Field} value={f[k]} onChange={(e) => setF({ ...f, [k]: e.target.value })} spellCheck={false} {...extra} /></label>;
  const money = { type: "number", min: 0, step: "any", placeholder: "Optional" };
  return <Card title="Add a rented machine" aside={<Button onClick={done}>Cancel</Button>}>
    <form className="max-w-3xl space-y-3" onSubmit={(e) => { e.preventDefault(); void run("add", () => api("/targets/ssh", "POST", { label: f.label, host: f.host, port: +f.port, user: f.user, key: f.key || null, price: f.price ? +f.price : null, budget: f.budget ? +f.budget : null })).then((ok) => ok && done()); }}>
      <p className="text-ink2">Works with RunPod, Vast.ai, Lambda or any Linux machine with SSH and Python. Start and stop the machine at its provider; NoosCompute cannot stop the billing.</p>
      <div className="grid gap-3 md:grid-cols-3">
        {field("label", "Name", { placeholder: "My RTX 4090" })}{field("host", "Address", { required: true, placeholder: "203.0.113.5" })}{field("port", "SSH port", { type: "number", min: 1, max: 65535, required: true })}
        {field("user", "User", { required: true })}{field("key", "Private key file on this computer", { placeholder: "~/.ssh/id_ed25519" })}<span />
        {field("price", "Price per hour", money)}{field("budget", "Remind me at this cost", money)}
      </div>
      <Button primary disabled={busy}>{busy ? "Contacting…" : "Continue"}</Button>
      <p className="text-sm text-ink2">Only key sign-in works. A key with a passphrase must be loaded in ssh-agent.</p>
    </form></Card>;
}
