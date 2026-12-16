import { useEffect, useState } from "react";
import { api, type Notebook, type SaveMode, type Targets } from "./api";
import type { Act } from "./App";
import { ago, num } from "./format";
import { GpuArt } from "./GpuArt";
import { useLocal } from "./local";
import { hardware, usage } from "./SwitchGpu";
import { Button, Card, Copy, Empty, Field, Log, Status } from "./ui";

const MODES: [SaveMode, string][] = [["variables", "Cells, variables and models"], ["cells", "Only the list of cells"], ["off", "Off"]];

export function Jupyter({ act, targets, reload, onSwitch }: { act: Act; targets?: Targets; reload: () => Promise<void>; onSwitch: () => void }) {
  const { services, reload: reloadServices } = useLocal();
  const [folder, setFolder] = useState(() => localStorage.getItem("noos-folder") ?? "~/"), [busy, setBusy] = useState(false);
  const [others, setOthers] = useState<{ url: string; folder: string }[]>([]), [notebooks, setNotebooks] = useState<Notebook[]>([]);
  useEffect(() => {
    const load = () => { api<typeof others>("/jupyters").then(setOthers).catch(() => {}); api<Notebook[]>("/kernels").then(setNotebooks).catch(() => {}); };
    load();
    const t = setInterval(load, 3000);
    return () => clearInterval(t);
  }, []);
  if (!services || !targets) return <Empty>Loading…</Empty>;
  const { jupyter } = services, off = jupyter.state === "stopped" || jupyter.state === "failed";
  const run = async (f: () => Promise<unknown>) => { setBusy(true); await act(f); await Promise.all([reload(), reloadServices()]); setBusy(false); };
  const active = targets.targets.find((t) => t.id === targets.active);
  const address = jupyter.url && new URL(jupyter.url);

  return <>
    <Card title="Jupyter on this computer" aside={<Status value={jupyter.state} />}>
      {off ? <form className="max-w-xl space-y-3" onSubmit={(e) => { e.preventDefault(); localStorage.setItem("noos-folder", folder); void run(() => api("/services/jupyter/start", "POST", { folder })); }}>
        <p className="text-ink2">Notebooks stay on this computer. Cells run on the GPU chosen below.</p>
        <label className="block">Notebook folder<input className={Field} value={folder} onChange={(e) => setFolder(e.target.value)} spellCheck={false} required /></label>
        <Button primary disabled={busy}>Start Jupyter</Button>
      </form> : <div className="space-y-3">
        {address && <div className="grid gap-3 lg:grid-cols-3">
          <Copy label="Link for the browser (contains the token)" value={jupyter.url!} secret /><Copy label="Server URL for VS Code" value={address.origin} /><Copy label="Token" value={address.searchParams.get("token") ?? ""} secret /></div>}
        <div className="flex flex-wrap items-center gap-2">
          {jupyter.url && <a className="rounded-md bg-[#1b64be] px-3 py-1.5 text-sm font-medium text-white hover:bg-[#1757ac]" href={jupyter.url} target="_blank" rel="noreferrer">Open JupyterLab</a>}
          {jupyter.managed ? <Button disabled={busy || jupyter.state === "stopping"} onClick={() => run(() => api("/services/jupyter/stop", "POST"))}>{jupyter.state === "stopping" ? "Stopping…" : "Stop Jupyter"}</Button> : <span className="text-sm text-ink2">Started in a terminal. Stop it there with Ctrl+C.</span>}
        </div>
        <p className="text-sm text-ink2">In VS Code: Select Kernel &gt; Existing Jupyter Server. The token works like a password: whoever has it can run programs as you.</p>
      </div>}
      <Log service={jupyter} />
      {others.length > 0 && <div className="mt-4 border-t border-line pt-3"><b>Other Jupyters running here</b>
        <ul className="my-1">{others.map((o) => <li key={o.url}><a className="underline" href={o.url} target="_blank" rel="noreferrer">{o.url}</a> <span className="text-ink2">{o.folder}</span></li>)}</ul>
        <p className="text-sm text-ink2">They can use the same GPU: reload the page and choose the kernel "NoosCompute GPU".</p></div>}
    </Card>

    <Card title="GPU for notebooks" aside={<Button primary onClick={onSwitch}>Switch GPU</Button>}>
      {active ? <div className="flex flex-wrap items-center gap-4"><GpuArt name={active.gpus[0]?.name ?? "CPU"} /><div className="min-w-0 flex-1"><b>{active.label}</b> · {hardware(active)}<div className="text-sm text-ink2">{usage(active, targets)}</div>{active.note && <div>{active.note}</div>}</div><Status value={active.state} /></div>
        : <p>The chosen GPU is gone. Switch to another one.</p>}
    </Card>

    <Card title="Saved sessions">
      <div className="flex flex-wrap items-end gap-3">
        <label>Save after each cell<select className={Field} value={targets.save.mode} onChange={(e) => run(() => api("/targets/save-settings", "POST", { ...targets.save, mode: e.target.value }))}>{MODES.map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></label>
        <label>Size limit<select className={Field} value={targets.save.limit_mb} onChange={(e) => run(() => api("/targets/save-settings", "POST", { ...targets.save, limit_mb: +e.target.value }))}>{[[200, "200 MB"], [500, "500 MB"], [2000, "2 GB"]].map(([v, l]) => <option key={v} value={v}>{l}</option>)}</select></label>
      </div>
      <p className="mt-2 text-sm text-ink2">Saved on this computer. After a switch or a lost session, notebooks continue from the last finished cell. The next cell waits while a large save is copied, and a long training cell still needs its own checkpoints.</p>
      {!notebooks.length ? <Empty>No open notebook uses the "NoosCompute GPU" kernel.</Empty> : <ul className="mt-3 divide-y divide-line">{notebooks.map((n) => <li key={n.run} className="flex flex-wrap items-center gap-3 py-3">
        <div className="min-w-0 flex-1"><b className="break-all">{n.notebook.split("/").at(-1)}</b> <span className="text-ink2">{n.busy ? "running a cell" : n.connected ? "idle" : "not connected"}</span>
          <div className="text-sm text-ink2">{n.saved ? `Saved ${ago(n.saved.at)} after cell ${n.saved.cells}${n.saved.bytes != null ? ` · ${n.saved.variables} variables, ${num(n.saved.bytes / 2 ** 20, " MB", 1)}` : " · cells only"}` : "Not saved yet"}</div>
          {n.problem && <div role="alert">{n.problem}</div>}
          {!!n.saved?.skipped?.length && <details className="text-sm"><summary className="cursor-pointer">{n.saved.skipped.length} not saved</summary><ul className="pl-4">{n.saved.skipped.map(([name, why]) => <li key={name}><code>{name}</code>: {why}</li>)}</ul></details>}</div>
        <Button disabled={busy || n.busy || !n.connected} onClick={() => run(() => api(`/kernels/${n.run}/save`, "POST"))}>Save now</Button></li>)}</ul>}
    </Card>
  </>;
}
