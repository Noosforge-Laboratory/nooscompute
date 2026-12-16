import { useCallback, useEffect, useRef, useState } from "react";
import { api, listen, type Account, type Gpu, type Resources, type Runtime, type Sample, type SyncEvent } from "./api";
import { HostCharts } from "./charts";
import { Chat } from "./Chat";
import { Connect } from "./Connect";
import { Gpus } from "./Gpus";
import { Jobs } from "./Jobs";
import { Jupyter } from "./Jupyter";
import { Reminders, SwitchGpu } from "./SwitchGpu";
import { SystemMap } from "./SystemMap";
import { useTargets } from "./local";
import { ago, gib, num, uptime } from "./format";
import { Button, Card, Empty, Stat, Status } from "./ui";

const PAGES = ["Chat", "Jupyter", "GPUs", "Connect", "System Map", "Overview", "Google Accounts", "Colab Runtimes", "Training Jobs"] as const;
type Page = (typeof PAGES)[number];
const slug = (p: string) => p.toLowerCase().replaceAll(" ", "-");
const fromHash = () => PAGES.find((p) => slug(p) === location.hash.slice(1)) ?? "Chat";
type Data = { accounts: Account[]; runtimes: Runtime[]; gpus: Gpu[]; resources: Resources };
export type Act = (f: () => Promise<unknown>) => Promise<boolean>;

export function App() {
  const [page, setPage] = useState<Page>(fromHash);
  const [data, setData] = useState<Data>();
  const [log, setLog] = useState<SyncEvent[]>([]);
  const [error, setError] = useState<string>();
  const [up, setUp] = useState(true);
  const [jobTick, setJobTick] = useState(0);
  const [targets, reloadTargets] = useTargets(), [switching, setSwitching] = useState(false);

  const load = useCallback(async () => {
    try {
      const [accounts, runtimes, gpus, resources] = await Promise.all([
        api<Account[]>("/accounts"), api<Runtime[]>("/runtimes"), api<Gpu[]>("/gpus"), api<Resources>("/resources")]);
      setData({ accounts, runtimes, gpus, resources });
    } catch (e) { setError((e as Error).message); }
  }, []);

  useEffect(() => listen((e) => {
    if (e.type === "sync") setLog((l) => [e, ...l].slice(0, 100));
    else if (e.type === "changed") void load();
    else setJobTick((n) => n + 1);
  },
    (v) => { setUp(v); if (v) void load(); }), [load]);
  useEffect(() => void load(), [load]);
  useEffect(() => {
    const go = () => { setPage(fromHash()); setError(undefined); };
    addEventListener("hashchange", go);
    return () => removeEventListener("hashchange", go);
  }, []);
  const open = (p: Page) => { location.hash = slug(p); };

  const act: Act = async (f) => {
    setError(undefined);
    try { await f(); await load(); return true; } catch (e) { setError((e as Error).message); return false; }
  };
  const syncing = data?.accounts.some((a) => a.state === "syncing") ?? false;

  return (
    <div className="min-h-screen md:grid md:grid-cols-[220px_1fr]">
      <nav className="border-b border-line bg-surface p-4 md:border-r md:border-b-0">
        <div className="mb-4 text-lg font-bold">NoosCompute</div>
        <div className="flex flex-wrap gap-1 md:flex-col">
          {PAGES.map((p) => <button key={p} onClick={() => open(p)} aria-current={p === page ? "page" : undefined}
            className={`rounded-md px-3 py-2 text-left ${p === page ? "bg-page font-semibold" : "text-ink2 hover:text-ink"}`}>{p}</button>)}
        </div>
      </nav>
      <main className="min-w-0 space-y-4 p-4 md:p-6">
        <header className="flex flex-wrap items-center justify-between gap-3">
          <h1 className="text-xl font-semibold">{page}</h1>
          {(["Overview", "Google Accounts", "Colab Runtimes"] as Page[]).includes(page) && <Button primary disabled={syncing || !data?.accounts.length} onClick={() => act(() => api("/sync", "POST"))}>
            {syncing ? "SYNCING…" : "SYNC ALL COLAB"}
          </Button>}
        </header>
        {!up && <p role="alert" className="rounded-md border border-warn p-3">Controller connection lost. The values below may be out of date. Reconnecting…</p>}
        {error && <p role="alert" className="flex justify-between gap-3 rounded-md border border-bad p-3"><span>{error}</span><button aria-label="Dismiss" onClick={() => setError(undefined)}>×</button></p>}
        {targets && <Reminders data={targets} onSwitch={() => setSwitching(true)} />}
        {targets && switching && <SwitchGpu data={targets} act={act} reload={reloadTargets} close={() => setSwitching(false)} openConnect={() => { setSwitching(false); open("Connect"); }} />}
        {!data ? <Empty>Loading…</Empty> : <>
          {page === "Connect" && <Connect act={act} openChat={() => open("Chat")} />}
          {page === "Chat" && <Chat act={act} />}
          {page === "System Map" && <SystemMap targets={targets} runtimes={data.runtimes} gpus={data.gpus} tick={jobTick} />}
          {page === "Overview" && <Overview data={data} log={log} />}
          {page === "Google Accounts" && <Accounts data={data} act={act} />}
          {page === "Colab Runtimes" && <Runtimes data={data} act={act} />}
          {page === "Jupyter" && <Jupyter act={act} targets={targets} reload={reloadTargets} onSwitch={() => setSwitching(true)} />}
          {page === "GPUs" && <Gpus act={act} data={targets} reload={reloadTargets} openConnect={() => open("Connect")} openColab={() => open(data.accounts.length ? "Colab Runtimes" : "Google Accounts")} />}
          {page === "Training Jobs" && <Jobs tick={jobTick} act={act} />}
        </>}
      </main>
    </div>
  );
}

function Overview({ data: { resources: r, accounts, runtimes }, log }: { data: Data; log: SyncEvent[] }) {
  return <>
    <div className="grid grid-cols-2 gap-4 xl:grid-cols-4">
      <Stat label="Colab status" value={<Status value={r.status} />} />
      <Stat label="Google accounts" value={r.accounts} />
      <Stat label="Connected Colab runtimes" value={r.connected_runtimes} note={`${runtimes.filter((x) => x.state !== "expired").length} listed by Google`} />
      <Stat label="Connected Colab GPUs" value={r.connected_gpus} note={Object.entries(r.gpu_inventory).map(([n, c]) => `${c}× ${n}`).join(", ")} />
      <Stat label="Aggregate physical VRAM" value={r.connected_gpus ? gib(r.aggregate_physical_vram_mib) : "N/A"}
        note={r.gpus_without_vram_report ? `${r.gpus_without_vram_report} GPU(s) did not report a size` : "Sum of separate devices, not one memory space"} />
      <Stat label="Addressable per GPU" value={gib(r.min_gpu_vram_mib)} note="Smallest single device" />
    </div>
    <Card title="Sync activity">
      {!log.length ? <Empty>{accounts.length ? "Press SYNC ALL COLAB to check your runtimes." : "Add a Google account to begin."}</Empty> :
        <ul className="max-h-80 divide-y divide-line overflow-y-auto">{log.map((e, i) => <li key={log.length - i} className="flex gap-3 py-1.5">
          <time className="shrink-0 tabular-nums text-ink2">{new Date(e.at).toLocaleTimeString()}</time>
          <span className="w-36 shrink-0 truncate">{accounts.find((a) => a.id === e.account_id)?.label ?? "Removed account"}</span>
          <span className="min-w-0 break-words">{e.runtime_id && <b>{runtimes.find((x) => x.id === e.runtime_id)?.accelerator} · </b>}{e.step === "error" && "Failed: "}{e.message}</span></li>)}</ul>}
    </Card>
  </>;
}

function Login({ account, act, done }: { account?: Account; act: Act; done: () => void }) {
  const [label, setLabel] = useState(""), [own, setOwn] = useState(false), [code, setCode] = useState("");
  const [login, setLogin] = useState<{ login_id: string; auth_url: string }>(), [busy, setBusy] = useState(false);
  const run = async (f: () => Promise<void>) => { setBusy(true); const ok = await act(f); setBusy(false); return ok; };
  const field = "w-full rounded-md border border-line bg-page px-3 py-2";
  return (
    <Card title={account ? `Reconnect ${account.label}` : "Add a Google account"} aside={<Button onClick={done}>Cancel</Button>}>
      {!login ? <form className="max-w-lg space-y-3" onSubmit={(e) => { e.preventDefault(); void run(async () => setLogin(await api("/accounts/login/start", "POST", { label, own_account: own, account_id: account?.id }))); }}>
        {!account && <label className="block">Name (optional)<input className={field} value={label} onChange={(e) => setLabel(e.target.value)} placeholder="Personal" /></label>}
        <label className="flex gap-2"><input type="checkbox" checked={own} onChange={(e) => setOwn(e.target.checked)} />This is my own Google account. Colab's terms prohibit using someone else's.</label>
        <Button primary disabled={!own || busy}>{busy ? "Preparing…" : "Continue"}</Button>
      </form> : <form className="max-w-lg space-y-3" onSubmit={(e) => { e.preventDefault(); void run(async () => { await api("/accounts/login/finish", "POST", { login_id: login.login_id, code }); }).then((ok) => ok ? done() : setLogin(undefined)); }}>
        <p>1. <a className="font-medium underline" href={login.auth_url} target="_blank" rel="noreferrer">Sign in with Google</a>. The sign-in page names Google's Cloud SDK, because Google's own Colab CLI uses it.</p>
        <label className="block">2. Paste the authorization code Google shows you<input className={field} value={code} onChange={(e) => setCode(e.target.value)} autoComplete="off" /></label>
        <Button primary disabled={!code.trim() || busy}>{busy ? "Connecting…" : "Connect account"}</Button>
      </form>}
    </Card>
  );
}

function Accounts({ data: { accounts, runtimes }, act }: { data: Data; act: Act }) {
  const [login, setLogin] = useState<"new" | Account>(), [removing, setRemoving] = useState<string>();
  return <>
    {login ? <Login key={login === "new" ? "new" : login.id} account={login === "new" ? undefined : login} act={act} done={() => setLogin(undefined)} />
      : <Button onClick={() => setLogin("new")}>Add Google account</Button>}
    {!accounts.length && <Card><Empty>No accounts yet.</Empty></Card>}
    {accounts.map((a) => <Card key={a.id} title={a.label} aside={<Status value={a.state} />}>
      <p className="text-ink2">{a.email} · {runtimes.filter((r) => r.account_id === a.id && r.state !== "expired").length} runtime(s) · synced {ago(a.last_sync)} · paid units: {num(a.paid_units, "", 2)}</p>
      {a.is_compute && <p className="text-sm">Compute account: NoosCompute creates runtimes and runs Colab jobs only here.</p>}
      {a.error && <p className="text-sm">{a.error}</p>}
      <div className="mt-3 flex flex-wrap gap-2">
        <Button disabled={a.state === "syncing"} onClick={() => act(() => api(`/accounts/${a.id}/sync`, "POST"))}>Sync</Button>
        <Button onClick={() => setLogin(a)}>Reconnect</Button>
        {!a.is_compute && <Button onClick={() => act(() => api(`/accounts/${a.id}/compute`, "POST"))}>Use for compute</Button>}
        {removing === a.id ? <>
          <Button onClick={() => act(() => api(`/accounts/${a.id}`, "DELETE")).then(() => setRemoving(undefined))}>Confirm: delete saved sign-in and history</Button>
          <Button onClick={() => setRemoving(undefined)}>Keep</Button></> : <Button onClick={() => setRemoving(a.id)}>Remove</Button>}
      </div>
      {removing === a.id && <p className="mt-2 text-sm text-ink2">Runtimes that are still active keep running on Colab.</p>}
    </Card>)}
  </>;
}

function useSamples(id: string | undefined, tick: unknown) {
  const [samples, setSamples] = useState<Sample[]>([]);
  const current = useRef(id);
  useEffect(() => {
    if (current.current !== id) { current.current = id; setSamples([]); }
    if (id) api<Sample[]>(`/runtimes/${id}/samples?minutes=30`).then((s) => current.current === id && setSamples(s)).catch(() => {});
  }, [id, tick]); // Transient failures keep the old chart; App shows the connection banner.
  return samples;
}

function Runtimes({ data, act }: { data: Data; act: Act }) {
  const [selected, setSelected] = useState<string>(), [gpu, setGpu] = useState("T4"), [creating, setCreating] = useState(false);
  const [stopping, setStopping] = useState<string>();
  const [showEnded, setShowEnded] = useState(false);
  const compute = data.accounts.find((a) => a.is_compute);
  const rows = data.runtimes.filter((r) => showEnded || r.state !== "expired");
  const current = rows.find((r) => r.id === selected) ?? rows[0];
  const samples = useSamples(current?.id, data);
  const last = samples.at(-1);
  return <>
    {compute && <form className="flex flex-wrap items-center gap-2" onSubmit={async (e) => { e.preventDefault(); setCreating(true); await act(() => api("/runtimes", "POST", { gpu: gpu || null })); setCreating(false); }}>
      <label>New runtime on {compute.label}: <select className="rounded-md border border-line bg-surface px-2 py-1.5" value={gpu} onChange={(e) => setGpu(e.target.value)}>
        <option value="T4">T4 GPU</option><option value="L4">L4 GPU (paid)</option><option value="A100">A100 GPU (paid)</option><option value="">CPU only</option></select></label>
      <Button disabled={creating}>{creating ? "Requesting…" : "Create"}</Button>
    </form>}
    <Card title="Runtimes" aside={<label className="text-sm"><input type="checkbox" checked={showEnded} onChange={(e) => setShowEnded(e.target.checked)} /> Show ended</label>}>
      {!rows.length ? <Empty>No active runtimes. Create one, or sync to look again.</Empty> :
        <div className="overflow-x-auto"><table className="w-full"><thead className="text-left text-ink2"><tr><th>Hardware</th><th>Account</th><th>State</th><th>Last listed</th><th /></tr></thead>
          <tbody>{rows.map((r) => <tr key={r.id} className={`border-t border-line ${r.id === current?.id ? "bg-page" : ""}`}>
            <td className="py-2"><button className="font-medium underline" onClick={() => setSelected(r.id)}>{r.accelerator === "NONE" ? "CPU" : r.accelerator}</button></td>
            <td>{data.accounts.find((a) => a.id === r.account_id)?.label}</td>
            <td><Status value={r.state} />{r.error && <div className="text-xs text-ink2">{r.error}</div>}</td>
            <td>{ago(r.last_seen)}</td>
            <td className="space-x-2 text-right whitespace-nowrap">{r.state !== "expired" && <>
              <Button disabled={r.state === "connecting"} onClick={() => act(() => api(`/runtimes/${r.id}/connect`, "POST"))}>Reconnect</Button>
              {stopping === r.id ? <><Button onClick={() => act(() => api(`/runtimes/${r.id}`, "DELETE")).then(() => setStopping(undefined))}>Confirm: end and lose its files</Button><Button onClick={() => setStopping(undefined)}>Keep</Button></>
                : <Button onClick={() => setStopping(r.id)}>Stop</Button>}</>}</td>
          </tr>)}</tbody></table></div>}
    </Card>
    {current && <>
      <p className="text-ink2">{last ? `Sampled ${ago(last.at)} · ${last.cpu_cores} CPU cores · ${gib(last.ram_available_mib)} of ${gib(last.ram_total_mib)} RAM available · ${num(last.latency_ms, " ms")} latency · up ${uptime(last.uptime_s)}` : "No telemetry in the last 30 minutes."}</p>
      <HostCharts samples={samples} />
    </>}
  </>;
}
