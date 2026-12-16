import { useEffect, useRef, useState } from "react";
import { api, type Kaggle, type Service, type Session } from "./api";
import type { Act } from "./App";
import { ago, gib, num } from "./format";
import { useLocal } from "./local";
import { Button, Card, Copy, Empty, Field, Log, Meter, Status } from "./ui";

export function Connect({ act, openChat }: { act: Act; openChat: () => void }) {
  const { session, services, reload } = useLocal();
  const [context, setContext] = useState(8192);
  const [busy, setBusy] = useState<string>();
  const run = async (what: string, f: () => Promise<unknown>) => { setBusy(what); const ok = await act(f); await reload(); setBusy(undefined); return ok; };
  if (!session || !services) return <Empty>Loading…</Empty>;
  const { ollama } = services;
  const off = (s: Service) => s.state === "stopped" || s.state === "failed";

  return <>
    <KaggleSession session={session} busy={busy} run={run} inUse={ollama.managed} />
      <Card title="Ollama" aside={<Status value={ollama.state} />}>
        <p className="mb-3 text-ink2">The model runs on Kaggle's GPUs. The Chat page starts it by itself and adds models. Programs on this computer use it like a local Ollama.</p>
        {off(ollama) ? <form className="space-y-3" onSubmit={(e) => { e.preventDefault(); void run("ollama", () => api("/services/ollama/start", "POST", { context })); }}>
          <label className="block max-w-40">Context<select className={Field} value={context} onChange={(e) => setContext(+e.target.value)}>{[4096, 8192, 16384, 32768].map((n) => <option key={n} value={n}>{n / 1024}K tokens</option>)}</select></label>
          <Button primary disabled={!session.saved || !!busy}>Start Ollama</Button>
          {!session.saved && <span className="ml-3 text-sm text-ink2">Connect a Kaggle session first.</span>}
        </form> : <div className="space-y-3">
          {ollama.model && <p>Model: <b>{ollama.model}</b></p>}
          {ollama.state === "ready" && <><Copy label="Ollama API" value={ollama.url!} /><Copy label="OpenAI-compatible API (any key)" value={`${ollama.url}/v1`} /></>}
          <div className="flex flex-wrap items-center gap-2">
            {ollama.state === "ready" && <Button primary onClick={openChat}>Open chat</Button>}
            {ollama.managed ? <Button disabled={!!busy || ollama.state === "stopping"} onClick={() => run("ollama", () => api("/services/ollama/stop", "POST"))}>{ollama.state === "stopping" ? "Stopping…" : "Stop and free the GPUs"}</Button>
              : <span className="text-sm text-ink2">Started in a terminal{ollama.via_kaggle ? " with noos-ollama" : ""}. Stop it there with Ctrl+C.</span>}
          </div>
        </div>}
        <Log service={ollama} />
      </Card>
  </>;
}

export function KaggleSession({ session, busy, run, inUse }: { session: Session; busy?: string; run: (what: string, f: () => Promise<unknown>) => Promise<boolean>; inUse: boolean }) {
  const [url, setUrl] = useState(""), [changing, setChanging] = useState(false), [quota, setQuota] = useState<Kaggle>();
  const asked = useRef(false);
  const { saved, checked } = session;
  useEffect(() => { api<Kaggle>("/providers/kaggle").then(setQuota).catch(() => {}); }, []);
  useEffect(() => {
    if (saved && !checked && !asked.current) { asked.current = true; void run("check", () => api("/session/check", "POST")); }
  }, [saved, checked]); // eslint-disable-line -- once per visit
  const ended = saved && checked?.ok === false, noGpu = checked?.ok && !checked.gpus?.length;
  const form = !saved || changing || ended || noGpu;
  return (
    <Card title="Kaggle session" aside={<Status value={busy === "check" || busy === "session" ? "connecting" : !saved ? "not connected" : checked?.ok ? "connected" : checked ? "error" : "not checked"} />}>
      {checked?.error && <p role="alert" className="mb-3">{checked.error} {saved && "If the session has ended, start one on Kaggle and paste its new link."}</p>}
      {checked?.ok && <>
        {checked.gpus?.length ? <div className="grid gap-4 md:grid-cols-2">{checked.gpus.map((g, i) => <div key={i}>
          <div className="mb-1 flex justify-between gap-3"><b>GPU {i} · {g.name}</b><span>{gib(g.used_mib)} of {gib(g.total_mib)} used</span></div>
          <Meter label={`GPU ${i} memory used`} used={g.used_mib} total={g.total_mib} /></div>)}</div>
          : <p role="alert">This session has no GPU. On Kaggle choose Settings &gt; Accelerator &gt; GPU T4 x2, then paste the new link.</p>}
      </>}
      {form && <form className="mt-3 max-w-2xl space-y-3" onSubmit={(e) => { e.preventDefault(); void run("session", () => api("/session", "POST", { url })).then((ok) => { if (ok) { setUrl(""); setChanging(false); } }); }}>
        <ol className="list-decimal space-y-1 pl-5">
          <li>Open a notebook on <a className="underline" href="https://www.kaggle.com/code" target="_blank" rel="noreferrer">Kaggle</a>. Turn on GPU T4 x2 and Internet, then start the session.</li>
          <li>Choose Run &gt; Kaggle Jupyter Server and copy the "VSCode Compatible URL".</li>
        </ol>
        <label className="block">Kaggle link (works like a password, kept only on this computer)
          <input className={Field} type="password" value={url} onChange={(e) => setUrl(e.target.value)} autoComplete="off" required /></label>
        <Button primary disabled={!url.trim() || !!busy}>{busy === "session" ? "Connecting…" : "Connect"}</Button>
        {changing && <Button type="button" className="ml-2" onClick={() => setChanging(false)}>Cancel</Button>}
        {inUse && <p className="text-sm text-ink2">Ollama keeps using the earlier session until you stop and start it.</p>}
      </form>}
      <div className="mt-3 flex flex-wrap items-center gap-2">
        {saved && <Button disabled={!!busy} onClick={() => run("check", () => api("/session/check", "POST"))}>{busy === "check" ? "Checking…" : "Check now"}</Button>}
        {saved && !form && <Button onClick={() => setChanging(true)}>Use another link</Button>}
        {saved && <Button disabled={!!busy} onClick={() => run("forget", () => api("/session", "DELETE"))}>Forget link</Button>}
        <span className="text-sm text-ink2">{checked && `Checked ${ago(checked.at)}. `}{quota?.gpu_hours_used != null && `GPU hours used this week: ${num(quota.gpu_hours_used, "", 1)} of ${num(quota.gpu_hours_total, "", 0)}. `}Hours count until you stop the session on Kaggle.</span>
      </div>
    </Card>
  );
}

