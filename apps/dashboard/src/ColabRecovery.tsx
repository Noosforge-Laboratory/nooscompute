import { useEffect, useState } from "react";
import { api, type Job, type Recovery } from "./api";
import type { Act } from "./App";
import { Button, Card } from "./ui";

function size(bytes: number) {
  const units = ["B", "KiB", "MiB", "GiB", "TiB"];
  let i = 0;
  while (bytes >= 1024 && i < units.length - 1) { bytes /= 1024; i++; }
  return `${bytes.toLocaleString(undefined, { maximumFractionDigits: 1 })} ${units[i]}`;
}

type Props = { job: Job; act: Act; select: (id: string) => void; onStarted: (job: Job) => void };

export function ColabRecovery({ job, act, select, onStarted }: Props) {
  const [info, setInfo] = useState<Recovery>();
  const [error, setError] = useState<string>();
  const [reload, setReload] = useState(0);
  const [pending, setPending] = useState(false);
  const failed = job.state === "failed";
  const path = `/jobs/${job.id}`;

  useEffect(() => {
    let stale = false;
    let timer: number;
    async function load() {
      try {
        const data = await api<Recovery>(path + "/recovery");
        if (!stale) { setInfo(data); setError(undefined); }
      } catch (e) {
        if (!stale) { setInfo(undefined); setError((e as Error).message); }
      }
      // Checkpoint downloads can finish well after the training event arrives.
      // Only poll lightweight metadata. Failed jobs require a full integrity check.
      if (!stale && !failed) timer = window.setTimeout(load, 15000);
    }
    void load();
    return () => { stale = true; clearTimeout(timer); };
  }, [path, failed, reload]);

  function refresh() {
    setInfo(undefined);
    setError(undefined);
    setReload((v) => v + 1);
  }

  async function resume() {
    if (pending || !info?.runtime_id) return;
    setPending(true);
    const ok = await act(async () => onStarted(await api<Job>(path + "/resume?runtime_id=" + info.runtime_id, "POST")));
    if (!ok) refresh();
    setPending(false);
  }

  return <Card title={failed ? "Colab recovery" : "Local checkpoint"} aside={
    <Button disabled={pending || (!info && !error)} onClick={refresh}>Refresh</Button>
  }>
    {error ? <p role="alert">{error}</p> : !info ? <p role="status">Checking local checkpoints…</p> :
      <RecoveryDetails info={info} failed={failed} pending={pending} select={select} resume={resume} />}
  </Card>;
}

export function RecoveryDetails({ info, failed, pending, select, resume }: {
  info: Recovery; failed: boolean; pending: boolean; select: Props["select"]; resume: () => void;
}) {
  const [confirm, setConfirm] = useState(false);
  const { checkpoint, blocked, resumed_job_id: child, accelerator } = info;
  const device = accelerator === "NONE" ? "CPU" : accelerator;
  return <div className="flex flex-wrap items-center justify-between gap-3">
    <div className="min-w-0 space-y-1">
      {checkpoint && <p className="flex flex-wrap items-baseline gap-x-3 tabular-nums">
        <strong>Step {checkpoint.step.toLocaleString()}</strong>
        <span className="text-ink2">{size(checkpoint.bytes)}</span>
        <span className="text-ink2">Saved locally <time dateTime={checkpoint.saved_at}>{new Date(checkpoint.saved_at).toLocaleString()}</time></span>
      </p>}
      {!failed && !checkpoint && <p>Waiting for the first checkpoint to reach this computer.</p>}
      {failed && checkpoint?.fallback && <p>A newer checkpoint failed verification. This is the last intact copy.</p>}
      {failed && blocked && <p>{blocked}</p>}
      {failed && !blocked && checkpoint && <p className="text-ink2">
        {confirm ? `Start a new job on Colab (${device}) with the original script, files and settings?` :
          `Ready to continue on Colab (${device}). The original job stays in your history.`}
      </p>}
    </div>
    {failed && (child ? <Button onClick={() => select(child)}>View continuation</Button> :
      info.needs_runtime ? <a className="underline" href="#colab-runtimes">Colab Runtimes</a> :
      !blocked && checkpoint && <div className="flex flex-wrap gap-2">
        {confirm && <Button disabled={pending} onClick={() => setConfirm(false)}>Cancel</Button>}
        <Button primary disabled={pending} onClick={confirm ? resume : () => setConfirm(true)}>
          {pending ? "Starting…" : confirm ? "Confirm resume" : "Resume Training"}
        </Button>
      </div>)}
  </div>;
}
