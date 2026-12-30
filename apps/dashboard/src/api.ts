export type Account = {
  id: string; label: string; email: string | null; is_compute: boolean; error: string | null;
  state: "connected" | "syncing" | "auth_required" | "error"; paid_units: number | null; last_sync: string | null;
};
export type Runtime = {
  id: string; account_id: string; provider: string; endpoint: string; accelerator: string; shape: string;
  state: "discovered" | "connecting" | "connected" | "degraded" | "expired"; error: string | null; last_seen: string;
};
export type Gpu = {
  index: number; uuid: string; name: string; runtime_id: string; account_id: string; cuda_version: string | null;
  memory_total_mib: number | null; memory_free_mib: number | null; memory_used_mib: number | null;
  utilization_pct: number | null; memory_utilization_pct: number | null; temperature_c: number | null;
  power_w: number | null; power_limit_w: number | null; compute_capability: string | null; sampled_at: string;
};
export type Sample = {
  runtime_id: string; at: string; latency_ms: number; gpus: Omit<Gpu, "runtime_id" | "account_id" | "sampled_at">[];
  cpu_cores: number; cpu_pct: number | null; ram_total_mib: number | null; ram_available_mib: number | null;
  net_rx_bytes_per_s: number | null; net_tx_bytes_per_s: number | null; uptime_s: number | null;
};
export type Resources = {
  accounts: number; connected_runtimes: number; connected_gpus: number; gpu_inventory: Record<string, number>;
  aggregate_physical_vram_mib: number; gpus_without_vram_report: number; min_gpu_vram_mib: number | null; status: string;
};
export type SyncEvent = { type: "sync"; account_id: string; runtime_id: string | null; step: string; message: string; at: string };

export type Job = {
  id: string; state: string; error: string | null; url: string | null; created_at: string; started_at: string | null; finished_at: string | null;
  spec: { name: string; provider: string; strategy: string; data_parallel: number; pipeline_parallel: number; mixed_precision: string; script: string; args: string[]; resume_from: string | null; machine?: string | null };
};
export type Recovery = {
  checkpoint: { step: number; bytes: number; saved_at: string; fallback: boolean } | null;
  blocked: string | null; accelerator: string | null; runtime_id: string | null;
  needs_runtime: boolean; resumed_job_id: string | null;
};
export type Metric = { step: number; loss: number; lr: number | null; step_time_s: number | null; samples_per_s: number | null };
export type GpuEvent = { at: number; gpus: { index: number; name: string; utilization_pct: number | null; memory_used_mib: number | null; memory_total_mib: number | null }[] };
export type Kaggle = { user: string; gpu_hours_used: number | null; gpu_hours_total: number | null };
type Event = SyncEvent | { type: "changed" } | { type: "job" | "job_event"; job_id: string };

const fromHash = new URLSearchParams(location.hash.slice(1)).get("token");
if (fromHash) {
  localStorage.setItem("noos-token", fromHash);
  history.replaceState(null, "", location.pathname);
}
const token = localStorage.getItem("noos-token") ?? "";

export async function api<T>(path: string, method = "GET", body?: unknown): Promise<T> {
  const r = await fetch(`/api/v1${path}`, {
    method,
    headers: { Authorization: `Bearer ${token}`, ...(body ? { "Content-Type": "application/json" } : {}) },
    body: body ? JSON.stringify(body) : undefined,
  });
  const data = await r.json().catch(() => null);
  if (!r.ok) throw new Error(data?.error?.message ?? `The controller answered HTTP ${r.status}.`);
  return data as T;
}

/** Calls onEvent for each event, and onUp with the connection state. Reconnects by itself. */
export function listen(onEvent: (e: Event) => void, onUp: (up: boolean) => void) {
  let socket: WebSocket, timer: number, closed = false;
  const open = () => {
    socket = new WebSocket(`ws://${location.host}/api/v1/events?token=${token}`);
    socket.onopen = () => onUp(true);
    socket.onmessage = (m) => onEvent(JSON.parse(m.data));
    socket.onclose = () => {
      if (closed) return;
      onUp(false);
      timer = window.setTimeout(open, 2000);
    };
  };
  open();
  return () => { closed = true; clearTimeout(timer); socket.close(); };
}

export type Session = { saved: boolean; checked: { ok: boolean; at: string; error?: string; gpus?: { name: string; used_mib: number; total_mib: number }[] } | null };
export type Service = { state: "starting" | "ready" | "stopping" | "stopped" | "failed"; managed: boolean; model: string | null; log: string[]; url: string | null };
export type Services = { ollama: Service & { via_kaggle: boolean }; jupyter: Service };
export type Message = { role: "user" | "assistant"; content: string; thinking?: string; note?: string };

/** Streams one answer. Aborting also stops the model. */
export async function chat(body: unknown, signal: AbortSignal, onPart: (part: { content?: string; thinking?: string }) => void) {
  const r = await fetch("/api/v1/chat", { method: "POST", signal, headers: { Authorization: `Bearer ${token}`, "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!r.ok) throw new Error((await r.json().catch(() => null))?.error?.message ?? `The controller answered HTTP ${r.status}.`);
  const reader = r.body!.pipeThrough(new TextDecoderStream()).getReader();
  for (let rest = ""; ;) {
    const { value, done } = await reader.read();
    if (done) throw new Error("The answer was cut off.");
    const lines = (rest + value).split("\n");
    rest = lines.pop()!;
    for (const line of lines.filter(Boolean)) {
      const e = JSON.parse(line);
      if (e.error) throw new Error(e.error);
      if (e.message) onPart(e.message);
      if (e.done) return { tokens: e.eval_count as number | undefined, perSecond: e.eval_duration ? (e.eval_count / e.eval_duration) * 1e9 : undefined };
    }
  }
}

export type TargetGpu = { index: number; name: string; memory_used_mib?: number | null; memory_total_mib?: number | null; utilization_pct?: number | null; temperature_c?: number | null; power_w?: number | null };
export type Reminder = { key: string; urgent: boolean; text: string };
export type Target = {
  id: string; kind: "kaggle" | "colab" | "local" | "ssh"; label: string; account: string | null; state: string; note: string | null; selectable: boolean;
  gpus: TargetGpu[]; other_gpus?: string[]; cpu_cores?: number; cpu_pct: number | null; live: boolean; sampled_at: string | null; fingerprints?: string[] | null; torch?: boolean;
  session_hours: number | null; session_limit_hours: number | null; price?: number | null; budget?: number | null; cost: number | null; paid_units?: number | null; reminders: Reminder[];
};
export type SaveMode = "off" | "cells" | "variables";
export type Targets = { active: string; save: { mode: SaveMode; limit_mb: number }; targets: Target[]; quota: Kaggle | null; watching: string | null };
export type Notebook = {
  run: string; notebook: string; busy: boolean; connected: boolean; target: string | null; problem?: string;
  saved?: { at: string; cells: number; bytes?: number; variables?: number; seconds?: number; skipped?: [string, string][] };
};

export type Download = { state: "waiting" | "downloading" | "failed"; completed: number; total: number; error: string | null };
export type Models = {
  known: boolean; models: { name: string; size: number | null }[]; downloads: Record<string, Download>;
  suggested: { name: string; label: string; gb: number; uncensored: boolean }[];
};
