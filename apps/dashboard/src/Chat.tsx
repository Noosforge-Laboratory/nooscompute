import { useCallback, useEffect, useRef, useState } from "react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { api, chat, type Message, type Models } from "./api";
import type { Act } from "./App";
import { KaggleSession } from "./Connect";
import { useLocal } from "./local";
import { splitReasoning } from "./reasoning";
import { Button, Empty } from "./ui";

type Conversation = { id: string; title: string; messages: Message[] };
const KEY = "noos-chats", OTHER = "other";
const gb = (bytes: number) => (bytes / 1e9).toFixed(1);
const load = (): Conversation[] => { try { return JSON.parse(localStorage.getItem(KEY) ?? "[]"); } catch { return []; } };
const fresh = (): Conversation => ({ id: crypto.randomUUID(), title: "New chat", messages: [] });

export function Chat({ act }: { act: Act }) {
  const { session, services, reload } = useLocal();
  const [all, setAll] = useState(load), [id, setId] = useState<string>(), [text, setText] = useState("");
  const [models, setModels] = useState<Models>(), [model, setModel] = useState(() => localStorage.getItem("noos-model") ?? ""), [other, setOther] = useState<string>();
  const [pending, setPending] = useState<{ model: string; history: Message[]; conversation: Conversation }>(), [busy, setBusy] = useState<string>(), [think, setThink] = useState(false);
  const [answer, setAnswer] = useState<{ id: string; message: Message }>(), [error, setError] = useState<string>();
  const stop = useRef<AbortController>(undefined), end = useRef<HTMLDivElement>(null), follow = useRef(true);
  const ollama = services?.ollama, ready = ollama?.state === "ready";
  const current = all.find((c) => c.id === id) ?? all[0];
  const shown = [...(current?.messages ?? []), ...(answer && answer.id === current?.id ? [splitReasoning(answer.message)] : [])];

  useEffect(() => { try { localStorage.setItem(KEY, JSON.stringify(all)); } catch { setError("The browser's storage is full. Delete old chats to keep new ones."); } }, [all]);
  const loadModels = useCallback(() => api<Models>("/chat/models").then(setModels).catch(() => {}), []);
  useEffect(() => { void loadModels(); const t = setInterval(loadModels, 1500); return () => clearInterval(t); }, [loadModels]);
  const installed = models?.models.map((m) => m.name) ?? [], picked = model || installed[0] || models?.suggested[0].name || "";
  const download = models?.downloads[picked], missing = !installed.includes(picked);
  const [confirming, setConfirming] = useState<string>();
  const label = (name: string) => { const m = models?.suggested.find((m) => m.name === name); return m ? `${m.label}${m.uncensored ? " uncensored" : ""}` : name; };
  const choose = (name: string) => { setModel(name); localStorage.setItem("noos-model", name); };
  // A message sent before its model was there goes out as soon as it is.
  useEffect(() => {
    if (!pending || !models) return;
    if (models.models.some((m) => m.name === pending.model)) { setPending(undefined); void send(pending.history, pending.conversation, pending.model); }
    else if (models.downloads[pending.model]?.state === "failed") setPending(undefined);
  }, [pending, models]); // eslint-disable-line -- send does not change what to wait for
  useEffect(() => { if (follow.current) end.current?.scrollIntoView({ block: "end" }); }, [shown.length, answer]);
  useEffect(() => () => stop.current?.abort(), []);

  const change = (id: string, f: (c: Conversation) => Conversation) => setAll((l) => l.map((c) => c.id === id ? f(c) : c));

  const add = async (name: string) => { setError(undefined); try { const { model } = await api<{ model: string }>("/chat/models", "POST", { model: name }); choose(model); await loadModels(); return model; } catch (e) { setError((e as Error).message); } };

  async function send(history: Message[], conversation: Conversation, use = picked) {
    setError(undefined); follow.current = true;
    const title = conversation.messages.length ? conversation.title : history[0].content.slice(0, 48);
    const next = { ...conversation, title, messages: history };
    setAll((l) => [next, ...l.filter((c) => c.id !== next.id)]); setId(next.id);
    if (!installed.includes(use)) {
      const model = await add(use);
      if (model) setPending({ model, history, conversation: next });
      return;
    }
    const control = stop.current = new AbortController();
    let message: Message = { role: "assistant", content: "" };
    setAnswer({ id: next.id, message });
    try {
      const { tokens, perSecond } = await chat({ model: use, think, messages: history.map(({ role, content }) => ({ role, content })) }, control.signal, (p) => {
        message = { ...message, content: message.content + (p.content ?? ""), thinking: (message.thinking ?? "") + (p.thinking ?? "") };
        setAnswer({ id: next.id, message });
      });
      message = { ...splitReasoning(message), note: [use, tokens && `${tokens} tokens`, perSecond && `${perSecond.toFixed(1)} tokens/s`].filter(Boolean).join(" · ") };
    } catch (e) {
      if (control.signal.aborted) message = { ...splitReasoning(message), note: "Stopped" };
      else { setError((e as Error).message); message = { ...splitReasoning(message), note: "Not finished" }; }
    }
    setAnswer(undefined);
    if (message.content || message.thinking) change(next.id, (c) => ({ ...c, messages: [...history, message] }));
  }
  const connected = ready || (session?.saved && session.checked?.ok !== false);
  const run = async (what: string, f: () => Promise<unknown>) => { setBusy(what); const ok = await act(f); await reload(); setBusy(undefined); return ok; };
  const submit = () => {
    const content = text.trim();
    if (!content || answer || pending || !picked || !connected) return;
    const c = current ?? fresh();
    setText(""); void send([...c.messages, { role: "user", content }], c);
  };
  const last = current?.messages.at(-1);

  return <>{session && !connected && <KaggleSession session={session} busy={busy} run={run} inUse={false} />}
  <div className="grid gap-4 lg:grid-cols-[220px_1fr]">
    <aside className="space-y-2">
      <Button className="w-full" onClick={() => { const c = current && !current.messages.length ? current : fresh(); setAll((l) => [c, ...l.filter((x) => x.id !== c.id)]); setId(c.id); }}>New chat</Button>
      <ul className="max-h-40 overflow-y-auto lg:max-h-[65vh]">{all.map((c) => <li key={c.id} className={`flex items-center rounded-md ${c.id === current?.id ? "bg-surface font-medium" : "text-ink2"}`}>
        <button className="min-w-0 flex-1 truncate px-2 py-1.5 text-left hover:text-ink" onClick={() => { follow.current = true; setId(c.id); }}>{c.title}</button>
        <button className="px-2 hover:text-ink" aria-label={`Delete chat: ${c.title}`} disabled={answer?.id === c.id} onClick={() => setAll((l) => l.filter((x) => x.id !== c.id))}>×</button></li>)}</ul>
      <p className="text-xs text-ink2">Chats are saved in this browser. Messages are sent to your Kaggle session.</p>
    </aside>
    <section className="flex h-[calc(100dvh-8rem)] min-h-96 min-w-0 flex-col rounded-lg border border-line bg-surface">
      <div className="flex-1 overflow-y-auto p-4" onScroll={(e) => { const b = e.currentTarget; follow.current = b.scrollHeight - b.scrollTop - b.clientHeight < 80; }}>
        {!shown.length && <Empty>{!connected ? "Connect a Kaggle session above to chat." : missing ? "Ask something. The model downloads to Kaggle first." : "Ask the model something."}</Empty>}
        <div className="mx-auto max-w-3xl space-y-5">{shown.map((m, i) => m.role === "user"
          ? <div key={i} className="ml-auto w-fit max-w-[85%] rounded-lg bg-page px-3 py-2 break-words whitespace-pre-wrap">{m.content}</div>
          : <div key={i}>
            {m.thinking && <details className="mb-2 text-sm text-ink2"><summary className="cursor-pointer">Reasoning</summary><div className="whitespace-pre-wrap">{m.thinking}</div></details>}
            <div className="prose"><Markdown remarkPlugins={[remarkGfm]} components={{ pre: Code, a: (p) => <a href={p.href} target="_blank" rel="noreferrer">{p.children}</a>, img: (p) => <span>[image: {p.alt}]</span> }}>{m.content}</Markdown></div>
            {m.note ? <p className="mt-1 text-xs text-ink2">{m.note}</p> : !m.content && <p className="text-ink2">{m.thinking ? "Thinking…" : "Waiting for the model. Loading it onto the GPUs can take a minute…"}</p>}
          </div>)}</div>
        <div ref={end} />
      </div>
      <div className="space-y-2 border-t border-line p-3">
        {error && <p role="alert">{error}</p>}
        {last?.role === "user" && !answer && !pending && !download && connected && <p className="flex items-center gap-2 text-sm">The last message has no answer. <Button onClick={() => send(current!.messages, current!)}>Send it again</Button></p>}
        {download && <div className="flex flex-wrap items-center gap-3" role="status">
          {download.state === "failed" ? <span className="min-w-0 flex-1">{download.error}</span> : <div className="min-w-0 flex-1">
            <div className="text-sm">{download.state === "waiting" ? `${ollama?.state === "ready" ? "Preparing the download" : "Starting Ollama on Kaggle"}…` : `Downloading ${picked} to Kaggle: ${gb(download.completed)} of ${gb(download.total)} GB`}{pending && " Your message is sent when it is ready."}</div>
            <div className="mt-1 h-2 rounded-full bg-line"><div className="h-2 rounded-full bg-accent" style={{ width: `${download.total ? 100 * download.completed / download.total : 0}%` }} /></div></div>}
          {download.state === "failed" && <Button onClick={() => last?.role === "user" ? send(current!.messages, current!) : add(picked)}>Try again</Button>}
          <Button onClick={() => { setPending(undefined); void api("/chat/models/cancel", "POST", { model: picked }).then(loadModels).catch((e) => setError(e.message)); }}>{download.state === "failed" ? "Dismiss" : "Cancel"}</Button></div>}
        {other !== undefined && <form className="flex flex-wrap gap-2" onSubmit={(e) => { e.preventDefault(); void add(other).then((m) => m && setOther(undefined)); }}>
          <input autoFocus aria-label="Model name" className="min-w-0 flex-1 rounded-md border border-line bg-page px-3 py-1.5" placeholder="Name from ollama.com, e.g. qwen3:8b" value={other} onChange={(e) => setOther(e.target.value)} spellCheck={false} required />
          <Button primary disabled={!connected}>Add</Button><Button type="button" onClick={() => setOther(undefined)}>Cancel</Button></form>}
        <form onSubmit={(e) => { e.preventDefault(); submit(); }}>
          <textarea aria-label="Message" rows={3} className="w-full resize-none rounded-md border border-line bg-page px-3 py-2" placeholder="Message (Enter to send, Shift+Enter for a new line)" value={text} onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => { if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) { e.preventDefault(); submit(); } }} />
          <div className="mt-2 flex flex-wrap items-center gap-3">
            <select aria-label="Model" className="max-w-full rounded-md border border-line bg-page px-2 py-1.5" value={picked} disabled={!!answer || !!pending} onChange={(e) => e.target.value === OTHER ? setOther("") : choose(e.target.value)}>
              {installed.length > 0 && <optgroup label="Ready">{installed.map((m) => <option key={m} value={m}>{label(m)}</option>)}</optgroup>}
              <optgroup label="Downloads on first use">{[...(missing && picked && !models?.suggested.some((m) => m.name === picked) ? [{ name: picked, gb: 0 }] : []), ...(models?.suggested.filter((m) => !installed.includes(m.name)) ?? [])].map((m) => <option key={m.name} value={m.name}>{label(m.name)}{m.gb ? ` · ${m.gb.toFixed(0)} GB` : ""}</option>)}</optgroup>
              <option value={OTHER}>Another model…</option></select>
            {!missing && <button type="button" className="text-sm text-ink2 underline hover:text-ink" disabled={!!answer} onClick={() => { if (confirming !== picked) return setConfirming(picked); setConfirming(undefined); void api("/chat/models/delete", "POST", { model: picked }).then(loadModels).catch((e) => setError(e.message)); }}>{confirming === picked ? "Really delete it from Kaggle?" : "Delete model"}</button>}
            <label className="flex items-center gap-1.5 text-sm"><input type="checkbox" checked={think} onChange={(e) => setThink(e.target.checked)} />Reason first (slower)</label>
            <span className="ml-auto">{answer ? <Button type="button" onClick={() => stop.current?.abort()}>Stop</Button> : <Button primary disabled={!connected || !picked || !!pending || !text.trim()}>Send</Button>}</span>
          </div>
        </form>
      </div>
    </section>
  </div></>;
}

function Code({ children }: { children?: React.ReactNode }) {
  const box = useRef<HTMLPreElement>(null), [copied, setCopied] = useState(false);
  return <div className="relative"><pre ref={box}>{children}</pre>
    <button className="absolute top-1.5 right-1.5 rounded border border-line bg-surface px-2 py-0.5 text-xs" onClick={() => navigator.clipboard.writeText(box.current?.innerText ?? "").then(() => { setCopied(true); setTimeout(() => setCopied(false), 1500); })}>{copied ? "Copied" : "Copy"}</button></div>;
}
