import type { Message } from "./api";

/** Some models write their reasoning into the answer, ending with </think>, with or without the opening tag. */
export function splitReasoning(m: Message): Message {
  const end = m.content.indexOf("</think>"), open = /^\s*<think>/.test(m.content);
  if (end < 0 && !open) return m;
  const thought = (end < 0 ? m.content : m.content.slice(0, end)).replace(/^\s*<think>/, "").trim();
  return { ...m, thinking: ((m.thinking ?? "") + thought) || undefined, content: end < 0 ? "" : m.content.slice(end + 8).trimStart() };
}
