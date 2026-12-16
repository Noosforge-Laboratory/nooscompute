import { expect, test } from "vitest";
import { splitReasoning } from "./reasoning";

const of = (content: string) => { const m = splitReasoning({ role: "assistant", content }); return [m.thinking, m.content]; };
test("reasoning is kept apart from the answer", () => {
  expect(of("<think>\nhmm\n</think>\n\nChào")).toEqual(["hmm", "Chào"]);
  expect(of("hmm\n</think>\nChào")).toEqual(["hmm", "Chào"]);
  expect(of("<think>still")).toEqual(["still", ""]);
  expect(of("Chào")).toEqual([undefined, "Chào"]);
});
