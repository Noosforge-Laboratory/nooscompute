import { expect, test } from "vitest";
import type { Job, Metric } from "./api";
import { keys, rows, short, summary, toggle, type Run } from "./runs";

const run = (id: string, metrics: object[]) => ({ job: { id } as Job, metrics: metrics as Metric[] }) as Run;
const a = run("a", [{ type: "metric", at: 1, step: 10, loss: 2, lr: null }, { type: "metric", at: 2, step: 20, loss: 1, accuracy: 0.5 }, { type: "metric", at: 3, step: 30, loss: 1.5 }]);
const b = run("b", [{ type: "metric", at: 1, step: 20, loss: 3 }]);

test("offers every logged number, the loss first", () => {
  expect(keys([a, b])).toEqual(["loss", "accuracy"]);
});

test("runs line up by step without invented values", () => {
  expect(rows([a, b], "loss")).toEqual([{ step: 10, a: 2 }, { step: 20, a: 1, b: 3 }, { step: 30, a: 1.5 }]);
  expect(rows([b], "accuracy")).toEqual([{ step: 20, b: null }]);
});

test("summary", () => {
  expect(summary(a, "loss")).toEqual({ last: 1.5, low: 1, lowStep: 20, high: 2, highStep: 10 });
  expect(summary(b, "accuracy")).toBeNull();
});

test("a run keeps its colour when another one is removed", () => {
  let picked = toggle(toggle(toggle([null, null, null, null], "x"), "y"), "z");
  picked = toggle(picked, "x");
  expect(picked).toEqual([null, "y", "z", null]);
  expect(toggle(picked, "w")).toEqual(["w", "y", "z", null]);
  expect(toggle(["1", "2", "3", "4"], "5")).toEqual(["1", "2", "3", "4"]);
});

test("short numbers", () => {
  expect([0, 0.12345, 0.00001234, 1234567].map(short)).toEqual(["0", "0.1235", "1.23e-5", "1.23e+6"]);
});
