import { expect, test } from "vitest";
import type { Sample } from "./api";
import { ago, gib, num, points } from "./format";

const sample = (at: string, cpu: number | null) => ({ at, cpu_pct: cpu }) as Sample;

test("missing readings are never shown as zero", () => {
  expect(num(null, "%")).toBe("N/A");
  expect(num(0, "%")).toBe("0%");
  expect(gib(undefined)).toBe("N/A");
  expect(gib(15360)).toBe("15.0 GiB");
});

test("a telemetry gap breaks the line", () => {
  const p = points([sample("2026-01-01T00:00:00Z", 1), sample("2026-01-01T00:00:10Z", 2), sample("2026-01-01T00:10:00Z", 3)], (s) => s.cpu_pct);
  expect(p.map((x) => x.a)).toEqual([1, 2, null, 3]);
});

test("ago", () => {
  expect(ago(null)).toBe("never");
  expect(ago("2026-01-01T00:00:00Z", Date.parse("2026-01-01T02:00:00Z"))).toBe("2h ago");
});
