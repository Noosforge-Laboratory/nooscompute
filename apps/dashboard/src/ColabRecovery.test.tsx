import { renderToStaticMarkup } from "react-dom/server";
import { expect, test, vi } from "vitest";
import type { Recovery } from "./api";
import { RecoveryDetails } from "./ColabRecovery";

vi.mock("./api", () => ({ api: vi.fn() }));

function render(changes: Partial<Recovery>, failed = true) {
  const info: Recovery = {
    checkpoint: { step: 40, bytes: 1572864, saved_at: "2026-12-24T04:00:00Z", fallback: true },
    blocked: null, runtime_id: "runtime", accelerator: "T4", needs_runtime: false, resumed_job_id: null,
    ...changes,
  };
  return renderToStaticMarkup(<RecoveryDetails info={info} failed={failed} pending={false} select={vi.fn()} resume={vi.fn()} />);
}

test("a verified fallback shows the step, size, local save time and proposed device", () => {
  const panel = render({});
  for (const text of ["Step 40", "MiB", "2026-12-24T04:00:00Z", "last intact copy", "T4", "Resume Training"])
    expect(panel).toContain(text);
});

test("only a recoverable failed job offers resume", () => {
  const busy = render({ blocked: "Runtime busy", needs_runtime: true });
  const existing = render({ blocked: "Already resumed", resumed_job_id: "child" });
  const missing = render({ blocked: "Checkpoint missing", checkpoint: null });
  expect(busy).toContain("#colab-runtimes");
  expect(existing).toContain("View continuation");
  expect(missing).toContain("Checkpoint missing");
  for (const panel of [busy, existing, missing, render({}, false)]) expect(panel).not.toContain("Resume Training");
});
