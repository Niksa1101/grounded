import { describe, expect, it } from "vitest";

import type { MetricsSummary } from "./api";
import { fakeMetrics } from "./metrics-dev-fixtures";
import { isMetricsSummary } from "./metrics-shape";

function summary(name: "full" | "empty" = "full"): MetricsSummary {
  const result = fakeMetrics(name, "7d")!;
  if (!result.ok) throw new Error("fixture");
  return structuredClone(result.data);
}

/** Every object inside `value` (itself included), with the path that leads to it. */
function objects(value: unknown, path: string[] = []): [string[], Record<string, unknown>][] {
  if (typeof value !== "object" || value === null) return [];
  const own: [string[], Record<string, unknown>][] = Array.isArray(value)
    ? []
    : [[path, value as Record<string, unknown>]];
  return [...own, ...Object.entries(value).flatMap(([key, child]) => objects(child, [...path, key]))];
}

describe("isMetricsSummary", () => {
  it("accepts both fixtures, nulls where the schema allows them included", () => {
    expect(isMetricsSummary(summary("full"))).toBe(true);
    expect(isMetricsSummary(summary("empty"))).toBe(true);
  });

  it("rejects other JSON", () => {
    expect(isMetricsSummary(null)).toBe(false);
    expect(isMetricsSummary([])).toBe(false);
    expect(isMetricsSummary({ error: { code: "internal_error" } })).toBe(false);
    expect(isMetricsSummary({ ...summary(), window: "2d" })).toBe(false);
    expect(isMetricsSummary({ ...summary(), generated_at: 0 })).toBe(false);
  });

  it("rejects a summary that lacks any one field, at any depth", () => {
    const targets = objects(summary()).flatMap(([path, object]) =>
      // `metrics` is a free map (the suite decides its keys): none of them is required.
      path.at(-1) === "metrics" ? [] : Object.keys(object).map((key) => [...path, key]),
    );
    // Nested ones are among them: a count, a latency stage, a day's and an eval run's field.
    expect(targets.map((path) => path.join("."))).toEqual(
      expect.arrayContaining([
        "requests.rejected",
        "latency_ms.rerank.p95",
        "daily.6.shadow_usd",
        "evals.1.report_url",
      ]),
    );
    const accepted = targets.filter((path) => {
      const body = summary();
      let parent = body as unknown as Record<string, unknown>;
      for (const key of path.slice(0, -1)) parent = parent[key] as Record<string, unknown>;
      delete parent[path.at(-1)!];
      return isMetricsSummary(body);
    });
    expect(accepted).toEqual([]);
  });

  it("rejects a wrong container: null or a list where an object or a list belongs", () => {
    expect(isMetricsSummary({ ...summary(), requests: null })).toBe(false);
    expect(isMetricsSummary({ ...summary(), rates: [] })).toBe(false);
    expect(isMetricsSummary({ ...summary(), daily: {} })).toBe(false);
    expect(isMetricsSummary({ ...summary(), daily: [null] })).toBe(false);
  });

  it("accepts a newer backend's extra fields and an eval run without any metric", () => {
    const body = summary();
    body.evals[0].metrics = {};
    const newer = { ...body, added_later: 1, requests: { ...body.requests, added_later: 2 } };
    expect(isMetricsSummary(newer)).toBe(true);
  });
});
