// Whether a backend answer has every field the committed OpenAPI schema requires (Tech §19, R.33).
// One merge deploys both Vercel projects, so a new frontend can meet an older backend: during
// `next build` too, where there is no previous page to keep, and a missing field would throw
// while rendering and fail the build. Such a body counts as "no answer" instead.
//
// A module of its own, not part of lib/metrics.ts: a client component imports that one, and the
// whole schema file must stay out of the browser bundle.
import "server-only";

import type { MetricsSummary } from "./api";
import { isWindow } from "./metrics";
import openapi from "./openapi.json";

/** The part of a JSON schema the walk reads. Anything else (a leaf's type) accepts any value. */
interface Schema {
  $ref?: string;
  anyOf?: Schema[];
  type?: string;
  items?: Schema;
  properties?: Record<string, Schema>;
  required?: string[];
}

const SCHEMAS = openapi.components.schemas as unknown as Record<string, Schema>;

/**
 * True when every required field is there, at every depth. Presence only: the types and enums of
 * leaf values are the backend's job (Pydantic). Extra fields are allowed, so a backend that is
 * ahead of the frontend is accepted.
 */
function hasRequiredFields(value: unknown, schema: Schema): boolean {
  if (schema.$ref) {
    return hasRequiredFields(value, SCHEMAS[schema.$ref.slice(schema.$ref.lastIndexOf("/") + 1)]);
  }
  // A nullable field is `anyOf: [<schema>, {type: "null"}]`.
  if (schema.anyOf) return schema.anyOf.some((branch) => hasRequiredFields(value, branch));
  if (schema.type === "null") return value === null;
  if (schema.type === "array") {
    const items = schema.items ?? {};
    return Array.isArray(value) && value.every((item) => hasRequiredFields(item, items));
  }
  if (schema.type !== "object") return true;
  if (typeof value !== "object" || value === null || Array.isArray(value)) return false;
  const record = value as Record<string, unknown>;
  return (
    (schema.required ?? []).every((key) => Object.hasOwn(record, key)) &&
    Object.entries(schema.properties ?? {}).every(
      ([key, child]) => !Object.hasOwn(record, key) || hasRequiredFields(record[key], child),
    )
  );
}

/**
 * The check of the backend's JSON before the page trusts it: the required fields above, plus the
 * two values the page's own logic depends on (a known window, a timestamp string). It guards
 * against an older backend, a platform page or a different API answering.
 */
export function isMetricsSummary(body: unknown): body is MetricsSummary {
  if (!hasRequiredFields(body, SCHEMAS.MetricsSummary)) return false;
  const value = body as Record<string, unknown>;
  return isWindow(value.window) && typeof value.generated_at === "string";
}
