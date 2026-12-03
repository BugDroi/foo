import type {
  CResult,
  Health,
  MergeParams,
  MergeResponse,
  Options,
  SParams,
  SResult,
} from "./types";

async function parseError(response: Response): Promise<string> {
  let detail = `HTTP ${response.status}`;
  try {
    const body = await response.json();
    if (typeof body.detail === "string") {
      detail = body.detail;
    }
  } catch {
    // Keep the status text when the body is not JSON.
  }
  return detail;
}

async function getJson<T>(url: string): Promise<T> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(await parseError(response));
  }
  return (await response.json()) as T;
}

export function fetchHealth(): Promise<Health> {
  return getJson<Health>("/api/health");
}

export function fetchOptions(): Promise<Options> {
  return getJson<Options>("/api/options");
}

function scoreForm(params: SParams): FormData {
  const form = new FormData();
  form.append("image", params.image);
  form.append("heatmap_target", params.heatmapTarget);
  form.append("alpha", String(params.alpha));
  form.append("gamma", String(params.gamma));
  return form;
}

export async function scoreS(params: SParams): Promise<SResult> {
  const response = await fetch("/api/score/s", {
    method: "POST",
    body: scoreForm(params),
  });
  if (!response.ok) {
    throw new Error(await parseError(response));
  }
  return (await response.json()) as SResult;
}

export async function scoreC(text: string): Promise<CResult> {
  const response = await fetch("/api/score/c", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text }),
  });
  if (!response.ok) {
    throw new Error(await parseError(response));
  }
  return (await response.json()) as CResult;
}

export async function scoreMerge(params: MergeParams): Promise<MergeResponse> {
  const form = scoreForm(params);
  form.append("text_c", params.textC);
  form.append("w_s", String(params.wS));
  form.append("w_c", String(params.wC));
  const response = await fetch("/api/merge", {
    method: "POST",
    body: form,
  });
  if (!response.ok) {
    throw new Error(await parseError(response));
  }
  return (await response.json()) as MergeResponse;
}
