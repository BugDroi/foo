export interface SResult {
  ok: boolean;
  error: string;
  status: string;
  score: number;
  probs: number[] | null;
  detailMarkdown: string;
  chart: string | null;
  heatmap: string | null;
  attnScore: number;
}

export type RiskLevel = "ok" | "review" | "issue";

export interface CCriterion {
  key: string;
  label: string;
  risk: number;
  level: RiskLevel;
  reason: string;
}

export interface CResult {
  ok: boolean;
  error: string;
  status: string;
  score: number;
  probs: number[] | null;
  detailMarkdown: string;
  chart: string | null;
  rates: Record<string, number>;
  criteria: CCriterion[];
  verdict: string;
  maxRisk: number;
  category: string;
  comment: string;
  debugInfo: string;
}

export interface MergeResult {
  ok: boolean;
  total: number | null;
  scores: Record<string, number>;
  weightsUsed: Record<string, number>;
  status: string;
  chart: string | null;
}

export interface MergeResponse {
  s: SResult;
  c: CResult;
  merge: MergeResult;
  reportMarkdown: string;
}

export interface Health {
  ok: boolean;
  gemini: { configured: boolean; model: string };
  clip: { bundled: boolean; path: string };
}

export interface Options {
  heatmapTargets: string[];
  defaultWeights: Record<string, number>;
}

export interface SParams {
  image: File;
  heatmapTarget: string;
  alpha: number;
  gamma: number;
}

export interface MergeParams extends SParams {
  textC: string;
  wS: number;
  wC: number;
}
