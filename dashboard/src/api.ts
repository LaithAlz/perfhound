// Typed access to perfhound's JSON API (src/perfhound/api.py). The types mirror what the
// API returns, so a change on one side shows up as a type error on the other.

export interface Experiment {
  name: string;
  kind: string; // sweep, ab, bisect, game, noise, soak...
  runs: number;
  first_run: string;
  last_run: string;
  gpus: string[];
}

export interface Comparison {
  a: string;
  b: string;
  metric: string;
  mean_a: number;
  mean_b: number;
  change_pct: number;
  low_pct: number; // the 95% range for the true change
  high_pct: number;
  verdict: string; // "REAL: better", "REAL: worse", "can't tell: ..."
  n_a: number;
  n_b: number;
}

export interface Arm {
  arm: string; // e.g. "0.24.0" or "0.23.0 --no-async-scheduling"
  label: string;
  n: number;
  values: number[]; // every run
  mean: number | null;
  low: number | null; // 95% range for the average
  high: number | null;
}

export interface ChangePoint {
  arm: string; // first version of the new level
  after_arm: string;
  before_mean: number;
  after_mean: number;
  change_pct: number;
  p_value: number;
  inside_a_version: boolean;
}

export interface Sweep {
  experiment: string;
  metric: string;
  gpus: string[];
  loads: { load: number; arms: Arm[]; neighbours: (Comparison | null)[]; change_points: ChangePoint[] }[];
}

// One change point in one sweep, for one measure at one load (GET /api/findings).
export interface Finding extends ChangePoint {
  experiment: string;
  metric: string;
  load: number;
  gpus: string[];
  versions: number;
  runs: number;
  better: boolean; // did the measure move the good way?
  step: Comparison | null; // the plain comparison of the two neighbouring versions
}

// A sweep, measure and load where nothing changed.
export interface Steady {
  experiment: string;
  metric: string;
  load: number;
  gpus: string[];
  versions: number;
  runs: number;
}

async function get<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail ?? `${response.status} ${response.statusText}`);
  }
  return response.json() as Promise<T>;
}

export const api = {
  experiments: () => get<Experiment[]>("/api/experiments"),
  findings: () => get<{ findings: Finding[]; steady: Steady[] }>("/api/findings"),
  sweep: (name: string, metric: string) =>
    get<Sweep>(`/api/sweeps/${encodeURIComponent(name)}?metric=${encodeURIComponent(metric)}`),
};
