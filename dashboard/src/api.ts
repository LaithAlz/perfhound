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
// Correcting for many tests at once (D104): Benjamini-Hochberg over every split tested.
export interface Correction {
  tests: number;
  findings: number;
  pass_at_5pct: number;
  largest_q: number | null;
}

export interface Finding extends ChangePoint {
  q_value: number; // after correcting for every test the search ran (D104)
  tiny: boolean; // real, but smaller than the change worth acting on (D106)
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

// One commit a bisect measured (GET /api/bisects/{name}).
export interface Tested {
  step: number | null; // 1, 2, 3... for search steps; null for the two ends and the confirmation
  commit: string;
  role: "old_end" | "new_end" | "step" | "confirm_before" | "confirm_culprit";
  position: number | null; // where it sits among the searched commits (D98)
  label: string | null; // "old", "new" or "unclear", worked out from its runs
  runs: number;
  mean: number | null;
  values: number[];
}

export interface WindowStep {
  commit: string;
  position: number;
  label: string;
  left: number; // the culprit is in (left, right]
  right: number;
  suspects: number;
}

export interface Bisect {
  experiment: string;
  metric: string;
  load: number;
  gpus: string[];
  tested: Tested[];
  culprit: string | null;
  culprit_position: number | null;
  steps: number;
  commits: number; // how many commits were searched (0 if the list was never stored)
  narrowing: WindowStep[];
  confirm_load: number | null;
  confirm: (Comparison | null)[];
}

// One stored game capture (GET /api/games/{name}).
export interface Capture {
  run_id: number;
  source_file: string | null;
  metrics: Record<string, number>; // avg_fps, low1_avg_fps, stutters_per_min... (gameplay only)
  trim_start_frame: number | null; // where auto-trim found gameplay starts (D81); null before it existed
  trim_cut_s: number | null;
  trim_settled: boolean | null;
}

export interface GameStudy {
  experiment: string;
  synthetic: boolean; // generated captures with a known answer (D101), not real hardware
  source: { name: string; url: string; note: string } | null; // captures shared by someone else, credited
  answer_key: { avg_fps_A: number; avg_fps_B: number; avg_fps_change_pct: number; stutters_per_capture: Record<string, number> } | null;
  metrics: string[];
  setups: { setup: string; gpu: string; captures: Capture[] }[]; // baseline first
  versus_first: { setup: string; comparisons: (Comparison | null)[] }[];
  unsettled: string[];
}

// Every frame of one capture (GET /api/captures/{run_id}).
export interface Frames {
  run_id: number;
  subject: string;
  source_file: string | null;
  frame_ms: number[];
  display_ms: (number | null)[] | null; // null = never shown
  dropped: number;
  trim_start_frame: number;
  trim_settled: boolean | null;
  stutters: number[]; // positions in the whole capture
}

// The Haiku agent's answer (POST /api/ask, D83 to D90).
export interface AskStep {
  tool: string; // run_sql, compare or report
  input: Record<string, unknown>;
  result: string; // exactly what the model was shown
  is_error: boolean;
}

export interface AskAnswer {
  text: string;
  steps: AskStep[];
  unverified: string[]; // numbers no tool result backs, even after one retry
  numbers: { start: number; end: number; text: string; verified: boolean }[];
  stopped: boolean; // hit the 8-call limit
  calls: number;
  tokens: { input: number; output: number; cache_read: number; cache_write: number };
  cost_usd: number | null;
}

async function get<T>(path: string): Promise<T> {
  const response = await fetch(path);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail ?? `${response.status} ${response.statusText}`);
  }
  return response.json() as Promise<T>;
}

async function post<T>(path: string, body: unknown): Promise<T> {
  const response = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  if (!response.ok) {
    const detail = await response.json().catch(() => ({}));
    throw new Error(detail.detail ?? `${response.status} ${response.statusText}`);
  }
  return response.json() as Promise<T>;
}

export const api = {
  ask: (question: string) => post<AskAnswer>("/api/ask", { question }),
  experiments: () => get<Experiment[]>("/api/experiments"),
  bisect: (name: string) => get<Bisect>(`/api/bisects/${encodeURIComponent(name)}`),
  game: (name: string) => get<GameStudy>(`/api/games/${encodeURIComponent(name)}`),
  frames: (runId: number) => get<Frames>(`/api/captures/${runId}`),
  findings: () => get<{ findings: Finding[]; steady: Steady[]; correction: Correction; matters_pct: number }>("/api/findings"),
  sweep: (name: string, metric: string) =>
    get<Sweep>(`/api/sweeps/${encodeURIComponent(name)}?metric=${encodeURIComponent(metric)}`),
};
