// The measures shown across versions. `lowerIsBetter` decides whether a drop is good news
// (time) or bad news (throughput); `better`/`worse` are the words for each direction.
export const METRICS = [
  { value: "ttft_mean_ms", label: "First token", unit: "ms", lowerIsBetter: true, better: "faster", worse: "slower" },
  { value: "tpot_mean_ms", label: "Per token", unit: "ms", lowerIsBetter: true, better: "faster", worse: "slower" },
  { value: "output_tok_s", label: "Throughput", unit: "tokens/s", lowerIsBetter: false, better: "higher", worse: "lower" },
];

// Game capture measures (D75 to D77). Two kinds of 1% low, as different tools report them.
export const GAME_METRICS = [
  { value: "avg_fps", label: "Average fps", unit: "fps", lowerIsBetter: false, better: "higher", worse: "lower" },
  { value: "low1_avg_fps", label: "1% low (avg of worst)", unit: "fps", lowerIsBetter: false, better: "higher", worse: "lower" },
  { value: "low1_pct_fps", label: "1% low (percentile)", unit: "fps", lowerIsBetter: false, better: "higher", worse: "lower" },
  { value: "low01_avg_fps", label: "0.1% low (avg of worst)", unit: "fps", lowerIsBetter: false, better: "higher", worse: "lower" },
  { value: "stutters_per_min", label: "Stutters per minute", unit: "/min", lowerIsBetter: true, better: "fewer", worse: "more" },
  { value: "display_avg_fps", label: "Shown fps", unit: "fps", lowerIsBetter: false, better: "higher", worse: "lower" },
];
export type Metric = (typeof METRICS)[number];

export function metricInfo(name: string): Metric {
  return [...METRICS, ...GAME_METRICS].find((m) => m.value === name) ?? { value: name, label: name, unit: "", lowerIsBetter: true, better: "better", worse: "worse" };
}

// "234.9" or "1,203": one decimal for small numbers, none for big ones.
export function fmt(value: number | null | undefined) {
  if (value === null || value === undefined) return "?";
  return value >= 100 ? Math.round(value).toLocaleString("en-US") : value.toFixed(1);
}

export function users(load: number) {
  return `${load} user${load === 1 ? "" : "s"}`;
}
