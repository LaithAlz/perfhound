// The measures shown across versions. `lowerIsBetter` decides whether a drop is good news
// (time) or bad news (throughput); `better`/`worse` are the words for each direction.
export const METRICS = [
  { value: "ttft_mean_ms", label: "First token", unit: "ms", lowerIsBetter: true, better: "faster", worse: "slower" },
  { value: "tpot_mean_ms", label: "Per token", unit: "ms", lowerIsBetter: true, better: "faster", worse: "slower" },
  { value: "output_tok_s", label: "Throughput", unit: "tokens/s", lowerIsBetter: false, better: "higher", worse: "lower" },
];
export type Metric = (typeof METRICS)[number];

export function metricInfo(name: string): Metric {
  return METRICS.find((m) => m.value === name) ?? { value: name, label: name, unit: "", lowerIsBetter: true, better: "better", worse: "worse" };
}

// "234.9" or "1,203": one decimal for small numbers, none for big ones.
export function fmt(value: number | null | undefined) {
  if (value === null || value === undefined) return "?";
  return value >= 100 ? Math.round(value).toLocaleString("en-US") : value.toFixed(1);
}

export function users(load: number) {
  return `${load} user${load === 1 ? "" : "s"}`;
}
