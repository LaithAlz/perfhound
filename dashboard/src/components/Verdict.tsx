import { Badge } from "@mantine/core";

import { CHART } from "../theme";

// The statistics' verdict as a coloured badge: green better, red worse, grey can't tell.
export function Verdict({ text }: { text: string }) {
  const real = text.startsWith("REAL");
  const color = text === "REAL: better" ? CHART.better : text === "REAL: worse" ? CHART.worse : "gray";
  // Black text on the filled green and red: 8:1 and 6:1, where white managed about 2.5:1.
  return (
    <Badge color={color} c={real ? "#000" : undefined} variant={real ? "filled" : "outline"} size="xl" radius={0}>
      {text}
    </Badge>
  );
}

// "+14.2%" with its range, for tables.
export function pct(value: number, digits = 1) {
  return `${value > 0 ? "+" : ""}${value.toFixed(digits)}%`;
}
