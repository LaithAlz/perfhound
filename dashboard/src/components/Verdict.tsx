import { Badge } from "@mantine/core";

// The statistics' verdict as a coloured badge: green better, red worse, grey can't tell.
export function Verdict({ text }: { text: string }) {
  const color = text === "REAL: better" ? "green" : text === "REAL: worse" ? "red" : "gray";
  return (
    <Badge color={color} variant={text.startsWith("REAL") ? "filled" : "outline"} size="lg" radius={0}>
      {text}
    </Badge>
  );
}

// "+14.2%" with its range, for tables.
export function pct(value: number, digits = 1) {
  return `${value > 0 ? "+" : ""}${value.toFixed(digits)}%`;
}
