import { Stack, Text } from "@mantine/core";
import type { ReactNode } from "react";

// A labelled number: "RUNS / 24", with an optional line of detail under it.
export function Stat({ label, value, detail, color }: { label: string; value: ReactNode; detail?: ReactNode; color?: string }) {
  return (
    <Stack gap={4}>
      <span className="eyebrow">{label}</span>
      <span className="stat-value" style={{ color }}>{value}</span>
      {detail && <Text size="sm" c="dimmed">{detail}</Text>}
    </Stack>
  );
}
