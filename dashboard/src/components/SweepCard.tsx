import { Alert, Button, Group, Loader, SimpleGrid, Table, Text, Title } from "@mantine/core";
import { useState } from "react";

import { api, type Comparison } from "../api";
import { HistoryChart } from "../charts/HistoryChart";
import { fmt, metricInfo, users } from "../metrics";
import { CHART } from "../theme";
import { useApi } from "../useApi";
import { Stat } from "./Stat";
import { Verdict, pct } from "./Verdict";

// The full story of one sweep, for one measure at one load: the headline, four numbers,
// the chart of every run, and the version-to-version steps. Opens under a findings row.
export function SweepCard({ experiment, metric, load }: { experiment: string; metric: string; load: number }) {
  const sweep = useApi(() => api.sweep(experiment, metric), [experiment, metric]);
  const [showAll, setShowAll] = useState(false);
  const m = metricInfo(metric);

  if (sweep.loading) return <Loader m="lg" />;
  if (sweep.error) return <Alert color="red" title="Could not load the sweep">{sweep.error}</Alert>;
  const data = sweep.data!.loads.find((l) => l.load === load);
  if (!data) return <Text c="dimmed">No runs at {users(load)}.</Text>;

  const { arms, change_points: changePoints } = data;
  const neighbours = data.neighbours.filter((c): c is Comparison => c !== null);
  const lasting = changePoints.filter((cp) => !cp.inside_a_version);
  const biggest = [...lasting].sort((a, b) => Math.abs(b.change_pct) - Math.abs(a.change_pct))[0];
  const isBetter = (change: number) => (m.lowerIsBetter ? change < 0 : change > 0);
  const real = neighbours.filter((c) => c.verdict.startsWith("REAL"));
  const shown = showAll ? neighbours : real;
  const first = arms[0];
  const last = arms.at(-1)!;
  const runs = arms.reduce((sum, a) => sum + a.n, 0);

  return (
    <section className="panel" style={{ padding: 28 }}>
      <Group justify="space-between" align="flex-start">
        <span className="eyebrow">{experiment} · {m.label} · {users(load)} at once</span>
        <span className="eyebrow">{sweep.data!.gpus.join(", ")}</span>
      </Group>

      {/* The headline: what changed, where, and in which direction. */}
      {biggest ? (
        <Title order={2} mt={8}>
          <span style={{ fontFamily: "JetBrains Mono", fontWeight: 600 }}>{biggest.arm}</span> made{" "}
          {m.label.toLowerCase()}{" "}
          <span style={{ color: isBetter(biggest.change_pct) ? CHART.better : CHART.worse }}>
            {Math.abs(biggest.change_pct).toFixed(1)}% {isBetter(biggest.change_pct) ? m.better : m.worse}
          </span>
        </Title>
      ) : (
        <Title order={2} mt={8}>No lasting change across {arms.length} versions</Title>
      )}

      <SimpleGrid cols={{ base: 2, md: 4 }} mt="lg" spacing="xl">
        <Stat label="Versions" value={arms.length} detail={`${first.arm} to ${last.arm}`} />
        <Stat label="Runs" value={runs} detail={`about ${Math.round(runs / arms.length)} per version`} />
        <Stat label={`${m.label}, first to last`} value={`${fmt(first.mean)} → ${fmt(last.mean)}`} detail={m.unit} />
        <Stat
          label="Change points"
          value={lasting.length}
          color={lasting.length ? CHART.change : undefined}
          detail={
            changePoints.length > lasting.length
              ? `${changePoints.length - lasting.length} more inside one version: likely one unusual run`
              : "steps bigger than noise"
          }
        />
      </SimpleGrid>

      <div style={{ marginTop: 24 }}>
        <HistoryChart arms={arms} changePoints={changePoints} unit={m.unit} />
        <Legend />
      </div>

      {/* Version-to-version comparisons: only the real ones unless asked for all. */}
      <Group justify="space-between" mt="xl" mb="sm">
        <Title order={4}>
          {real.length
            ? `${real.length} of ${neighbours.length} version-to-version steps are real`
            : `None of the ${neighbours.length} version-to-version steps is beyond noise`}
        </Title>
        <Button variant="subtle" size="sm" onClick={() => setShowAll(!showAll)}>
          {showAll ? "Show only real changes" : `Show all ${neighbours.length} steps`}
        </Button>
      </Group>

      {shown.length > 0 && (
        <Table highlightOnHover verticalSpacing="sm" fz="md">
          <Table.Thead>
            <Table.Tr>
              <Table.Th>Step</Table.Th>
              <Table.Th ta="right">Old → new ({m.unit})</Table.Th>
              <Table.Th ta="right">Change</Table.Th>
              <Table.Th ta="right">95% range</Table.Th>
              <Table.Th>Verdict</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {shown.map((c) => (
              <Table.Tr key={`${c.a}-${c.b}`}>
                <Table.Td ff="monospace">{c.a} → {c.b}</Table.Td>
                <Table.Td ta="right">{fmt(c.mean_a)} → {fmt(c.mean_b)}</Table.Td>
                <Table.Td ta="right" fw={600}>{pct(c.change_pct, 2)}</Table.Td>
                <Table.Td ta="right" c="dimmed">{pct(c.low_pct, 2)} to {pct(c.high_pct, 2)}</Table.Td>
                <Table.Td><Verdict text={c.verdict} /></Table.Td>
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
      )}
    </section>
  );
}

// What the marks on the chart mean, in one row under it.
function Legend() {
  const item = (mark: React.ReactNode, text: string) => (
    <Group gap={8} wrap="nowrap">
      {mark}
      <Text size="sm" c="dimmed">{text}</Text>
    </Group>
  );
  return (
    <Group gap="xl" mt={4} ml={70}>
      {item(<span style={{ width: 9, height: 9, borderRadius: 9, background: CHART.runs }} />, "one run")}
      {item(<span style={{ width: 10, height: 10, background: CHART.mean, transform: "rotate(45deg)" }} />, "average")}
      {item(<span style={{ width: 2, height: 16, background: CHART.range }} />, "95% range of the average")}
      {item(<span style={{ width: 0, height: 16, borderLeft: `2px dashed ${CHART.change}` }} />, "change point")}
    </Group>
  );
}
