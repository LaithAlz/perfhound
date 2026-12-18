import { Alert, Anchor, Group, Loader, SegmentedControl, Select, SimpleGrid, Stack, Table, Text, Title } from "@mantine/core";
import { useState } from "react";
import { useSearchParams } from "react-router-dom";

import { api, type Bisect as BisectData, type Comparison, type Tested } from "../api";
import { BisectChart, NEW_COLOR, OLD_COLOR } from "../charts/BisectChart";
import { Stat } from "../components/Stat";
import { Verdict, pct } from "../components/Verdict";
import { fmt, metricInfo, users } from "../metrics";
import { CHART } from "../theme";
import { useApi } from "../useApi";

const commitUrl = (sha: string) => `https://github.com/vllm-project/vllm/commit/${sha}`;

// Bisect (D91, D99): which commit changed a measurement, and the evidence for each step.
export function Bisect() {
  const [params, setParams] = useSearchParams();
  const experiments = useApi(api.experiments, []);
  const bisects = (experiments.data ?? []).filter((e) => e.kind === "bisect");
  const name = params.get("bisect") ?? bisects.at(-1)?.name ?? null;
  const data = useApi(() => (name ? api.bisect(name) : Promise.resolve(null)), [name]);

  return (
    <Stack gap="xl">
      <div>
        <span className="eyebrow">Inference</span>
        <Title order={1}>Bisect</Title>
        <Text c="dimmed" maw={760} mt={6}>
          Between a known-old and a known-new vLLM commit, test the one in the middle, keep the half that still
          holds the change, and repeat. Each step halves the suspects, like guessing a number.
        </Text>
      </div>

      <Select
        label="Bisect"
        size="md"
        w={320}
        data={bisects.map((b) => b.name)}
        value={name}
        onChange={(v) => v && setParams({ bisect: v }, { replace: true })}
        allowDeselect={false}
      />

      {data.loading && <Loader />}
      {data.error && <Alert color="red" title="Could not load the bisect">{data.error}</Alert>}
      {data.data && <BisectView data={data.data} />}
    </Stack>
  );
}

function BisectView({ data }: { data: BisectData }) {
  const m = metricInfo(data.metric);
  // The confirmation compares the commit before the culprit with the culprit, on fresh runs.
  const judged = data.confirm.find((c): c is Comparison => c !== null && c.metric === data.metric);
  const better = judged ? (m.lowerIsBetter ? judged.change_pct < 0 : judged.change_pct > 0) : null;
  const ends = Object.fromEntries(data.tested.filter((t) => t.role.endsWith("_end")).map((t) => [t.role, t]));
  const steps = data.tested.filter((t) => t.role === "step");
  const windowAfter = Object.fromEntries(data.narrowing.map((n, i) => [i + 1, n]));
  const short = (c: string) => c.slice(0, 7);

  // "Last steps": the window left after the first half of the tests, with a little margin.
  const [view, setView] = useState<"all" | "last">("all");
  const mid = data.narrowing[Math.floor(data.narrowing.length / 2)];
  const zoom: [number, number] | null = view === "last" && mid ? [Math.max(0, mid.left - 3), Math.min(data.commits - 1, mid.right + 3)] : null;

  return (
    <Stack gap="xl">
      <section className="panel" style={{ padding: 28 }}>
        <Group justify="space-between" align="flex-start">
          <span className="eyebrow">{data.experiment} · judged by {m.label.toLowerCase()} at {users(data.load)}</span>
          <span className="eyebrow">{data.gpus.join(", ")}</span>
        </Group>

        {data.culprit ? (
          <Title order={2} mt={8}>
            <Anchor href={commitUrl(data.culprit)} target="_blank" ff="JetBrains Mono" fw={600} fz="inherit" c="inherit">
              {short(data.culprit)}
            </Anchor>{" "}
            made {m.label.toLowerCase()}{" "}
            {judged && (
              <span style={{ color: better ? CHART.better : CHART.worse }}>
                {Math.abs(judged.change_pct).toFixed(1)}% {better ? m.better : m.worse}
              </span>
            )}
          </Title>
        ) : (
          <Title order={2} mt={8}>No single culprit found</Title>
        )}
        {/* Other measures the confirmation found really changed: often the bigger story. */}
        {data.confirm
          .filter((c): c is Comparison => c !== null && c.metric !== data.metric && c.verdict.startsWith("REAL"))
          .map((c) => {
            const o = metricInfo(c.metric);
            const good = c.verdict === "REAL: better";
            return (
              <Text key={c.metric} size="lg" mt={6}>
                It also made {o.label.toLowerCase()}{" "}
                <Text span fw={700} c={good ? "green" : "red"}>
                  {Math.abs(c.change_pct).toFixed(1)}% {good ? o.better : o.worse}
                </Text>{" "}
                at {users(data.confirm_load ?? data.load)} ({fmt(c.mean_a)} → {fmt(c.mean_b)} {o.unit}).
              </Text>
            );
          })}

        <SimpleGrid cols={{ base: 2, md: 4 }} mt="lg" spacing="xl">
          <Stat
            label="Commits searched"
            value={data.commits ? data.commits.toLocaleString("en-US") : "?"}
            detail={data.culprit_position !== null ? `culprit at position ${data.culprit_position}` : "list not stored"}
          />
          <Stat label="Tests" value={data.steps} detail={`about ${Math.ceil(Math.log2(Math.max(data.commits, 2)))} expected by halving`} />
          <Stat
            label="Old → new level"
            value={`${fmt(ends.old_end?.mean)} → ${fmt(ends.new_end?.mean)}`}
            detail={`${m.unit}, the two ends' averages`}
          />
          <Stat
            label="Confirmed"
            value={judged ? pct(judged.change_pct) : "?"}
            color={judged?.verdict.startsWith("REAL") ? (better ? CHART.better : CHART.worse) : undefined}
            detail={judged ? `${judged.verdict}, fresh runs at ${users(data.confirm_load ?? data.load)}` : "no confirmation stored"}
          />
        </SimpleGrid>

        <div style={{ marginTop: 24 }}>
          {mid && (
            <SegmentedControl
              size="sm"
              value={view}
              onChange={(v) => setView(v as "all" | "last")}
              data={[
                { value: "all", label: `Whole range (${data.commits})` },
                { value: "last", label: `Last steps (${mid.left} to ${mid.right})` },
              ]}
            />
          )}
          {data.commits ? (
            <BisectChart data={data} unit={m.unit} better={better} zoom={zoom} />
          ) : (
            <Alert color="gray">This bisect's commit list was never stored, so its commits cannot be placed. See `perfhound fill-commits`.</Alert>
          )}
          <Group gap="xl" mt={4} ml={70}>
            <Key color={OLD_COLOR} text="labelled old-style" />
            <Key color={NEW_COLOR} text="labelled new-style" />
            <Text size="sm" c="dimmed">numbers = step · dotted line = halfway between the levels · drag the bar's ends to zoom</Text>
          </Group>
        </div>
      </section>

      <section>
        <Title order={3} mb="sm">Each step</Title>
        <Table verticalSpacing="sm" fz="md" className="panel" highlightOnHover>
          <Table.Thead>
            <Table.Tr>
              <Table.Th>Step</Table.Th>
              <Table.Th>Commit</Table.Th>
              <Table.Th ta="right">Position</Table.Th>
              <Table.Th ta="right">Runs</Table.Th>
              <Table.Th ta="right">Average ({m.unit})</Table.Th>
              <Table.Th>Label</Table.Th>
              <Table.Th ta="right">Suspects left</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {[ends.old_end, ends.new_end].filter(Boolean).map((t: Tested) => (
              <Table.Tr key={t.role}>
                <Table.Td c="dimmed">{t.role === "old_end" ? "start" : "end"}</Table.Td>
                <Table.Td><CommitLink sha={t.commit} /></Table.Td>
                <Table.Td ta="right">{t.position ?? "?"}</Table.Td>
                <Table.Td ta="right">{t.runs}</Table.Td>
                <Table.Td ta="right">{fmt(t.mean)}</Table.Td>
                <Table.Td><LabelBadge label={t.role === "old_end" ? "old" : "new"} known /></Table.Td>
                <Table.Td ta="right" c="dimmed">{t.role === "old_end" ? data.commits - 1 || "" : ""}</Table.Td>
              </Table.Tr>
            ))}
            {steps.map((t) => (
              <Table.Tr key={`${t.step}`} bg={t.commit === data.culprit ? "dark.6" : undefined}>
                <Table.Td fw={700}>{t.step}</Table.Td>
                <Table.Td><CommitLink sha={t.commit} />{t.commit === data.culprit && <Text span c={better ? "green" : "red"} fw={700}> culprit</Text>}</Table.Td>
                <Table.Td ta="right">{t.position ?? "?"}</Table.Td>
                <Table.Td ta="right">{t.runs}</Table.Td>
                <Table.Td ta="right">{fmt(t.mean)}</Table.Td>
                <Table.Td><LabelBadge label={t.label} /></Table.Td>
                <Table.Td ta="right" fw={600}>{windowAfter[t.step!]?.suspects ?? "?"}</Table.Td>
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
      </section>

      {data.confirm.length > 0 && (
        <section>
          <Title order={3} mb={4}>Confirmation</Title>
          <Text c="dimmed" mb="sm">
            Fresh runs of the commit just before the culprit and of the culprit itself, at {users(data.confirm_load ?? data.load)}.
          </Text>
          <Table verticalSpacing="sm" fz="md" className="panel">
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Measure</Table.Th>
                <Table.Th ta="right">Before → culprit</Table.Th>
                <Table.Th ta="right">Change</Table.Th>
                <Table.Th ta="right">95% range</Table.Th>
                <Table.Th>Verdict</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {data.confirm.filter((c): c is Comparison => c !== null).map((c) => (
                <Table.Tr key={c.metric}>
                  <Table.Td>{metricInfo(c.metric).label}</Table.Td>
                  <Table.Td ta="right">{fmt(c.mean_a)} → {fmt(c.mean_b)} <Text span c="dimmed" size="sm">{metricInfo(c.metric).unit}</Text></Table.Td>
                  <Table.Td ta="right" fw={600}>{pct(c.change_pct, 2)}</Table.Td>
                  <Table.Td ta="right" c="dimmed">{pct(c.low_pct, 2)} to {pct(c.high_pct, 2)}</Table.Td>
                  <Table.Td><Verdict text={c.verdict} /></Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        </section>
      )}
    </Stack>
  );
}

function CommitLink({ sha }: { sha: string }) {
  return <Anchor href={commitUrl(sha)} target="_blank" ff="monospace">{sha.slice(0, 7)}</Anchor>;
}

function LabelBadge({ label, known }: { label: string | null; known?: boolean }) {
  const color = label === "old" ? OLD_COLOR : label === "new" ? NEW_COLOR : "#6a6a6a";
  return (
    <Text span fw={600} style={{ color }}>
      {label ?? "?"}{known ? " (known)" : ""}
    </Text>
  );
}

function Key({ color, text }: { color: string; text: string }) {
  return (
    <Group gap={8} wrap="nowrap">
      <span style={{ width: 9, height: 9, borderRadius: 9, background: color }} />
      <Text size="sm" c="dimmed">{text}</Text>
    </Group>
  );
}
