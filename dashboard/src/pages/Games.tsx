import { Alert, Anchor, Badge, Group, Loader, Select, SimpleGrid, Stack, Table, Text, Title } from "@mantine/core";
import { Fragment } from "react";
import { useSearchParams } from "react-router-dom";

import { api, type Capture, type Comparison, type GameStudy } from "../api";
import { FrameTrace } from "../charts/FrameTrace";
import { GameBars } from "../charts/GameBars";
import { Stat } from "../components/Stat";
import { Verdict, pct } from "../components/Verdict";
import { GAME_METRICS, fmt, metricInfo } from "../metrics";
import { CHART } from "../theme";
import { useApi } from "../useApi";

// Games (D91, D100): compare setups first, then open any capture to see its frames.
export function Games() {
  const [params, setParams] = useSearchParams();
  const experiments = useApi(api.experiments, []);
  const studies = (experiments.data ?? []).filter((e) => e.kind === "game");
  const name = params.get("game") ?? studies.at(-1)?.name ?? null;
  const open = params.get("capture");
  const data = useApi(() => (name ? api.game(name) : Promise.resolve(null)), [name]);

  const set = (key: string, value: string | null) => {
    const next = new URLSearchParams(params);
    if (value === null) next.delete(key);
    else next.set(key, value);
    setParams(next, { replace: true });
  };

  return (
    <Stack gap="xl">
      <div>
        <span className="eyebrow">Games</span>
        <Title order={1}>Frame times</Title>
        <Text c="dimmed" maw={920} mt={6}>
          Captures from PresentMon, FrameView or MangoHud. Loading and warm-up are cut automatically, and each
          capture counts as one measurement, so comparing setups needs a few captures of each.
        </Text>
      </div>

      <Select
        label="Study"
        size="md"
        w={320}
        data={studies.map((s) => s.name)}
        value={name}
        onChange={(v) => v && setParams({ game: v }, { replace: true })}
        allowDeselect={false}
      />

      {data.loading && <Loader />}
      {data.error && <Alert color="red" title="Could not load the study">{data.error}</Alert>}
      {data.data && <Study study={data.data} open={open} onOpen={(id) => set("capture", id === open ? null : id)} />}
    </Stack>
  );
}

function Study({ study, open, onOpen }: { study: GameStudy; open: string | null; onOpen: (id: string) => void }) {
  const base = study.setups[0].setup;
  const comparisons = study.versus_first.flatMap((v) => v.comparisons.filter((c): c is Comparison => c !== null).map((c) => ({ setup: v.setup, c })));
  const realFps = comparisons.filter(({ c }) => c.metric === "avg_fps" && c.verdict.startsWith("REAL"));
  const biggest = [...realFps].sort((a, b) => Math.abs(b.c.change_pct) - Math.abs(a.c.change_pct))[0];
  // Average fps can hold steady while the worst frames change: then lead with that instead.
  const realOther = comparisons.filter(({ c }) => c.metric !== "avg_fps" && c.metric !== "display_avg_fps" && c.verdict.startsWith("REAL"));
  const biggestOther = [...realOther].sort((a, b) => Math.abs(b.c.change_pct) - Math.abs(a.c.change_pct))[0];
  const fewCaptures = study.setups.some((s) => s.captures.length < 2);
  const captures = study.setups.flatMap((s) => s.captures.map((c) => ({ setup: s.setup, c })));

  return (
    <Stack gap="xl">
      <section className="panel" style={{ padding: 28 }}>
        <Group gap="sm">
          <span className="eyebrow">{study.experiment} · {study.setups.length} setups · {captures.length} captures</span>
          {study.synthetic && <Badge color="orange" c="#000" variant="filled" radius={0}>Synthetic</Badge>}
        </Group>
        {study.source && (
          <Text c="dimmed" mt={6}>
            Real captures from <Anchor href={study.source.url} target="_blank" rel="noreferrer">{study.source.name}</Anchor>.{" "}
            {study.source.note}
          </Text>
        )}
        {study.synthetic && study.answer_key && (
          <Text c="orange.3" mt={6}>
            Generated captures, not real hardware, with a known answer: driver B was made{" "}
            {Math.abs(study.answer_key.avg_fps_change_pct)}% slower ({study.answer_key.avg_fps_A} → {study.answer_key.avg_fps_B} fps)
            with {study.answer_key.stutters_per_capture.B} stutters per capture against {study.answer_key.stutters_per_capture.A}.
            The page should find that, and no more.
          </Text>
        )}
        {biggest ? (
          <Title order={2} mt={8}>
            {biggest.setup} runs{" "}
            <span style={{ color: biggest.c.change_pct > 0 ? CHART.better : CHART.worse }}>
              {Math.abs(biggest.c.change_pct).toFixed(1)}% {biggest.c.change_pct > 0 ? "faster" : "slower"}
            </span>{" "}
            than {base}
          </Title>
        ) : biggestOther ? (
          <Title order={2} mt={8}>
            {biggestOther.setup}: same average fps, but{" "}
            <span style={{ color: biggestOther.c.verdict === "REAL: better" ? CHART.better : CHART.worse }}>
              {metricInfo(biggestOther.c.metric).label} {Math.abs(biggestOther.c.change_pct).toFixed(1)}%{" "}
              {biggestOther.c.verdict === "REAL: better" ? "better" : "worse"}
            </span>
          </Title>
        ) : fewCaptures ? (
          <Title order={2} mt={8}>Not enough captures to compare yet</Title>
        ) : (
          <Title order={2} mt={8}>No real difference between the setups</Title>
        )}
        {fewCaptures && (
          <Text c="dimmed" mt={6}>
            Some setups have only one capture. One capture is one measurement (D82): pooling its frames would make
            noise look like a real difference, so comparisons need at least 2 captures per setup.
          </Text>
        )}
        <div style={{ marginTop: 20 }}>
          <GameBars study={study} />
        </div>
      </section>

      {comparisons.length > 0 && (
        <section>
          <Title order={3} mb="sm">Against {base}</Title>
          <Table verticalSpacing="sm" fz="md" className="panel">
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Setup</Table.Th>
                <Table.Th>Measure</Table.Th>
                <Table.Th ta="right">Old → new</Table.Th>
                <Table.Th ta="right">Change</Table.Th>
                <Table.Th ta="right">95% range</Table.Th>
                <Table.Th>Verdict</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {comparisons.map(({ setup, c }) => (
                <Table.Tr key={`${setup}-${c.metric}`}>
                  <Table.Td>{setup}</Table.Td>
                  <Table.Td>{metricInfo(c.metric).label}</Table.Td>
                  <Table.Td ta="right">{fmt(c.mean_a)} → {fmt(c.mean_b)}</Table.Td>
                  <Table.Td ta="right" fw={600}>{pct(c.change_pct, 2)}</Table.Td>
                  <Table.Td ta="right" c="dimmed">{pct(c.low_pct, 2)} to {pct(c.high_pct, 2)}</Table.Td>
                  <Table.Td><Verdict text={c.verdict} /></Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        </section>
      )}

      <section>
        <Title order={3} mb="sm">Captures</Title>
        <Table verticalSpacing="sm" fz="md" className="panel" highlightOnHover>
          <Table.Thead>
            <Table.Tr>
              <Table.Th w={28} />
              <Table.Th>Setup</Table.Th>
              <Table.Th>File</Table.Th>
              <Table.Th ta="right">Frames</Table.Th>
              <Table.Th ta="right">Seconds</Table.Th>
              <Table.Th ta="right">Avg fps</Table.Th>
              <Table.Th ta="right">1% low</Table.Th>
              <Table.Th ta="right">Stutters/min</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {captures.map(({ setup, c }) => {
              const id = String(c.run_id);
              const isOpen = id === open;
              return (
                <Fragment key={id}>
                  <Table.Tr onClick={() => onOpen(id)} style={{ cursor: "pointer" }} bg={isOpen ? "dark.6" : undefined}>
                    <Table.Td c="dimmed">{isOpen ? "▾" : "▸"}</Table.Td>
                    <Table.Td>{setup}</Table.Td>
                    <Table.Td ff="monospace" fz="sm">{c.source_file}</Table.Td>
                    <Table.Td ta="right">{fmt(c.metrics.frames)}</Table.Td>
                    <Table.Td ta="right">{c.metrics.duration_s?.toFixed(1)}</Table.Td>
                    <Table.Td ta="right" fw={600}>{fmt(c.metrics.avg_fps)}</Table.Td>
                    <Table.Td ta="right">{c.metrics.low1_avg_fps === undefined ? <Text span c="dimmed" size="sm">too short</Text> : fmt(c.metrics.low1_avg_fps)}</Table.Td>
                    <Table.Td ta="right">{fmt(c.metrics.stutters_per_min)}</Table.Td>
                  </Table.Tr>
                  {isOpen && (
                    <Table.Tr>
                      <Table.Td colSpan={8} p="md" bg="dark.8">
                        <CaptureCard capture={c} />
                      </Table.Td>
                    </Table.Tr>
                  )}
                </Fragment>
              );
            })}
          </Table.Tbody>
        </Table>
      </section>
    </Stack>
  );
}

// One capture in full: its numbers, then every frame.
function CaptureCard({ capture }: { capture: Capture }) {
  const frames = useApi(() => api.frames(capture.run_id), [capture.run_id]);
  const m = capture.metrics;
  const shown = GAME_METRICS.filter((g) => m[g.value] !== undefined);

  return (
    <section className="panel" style={{ padding: 24 }}>
      <Group justify="space-between">
        <span className="eyebrow">{capture.source_file}</span>
        <span className="eyebrow">
          {capture.trim_start_frame === null
            ? "stored before auto-trim: nothing cut"
            : capture.trim_settled === false
              ? "no steady gameplay found: nothing cut"
              : capture.trim_start_frame === 0
                ? "steady from the first frame: nothing cut"
                : `first ${capture.trim_start_frame} frames (${capture.trim_cut_s?.toFixed(1)} s) cut as loading`}
        </span>
      </Group>
      <SimpleGrid cols={{ base: 2, md: Math.min(6, shown.length) }} mt="md" spacing="xl">
        {shown.map((g) => (
          <Stat key={g.value} label={g.label} value={fmt(m[g.value])} />
        ))}
      </SimpleGrid>
      {m.low1_avg_fps === undefined && (
        <Text size="sm" c="dimmed" mt="xs">
          1% lows need at least 1,000 frames of gameplay (this capture has {fmt(m.frames)}), so they are left out.
        </Text>
      )}
      <div style={{ marginTop: 16 }}>
        {frames.loading && <Loader />}
        {frames.error && <Alert color="red">{frames.error}</Alert>}
        {frames.data && <FrameTrace frames={frames.data} />}
      </div>
    </section>
  );
}
