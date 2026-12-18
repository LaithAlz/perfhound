import { Alert, Group, Loader, SegmentedControl, Select, SimpleGrid, Stack, Switch, Table, Text, Title } from "@mantine/core";
import { Fragment } from "react";
import { useSearchParams } from "react-router-dom";

import { api, type Finding, type Steady } from "../api";
import { Stat } from "../components/Stat";
import { SweepCard } from "../components/SweepCard";
import { Verdict, pct } from "../components/Verdict";
import { METRICS, fmt, metricInfo, users } from "../metrics";
import { CHART } from "../theme";
import { useApi } from "../useApi";

// vLLM history (D91, D97): findings first, as in Chromium's and Mozilla's perf dashboards.
// The top table lists every change point across every sweep, measure and load; clicking a
// row opens that sweep's full card under it. Filters and the open row live in the address,
// so a link shows someone exactly this view.
export function History() {
  const [params, setParams] = useSearchParams();
  const sweep = params.get("sweep") ?? "all";
  const measure = params.get("measure") ?? "all";
  const load = params.get("users") ?? "all";
  const blips = params.get("blips") === "1";
  const showTiny = params.get("tiny") === "1";
  const open = params.get("open");

  const set = (key: string, value: string | null) => {
    const next = new URLSearchParams(params);
    if (value === null || value === "all" || value === "") next.delete(key);
    else next.set(key, value);
    setParams(next, { replace: true });
  };

  const data = useApi(api.findings, []);
  if (data.loading) return <Loader />;
  if (data.error) return <Alert color="red" title="Could not load the findings">{data.error}</Alert>;
  const { findings, steady, correction, matters_pct } = data.data!;

  const keep = (r: Finding | Steady) =>
    (sweep === "all" || r.experiment === sweep) &&
    (measure === "all" || r.metric === measure) &&
    (load === "all" || String(r.load) === load);
  // Three groups: lasting changes that matter, real but tiny ones (D106), one-run blips.
  const lasting = findings.filter((f) => keep(f) && !f.inside_a_version && !f.tiny);
  const tiny = findings.filter((f) => keep(f) && !f.inside_a_version && f.tiny);
  const oneRun = findings.filter((f) => keep(f) && f.inside_a_version);
  const rows = [...lasting, ...(showTiny ? tiny : []), ...(blips ? oneRun : [])];
  const quiet = steady.filter(keep);

  const sweeps = [...new Set([...findings, ...steady].map((r) => r.experiment))];
  const loads = [...new Set([...findings, ...steady].map((r) => r.load))].sort((a, b) => a - b);

  return (
    <Stack gap="xl">
      <div>
        <span className="eyebrow">Inference</span>
        <Title order={1}>vLLM history</Title>
        <Text c="dimmed" maw={920} mt={6}>
          Every lasting change across {sweeps.length} sweeps of vLLM versions. Each sweep runs its versions taking
          turns on one GPU, so the card's own ups and downs cancel out. Click a row to see its runs.
        </Text>
      </div>

      <SimpleGrid cols={{ base: 2, md: 5 }} spacing="xl">
        <Stat label="Got worse" value={lasting.filter((f) => !f.better).length} color={CHART.worse} detail={`lasting, ${matters_pct}% or more`} />
        <Stat label="Got better" value={lasting.filter((f) => f.better).length} color={CHART.better} detail={`lasting, ${matters_pct}% or more`} />
        <Stat label="Steady" value={quiet.length} detail="series with no change point" />
        <Stat label="Real but tiny" value={tiny.length} detail={`under ${matters_pct}%, hidden by default`} />
        <Stat label="One-run blips" value={oneRun.length} detail="inside one version, hidden by default" />
      </SimpleGrid>

      {correction.largest_q !== null && (
        <Text maw={920}>
          <b>Corrected for testing many series at once.</b> The search ran {correction.tests} tests across every sweep,
          measure and load; {correction.pass_at_5pct} of {correction.findings} findings still pass with under 5% expected
          to be flukes (Benjamini-Hochberg, largest q = {correction.largest_q.toFixed(3)}). Each row's q is in its last column.
        </Text>
      )}

      <Group align="flex-end" gap="xl" className="panel" p="md">
        <Select
          label="Sweep"
          size="md"
          w={300}
          data={[{ value: "all", label: "All sweeps" }, ...sweeps.map((s) => ({ value: s, label: s }))]}
          value={sweep}
          onChange={(v) => set("sweep", v)}
          allowDeselect={false}
        />
        <Field label="Measure">
          <SegmentedControl
            size="md"
            data={[{ value: "all", label: "All" }, ...METRICS.map((m) => ({ value: m.value, label: m.label }))]}
            value={measure}
            onChange={(v) => set("measure", v)}
          />
        </Field>
        <Field label="Users at once">
          <SegmentedControl
            size="md"
            data={[{ value: "all", label: "All" }, ...loads.map((l) => ({ value: String(l), label: String(l) }))]}
            value={load}
            onChange={(v) => set("users", v)}
          />
        </Field>
        <Switch
          size="md"
          label={`Show real but tiny (under ${matters_pct}%)`}
          checked={showTiny}
          onChange={(e) => set("tiny", e.currentTarget.checked ? "1" : null)}
          mb={8}
        />
        <Switch
          size="md"
          label="Show one-run blips"
          checked={blips}
          onChange={(e) => set("blips", e.currentTarget.checked ? "1" : null)}
          mb={8}
        />
      </Group>

      <FindingsTable rows={rows} open={open} onOpen={(key) => set("open", key === open ? null : key)} />

      {quiet.length > 0 && (
        <div>
          <Title order={3} mb="sm">Steady: no change point</Title>
          <SteadyTable rows={quiet} open={open} onOpen={(key) => set("open", key === open ? null : key)} />
        </div>
      )}
    </Stack>
  );
}

function Field({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div>
      <Text fw={500} mb={6} size="md">{label}</Text>
      {children}
    </div>
  );
}

const findingKey = (f: Finding) => `${f.experiment}|${f.metric}|${f.load}|${f.arm}`;
const steadyKey = (s: Steady) => `${s.experiment}|${s.metric}|${s.load}|`;

// Sorted by the API: lasting changes first, then by size.
function FindingsTable({ rows, open, onOpen }: { rows: Finding[]; open: string | null; onOpen: (key: string) => void }) {
  if (rows.length === 0) return <Text c="dimmed">No change points match these filters.</Text>;
  return (
    <Table highlightOnHover verticalSpacing="md" fz="md" className="panel">
      <Table.Thead>
        <Table.Tr>
          <Table.Th w={28} />
          <Table.Th>Sweep</Table.Th>
          <Table.Th>Measure</Table.Th>
          <Table.Th ta="right">Users</Table.Th>
          <Table.Th>Where</Table.Th>
          <Table.Th ta="right">Old → new</Table.Th>
          <Table.Th ta="right">Change</Table.Th>
          <Table.Th>That step alone</Table.Th>
          <Table.Th ta="right">Fluke risk (q)</Table.Th>
        </Table.Tr>
      </Table.Thead>
      <Table.Tbody>
        {rows.map((f) => {
          const key = findingKey(f);
          const m = metricInfo(f.metric);
          const isOpen = key === open;
          return (
            <Fragment key={key}>
              <Table.Tr onClick={() => onOpen(key)} style={{ cursor: "pointer" }} bg={isOpen ? "dark.6" : undefined}>
                <Table.Td c="dimmed">{isOpen ? "▾" : "▸"}</Table.Td>
                <Table.Td>{f.experiment}</Table.Td>
                <Table.Td>{m.label}</Table.Td>
                <Table.Td ta="right">{f.load}</Table.Td>
                <Table.Td ff="monospace">
                  {f.inside_a_version ? `inside ${f.arm}` : `${f.after_arm} → ${f.arm}`}
                </Table.Td>
                <Table.Td ta="right">
                  {fmt(f.before_mean)} → {fmt(f.after_mean)} <Text span c="dimmed" size="sm">{m.unit}</Text>
                </Table.Td>
                <ChangeCell f={f} />
                <Table.Td>{f.step ? <Verdict text={f.step.verdict} /> : <Text c="dimmed" size="sm">one version</Text>}</Table.Td>
                <Table.Td ta="right" style={{ fontVariantNumeric: "tabular-nums" }}>{f.q_value.toFixed(3)}</Table.Td>
              </Table.Tr>
              {isOpen && (
                <Table.Tr>
                  <Table.Td colSpan={9} p="md" bg="dark.8">
                    <SweepCard experiment={f.experiment} metric={f.metric} load={f.load} />
                  </Table.Td>
                </Table.Tr>
              )}
            </Fragment>
          );
        })}
      </Table.Tbody>
    </Table>
  );
}

// The change as a percentage, shaded green or red; stronger shading for bigger changes.
function ChangeCell({ f }: { f: Finding }) {
  const strength = Math.min(1, Math.abs(f.change_pct) / 15);
  const rgb = f.better ? "118, 185, 0" : "255, 90, 78";
  // Blips and tiny changes get no shading: real or not, they are not worth acting on.
  const plain = f.inside_a_version || f.tiny;
  const bg = plain ? undefined : `rgba(${rgb}, ${0.1 + 0.45 * strength})`;
  return (
    <Table.Td ta="right" fw={700} style={{ background: bg, color: plain ? undefined : "#fff" }}>
      {pct(f.change_pct)} <Text span size="sm" fw={500}>{f.tiny ? "tiny" : f.better ? "better" : "worse"}</Text>
    </Table.Td>
  );
}

function SteadyTable({ rows, open, onOpen }: { rows: Steady[]; open: string | null; onOpen: (key: string) => void }) {
  return (
    <Table highlightOnHover verticalSpacing="sm" fz="md" className="panel">
      <Table.Tbody>
        {rows.map((s) => {
          const key = steadyKey(s);
          const isOpen = key === open;
          return (
            <Fragment key={key}>
              <Table.Tr onClick={() => onOpen(key)} style={{ cursor: "pointer" }}>
                <Table.Td w={28} c="dimmed">{isOpen ? "▾" : "▸"}</Table.Td>
                <Table.Td>{s.experiment}</Table.Td>
                <Table.Td>{metricInfo(s.metric).label}</Table.Td>
                <Table.Td>{users(s.load)}</Table.Td>
                <Table.Td c="dimmed">{s.versions} versions, {s.runs} runs</Table.Td>
              </Table.Tr>
              {isOpen && (
                <Table.Tr>
                  <Table.Td colSpan={5} p="md" bg="dark.8">
                    <SweepCard experiment={s.experiment} metric={s.metric} load={s.load} />
                  </Table.Td>
                </Table.Tr>
              )}
            </Fragment>
          );
        })}
      </Table.Tbody>
    </Table>
  );
}
