import type { EChartsOption } from "echarts";
import ReactECharts from "echarts-for-react";

import type { Bisect } from "../api";
import { CHART } from "../theme";

// Measurement vs position (D99): every commit the bisect measured, placed where it sits in
// the searched range (D98), so you can see WHY each got its label.
//   blue / purple dots  the runs of a commit labelled old-style / new-style
//   numbers             the step that tested it
//   solid lines         the two ends' averages (the old and the new level)
//   dotted line         halfway between them: the line a commit must clearly be on one side of
//   green or red line   the culprit
export const OLD_COLOR = "#4ea1ff";
export const NEW_COLOR = "#c77dff";

// `zoom` shows only part of the range, e.g. the last steps, which sit close together.
export function BisectChart({ data, unit, better, zoom }: {
  data: Bisect; unit: string; better: boolean | null; zoom: [number, number] | null;
}) {
  const oldEnd = data.tested.find((t) => t.role === "old_end");
  const newEnd = data.tested.find((t) => t.role === "new_end");
  const halfway = oldEnd?.mean != null && newEnd?.mean != null ? (oldEnd.mean + newEnd.mean) / 2 : null;
  const last = data.commits - 1;
  const short = (c: string) => c.slice(0, 7);

  // The two ends sit at the edges of the range; the steps at their own positions.
  const measured = data.tested.filter((t) => (t.role === "step" || t.role.endsWith("_end")) && t.position !== null);
  const style = (label: string | null, role: string) =>
    role === "old_end" || label === "old" ? OLD_COLOR : role === "new_end" || label === "new" ? NEW_COLOR : CHART.muted;
  const name = (t: (typeof measured)[number]) =>
    t.role === "old_end" ? "known old end" : t.role === "new_end" ? "known new end" : `step ${t.step}: ${t.label}`;

  const option: EChartsOption = {
    backgroundColor: "transparent",
    textStyle: { fontFamily: "Barlow", color: CHART.text, fontSize: 16 },
    grid: { left: 70, right: 40, top: 48, bottom: 90 },
    tooltip: {
      trigger: "item",
      backgroundColor: "#1a1a1a",
      borderColor: CHART.axis,
      textStyle: { color: CHART.strong, fontFamily: "Barlow", fontSize: 17 },
    },
    xAxis: {
      type: "value",
      min: 0,
      max: last,
      name: "position among the commits searched (oldest left)",
      nameLocation: "middle",
      nameGap: 32,
      nameTextStyle: { color: CHART.text, fontSize: 15 },
      splitLine: { show: false },
      axisLine: { lineStyle: { color: CHART.axis } },
      axisLabel: { color: CHART.text, fontSize: 15 },
    },
    yAxis: {
      type: "value",
      name: unit,
      nameTextStyle: { color: CHART.text, fontSize: 16, align: "right" },
      scale: true,
      axisLine: { show: false },
      splitLine: { lineStyle: { color: CHART.grid } },
      axisLabel: { color: CHART.text, fontSize: 16 },
    },
    // Zoom with the bar under the chart (or the page's "Last steps" switch). No zooming by
    // scrolling on the chart: that would trap the page's own scroll.
    dataZoom: [
      {
        type: "slider", xAxisIndex: 0, filterMode: "none", height: 18, bottom: 8,
        ...(zoom ? { startValue: zoom[0], endValue: zoom[1] } : { start: 0, end: 100 }),
        borderColor: CHART.axis, fillerColor: "rgba(118, 185, 0, 0.15)", textStyle: { color: CHART.text },
      },
    ],
    series: [
      {
        name: "runs",
        type: "scatter",
        symbolSize: 9,
        data: measured.flatMap((t) =>
          t.values.map((v) => ({ value: [t.position!, v], itemStyle: { color: style(t.label, t.role), opacity: 0.95, borderColor: "#000", borderWidth: 1 }, t })),
        ),
        tooltip: {
          formatter: (p: any) =>
            `<b>${name(p.data.t)}</b><br/>${short(p.data.t.commit)} at position ${p.data.t.position}<br/>one run: ${p.value[1].toFixed(1)} ${unit}`,
        },
        markLine: {
          symbol: "none",
          silent: true,
          data: [
            ...(oldEnd?.mean != null
              ? [{ yAxis: oldEnd.mean, name: "old level", lineStyle: { color: OLD_COLOR, width: 1.5, type: "solid" as const } }]
              : []),
            ...(newEnd?.mean != null
              ? [{ yAxis: newEnd.mean, name: "new level", lineStyle: { color: NEW_COLOR, width: 1.5, type: "solid" as const } }]
              : []),
            ...(halfway !== null
              ? [{ yAxis: halfway, name: "halfway", lineStyle: { color: CHART.muted, type: "dotted" as const, width: 1.5 } }]
              : []),
            ...(data.culprit_position !== null
              ? [{
                  xAxis: data.culprit_position,
                  name: `culprit ${short(data.culprit ?? "")}`,
                  lineStyle: { color: better === false ? CHART.worse : CHART.better, width: 2, type: "solid" as const },
                  label: { position: "end" as const, color: better === false ? CHART.worse : CHART.better, fontWeight: 700 },
                }]
              : []),
          ],
          label: { formatter: (p: any) => p.name, color: CHART.text, fontSize: 15, position: "insideEndTop" },
        },
      },
      {
        // One labelled marker per tested commit at its average: the step number.
        name: "steps",
        type: "scatter",
        symbol: "rect",
        symbolSize: [2, 2],
        data: measured.filter((t) => t.step !== null && t.mean !== null).map((t) => ({ value: [t.position!, t.mean!], t })),
        label: {
          show: true,
          formatter: (p: any) => String(p.data.t.step),
          position: "top",
          distance: 16, // above the dots, not on them
          color: "#000",
          backgroundColor: CHART.strong,
          padding: [2, 5],
          fontWeight: 700,
          fontSize: 15,
        },
        tooltip: {
          formatter: (p: any) =>
            `<b>${name(p.data.t)}</b><br/>${short(p.data.t.commit)} at position ${p.data.t.position}<br/>average of ${p.data.t.runs} runs: ${p.value[1].toFixed(1)} ${unit}`,
        },
        z: 3,
      },
    ],
  };

  return <ReactECharts option={option} style={{ height: 440 }} notMerge />;
}
