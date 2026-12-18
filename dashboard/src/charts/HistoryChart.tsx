import type { EChartsOption } from "echarts";
import ReactECharts from "echarts-for-react";

import type { Arm, ChangePoint } from "../api";
import { CHART } from "../theme";

// One sweep at one load: versions left to right.
//   grey dots    every run (D94: averages alone showed a "jump" at 0.19.0 made by two slow runs)
//   green line   the average per version
//   green bars   the 95% range for each average
//   orange line  a change point, with its size in a tag at the top
export function HistoryChart({ arms, changePoints, unit }: { arms: Arm[]; changePoints: ChangePoint[]; unit: string }) {
  const versions = arms.map((a) => a.arm);
  const atVersions = versions.map((_, i) => i);
  const longNames = versions.some((v) => v.length > 8);

  const option: EChartsOption = {
    backgroundColor: "transparent",
    textStyle: { fontFamily: "Barlow", color: CHART.text, fontSize: 16 },
    grid: { left: 70, right: 28, top: 48, bottom: longNames ? 90 : 44 },
    tooltip: {
      trigger: "item",
      backgroundColor: "#1a1a1a",
      borderColor: CHART.axis,
      textStyle: { color: CHART.strong, fontFamily: "Barlow", fontSize: 17 },
    },
    // A number axis labelled with versions (version i sits at x = i), rather than a
    // category axis: it allows positions between versions, for the change-point lines and
    // for spreading each version's runs a little sideways so they don't hide each other.
    xAxis: {
      type: "value",
      min: -0.5,
      max: versions.length - 0.5,
      splitLine: { show: false },
      axisLine: { lineStyle: { color: CHART.axis } },
      axisTick: { customValues: atVersions, lineStyle: { color: CHART.axis } },
      axisLabel: {
        customValues: atVersions,
        color: CHART.strong,
        fontFamily: "JetBrains Mono",
        fontSize: 16,
        rotate: longNames ? 20 : 0,
        formatter: (x: number) => versions[x] ?? "",
      },
    },
    yAxis: {
      type: "value",
      name: unit,
      nameTextStyle: { color: CHART.text, fontSize: 16, align: "right" },
      scale: true, // start near the data, not at zero, so differences are visible
      // Keep the axis at the left edge; by default it sits at x = 0, which is the first version.
      axisLine: { onZero: false, show: false },
      splitLine: { lineStyle: { color: CHART.grid } },
      axisLabel: { color: CHART.text, fontSize: 16 },
    },
    series: [
      {
        name: "run",
        type: "scatter",
        symbolSize: 9,
        itemStyle: { color: CHART.runs },
        data: arms.flatMap((a, i) => a.values.map((v, k) => [i + spread(k, a.values.length), v])),
        tooltip: { formatter: (p: any) => `<b>${versions[Math.round(p.value[0])]}</b><br/>one run: ${p.value[1].toFixed(1)} ${unit}` },
      },
      {
        name: "95% range",
        type: "custom",
        renderItem: (_params: any, api: any) => {
          const [x, low, high] = [api.value(0), api.value(1), api.value(2)];
          const top = api.coord([x, high]);
          const bottom = api.coord([x, low]);
          const half = 7;
          const style = { stroke: CHART.range, lineWidth: 2 };
          return {
            type: "group",
            children: [
              { type: "line", shape: { x1: top[0], y1: top[1], x2: bottom[0], y2: bottom[1] }, style },
              { type: "line", shape: { x1: top[0] - half, y1: top[1], x2: top[0] + half, y2: top[1] }, style },
              { type: "line", shape: { x1: bottom[0] - half, y1: bottom[1], x2: bottom[0] + half, y2: bottom[1] }, style },
            ],
          };
        },
        data: arms.flatMap((a, i) => (a.low === null || a.high === null ? [] : [[i, a.low, a.high]])),
        encode: { x: 0, y: [1, 2] }, // both ends count when the y axis picks its range
        tooltip: { formatter: (p: any) => `<b>${versions[p.value[0]]}</b><br/>95% range: ${p.value[1].toFixed(1)} to ${p.value[2].toFixed(1)} ${unit}` },
        z: 2,
      },
      {
        name: "average",
        type: "line",
        symbol: "diamond",
        symbolSize: 12,
        lineStyle: { color: CHART.mean, width: 3 },
        itemStyle: { color: CHART.mean },
        data: arms.map((a, i) => [i, a.mean]),
        tooltip: { formatter: (p: any) => `<b>${versions[p.dataIndex]}</b><br/>average of ${arms[p.dataIndex].n} runs: ${p.value[1].toFixed(1)} ${unit}` },
        markLine: {
          symbol: "none",
          silent: true,
          lineStyle: { color: CHART.change, type: "dashed", width: 2 },
          label: {
            position: "end",
            formatter: (p: any) => p.name,
            color: "#000",
            backgroundColor: CHART.change,
            padding: [3, 7],
            fontWeight: 700,
            fontSize: 16,
          },
          // Between the last version of the old level and the first of the new one;
          // on the version itself when the step happened inside its runs.
          data: changePoints.map((cp) => ({
            name: `${cp.change_pct > 0 ? "+" : ""}${cp.change_pct.toFixed(1)}%`,
            xAxis: versions.indexOf(cp.arm) - (cp.inside_a_version ? 0 : 0.5),
          })),
        },
        z: 3,
      },
    ],
  };

  return <ReactECharts option={option} style={{ height: 420 }} notMerge />;
}

// Runs of one version spread over a small sideways band (-0.15 to +0.15), in order.
function spread(k: number, n: number) {
  return n <= 1 ? 0 : -0.15 + (0.3 * k) / (n - 1);
}
