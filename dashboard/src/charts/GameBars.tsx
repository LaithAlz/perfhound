import type { EChartsOption } from "echarts";
import ReactECharts from "echarts-for-react";

import type { GameStudy } from "../api";
import { CHART, GREEN } from "../theme";

// Setups side by side (D100), one row each, baseline on top:
//   bright bar   average fps (the mean over captures)
//   dark bar     1% low, average of the worst 1% of frames, when the captures are long enough
//   white dots   each capture on its own (one capture is one measurement, D82)
const LOW = "#cbe697";

export function GameBars({ study }: { study: GameStudy }) {
  const setups = study.setups.map((s) => s.setup);
  const mean = (values: number[]) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : null);
  const per = (metric: string) => study.setups.map((s) => s.captures.map((c) => c.metrics[metric]).filter((v) => v !== undefined));
  const avg = per("avg_fps");
  const low = per("low1_avg_fps");
  const hasLows = low.some((v) => v.length > 0);

  const option: EChartsOption = {
    backgroundColor: "transparent",
    textStyle: { fontFamily: "Barlow", color: CHART.text, fontSize: 16 },
    grid: { left: 24, right: 48, top: 36, bottom: 36, containLabel: true },
    legend: { top: 0, right: 0, textStyle: { color: CHART.text, fontSize: 15 }, itemWidth: 14, itemHeight: 10 },
    tooltip: {
      trigger: "item",
      backgroundColor: "#1a1a1a",
      borderColor: CHART.axis,
      textStyle: { color: CHART.strong, fontFamily: "Barlow", fontSize: 17 },
    },
    yAxis: {
      type: "category",
      data: setups,
      inverse: true, // baseline at the top
      axisLine: { lineStyle: { color: CHART.axis } },
      axisLabel: { color: CHART.strong, fontSize: 16, width: 320, overflow: "truncate" },
    },
    xAxis: {
      type: "value",
      name: "fps",
      nameTextStyle: { color: CHART.text },
      splitLine: { lineStyle: { color: CHART.grid } },
      axisLabel: { color: CHART.text, fontSize: 15 },
    },
    series: [
      {
        name: "average fps",
        type: "bar",
        barGap: "15%",
        itemStyle: { color: GREEN },
        label: { show: true, position: "right", color: CHART.strong, formatter: (p: any) => p.value?.toFixed(1) ?? "" },
        data: avg.map(mean),
        tooltip: { formatter: (p: any) => `<b>${p.name}</b><br/>average fps: ${p.value.toFixed(1)} over ${avg[p.dataIndex].length} capture(s)` },
      },
      ...(hasLows
        ? [{
            name: "1% low",
            type: "bar" as const,
            itemStyle: { color: LOW },
            label: { show: true, position: "right" as const, color: CHART.text, formatter: (p: any) => p.value?.toFixed(1) ?? "" },
            data: low.map(mean),
            tooltip: { formatter: (p: any) => `<b>${p.name}</b><br/>1% low (avg of worst): ${p.value?.toFixed(1)}` },
          }]
        : []),
      {
        name: "one capture",
        type: "scatter",
        symbolSize: 9,
        itemStyle: { color: "#fff", borderColor: "#000", borderWidth: 1 },
        data: avg.flatMap((values, i) => values.map((v) => [v, i])),
        tooltip: { formatter: (p: any) => `<b>${setups[p.value[1]]}</b><br/>one capture: ${p.value[0].toFixed(1)} fps` },
        z: 3,
      },
    ],
  };

  return <ReactECharts option={option} style={{ height: 90 + 70 * setups.length }} notMerge />;
}
