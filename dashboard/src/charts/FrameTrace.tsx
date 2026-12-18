import type { EChartsOption } from "echarts";
import ReactECharts from "echarts-for-react";

import type { Frames } from "../api";
import { CHART } from "../theme";

// One capture, frame by frame (D100): how long each frame took, through the recording.
//   green line    frame time in ms (lower is smoother; 16.7 ms = 60 fps)
//   grey shading  loading and warm-up, cut by auto-trim (D81); not in the metrics
//   red dots      stutters: a frame over 2x the median of the 20 before it (D77)
export function FrameTrace({ frames }: { frames: Frames }) {
  // Time at the start of each frame, in seconds, so the x axis reads like a recording.
  const at: number[] = [];
  let t = 0;
  for (const ms of frames.frame_ms) {
    at.push(t);
    t += ms / 1000;
  }
  const cut = frames.trim_start_frame > 0 ? at[frames.trim_start_frame] : null;
  // Scale to the gameplay (stutters included): the cut loading frames can be 20x slower and
  // would flatten everything else. They run off the top, inside the shaded "cut" area.
  const top = Math.ceil(Math.max(...frames.frame_ms.slice(frames.trim_start_frame)) * 1.15);

  const option: EChartsOption = {
    backgroundColor: "transparent",
    textStyle: { fontFamily: "Barlow", color: CHART.text, fontSize: 16 },
    grid: { left: 64, right: 28, top: 40, bottom: 52 },
    tooltip: {
      trigger: "axis",
      backgroundColor: "#1a1a1a",
      borderColor: CHART.axis,
      textStyle: { color: CHART.strong, fontFamily: "Barlow", fontSize: 17 },
      formatter: (ps: any) => {
        const p = ps[0];
        const ms = p.value[1];
        return `${p.value[0].toFixed(2)} s, frame ${p.dataIndex}<br/>${ms.toFixed(2)} ms (${(1000 / ms).toFixed(0)} fps)`;
      },
    },
    xAxis: {
      type: "value",
      name: "seconds into the capture",
      nameLocation: "middle",
      nameGap: 30,
      max: Math.ceil(t),
      splitLine: { show: false },
      axisLine: { lineStyle: { color: CHART.axis } },
      axisLabel: { color: CHART.text, fontSize: 15 },
    },
    yAxis: {
      type: "value",
      name: "ms per frame",
      nameTextStyle: { color: CHART.text, fontSize: 15, align: "left" },
      min: 0,
      max: top,
      splitLine: { lineStyle: { color: CHART.grid } },
      axisLabel: { color: CHART.text, fontSize: 15 },
    },
    series: [
      {
        name: "frame time",
        type: "line",
        showSymbol: false,
        sampling: "lttb", // keeps the spikes when there are more frames than pixels
        lineStyle: { color: CHART.mean, width: 1.5 },
        data: frames.frame_ms.map((ms, i) => [at[i], ms]),
        markArea: cut === null ? undefined : {
          silent: true,
          itemStyle: { color: "rgba(255, 255, 255, 0.06)" },
          label: { color: CHART.text, fontSize: 15, position: "insideTop" },
          data: [[{ name: "loading and warm-up: cut", xAxis: 0 }, { xAxis: cut }]],
        },
      },
      {
        name: "stutter",
        type: "scatter",
        symbolSize: 10,
        itemStyle: { color: CHART.worse },
        data: frames.stutters.map((i) => [at[i], frames.frame_ms[i]]),
        tooltip: { trigger: "item", formatter: (p: any) => `stutter at ${p.value[0].toFixed(2)} s<br/>${p.value[1].toFixed(1)} ms` },
        z: 3,
      },
    ],
  };

  return <ReactECharts option={option} style={{ height: 360 }} notMerge />;
}
