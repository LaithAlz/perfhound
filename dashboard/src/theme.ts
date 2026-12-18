// The look (D95): black, with a green accent and a squared DIN-style font, in the spirit of
// NVIDIA's developer tools. Inspired by, not copied: no logo or NVIDIA name, and the free
// font Barlow instead of NVIDIA's own licensed typeface.
import "@fontsource/barlow/400.css";
import "@fontsource/barlow/500.css";
import "@fontsource/barlow/600.css";
import "@fontsource/barlow/700.css";
import "@fontsource/barlow/800.css";
import "@fontsource/jetbrains-mono/400.css";
import "@fontsource/jetbrains-mono/600.css";

import { createTheme, type MantineColorsTuple } from "@mantine/core";

export const GREEN = "#76b900";

// Ten shades from light to dark; shade 6 is the accent itself.
const green: MantineColorsTuple = [
  "#f3fae6", "#e3f2c7", "#cbe697", "#b0d961", "#97cd36",
  "#85c41a", "#76b900", "#669f00", "#568600", "#456b00",
];

// Mantine reads these in the dark scheme: 0 text, 2 dimmed text, 4 borders,
// 6 inputs and cards, 7 the page. Pushed towards true black.
const dark: MantineColorsTuple = [
  "#ececec", "#c4c4c4", "#9a9a9a", "#6a6a6a", "#2c2c2c",
  "#222222", "#141414", "#060606", "#030303", "#000000",
];

export const theme = createTheme({
  primaryColor: "green",
  primaryShade: { light: 7, dark: 6 },
  colors: { green, dark },
  fontFamily: "Barlow, system-ui, sans-serif",
  fontFamilyMonospace: "'JetBrains Mono', ui-monospace, monospace",
  // One step bigger than Mantine's defaults everywhere: easier to read on a wide screen.
  fontSizes: { xs: "13px", sm: "15px", md: "17px", lg: "19px", xl: "22px" },
  headings: {
    fontFamily: "Barlow, system-ui, sans-serif",
    fontWeight: "700",
    sizes: {
      h1: { fontSize: "40px", lineHeight: "1.1" },
      h2: { fontSize: "30px", lineHeight: "1.15" },
      h3: { fontSize: "24px", lineHeight: "1.2" },
      h4: { fontSize: "20px", lineHeight: "1.25" },
    },
  },
  defaultRadius: 0,
  black: "#000000",
});

// Chart colours that read on the black background.
export const CHART = {
  text: "#9a9a9a",
  strong: "#ececec",
  grid: "#1f1f1f",
  runs: "rgba(236, 236, 236, 0.45)",
  mean: GREEN,
  range: "rgba(118, 185, 0, 0.55)",
  change: "#f5a623",
  better: GREEN,
  worse: "#ff5a4e",
};
