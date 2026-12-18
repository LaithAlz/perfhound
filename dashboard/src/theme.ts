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

// Mantine reads these in the dark scheme: 0 text, 2 dimmed text, 3 placeholders, 4 borders,
// 6 inputs and cards, 7 the page. All text is white or nearly (secondary text 16:1 on the
// cards): grey on black reads poorly, so the hierarchy comes from size and weight instead.
const dark: MantineColorsTuple = [
  "#ffffff", "#ffffff", "#f7f7f7", "#b4b4b4", "#3a3a3a",
  "#2a2a2a", "#161616", "#000000", "#000000", "#000000",
];

export const theme = createTheme({
  primaryColor: "green",
  primaryShade: { light: 7, dark: 6 },
  colors: { green, dark },
  fontFamily: "Barlow, system-ui, sans-serif",
  fontFamilyMonospace: "'JetBrains Mono', ui-monospace, monospace",
  // Two steps bigger than Mantine's defaults everywhere: easy to read on a wide screen.
  fontSizes: { xs: "15px", sm: "17px", md: "19px", lg: "21px", xl: "24px" },
  headings: {
    fontFamily: "Barlow, system-ui, sans-serif",
    fontWeight: "700",
    sizes: {
      h1: { fontSize: "46px", lineHeight: "1.1" },
      h2: { fontSize: "34px", lineHeight: "1.15" },
      h3: { fontSize: "27px", lineHeight: "1.2" },
      h4: { fontSize: "22px", lineHeight: "1.25" },
    },
  },
  defaultRadius: 0,
  // Filled badges and buttons pick black or white text by their colour: black on the green
  // and the red, which white text failed (about 2.5:1).
  autoContrast: true,
  luminanceThreshold: 0.3,
  black: "#000000",
});

// Chart colours that read on the black background.
export const CHART = {
  text: "#ededed",
  strong: "#ffffff",
  grid: "#2a2a2a",
  axis: "#4a4a4a",
  muted: "#a8a8a8", // skipped commits, the halfway line
  panel: "#121212",
  runs: "rgba(236, 236, 236, 0.45)",
  mean: GREEN,
  range: "rgba(118, 185, 0, 0.55)",
  change: "#f5a623",
  better: GREEN,
  worse: "#ff5a4e",
};
