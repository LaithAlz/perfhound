import { AppShell, Box, Group, NavLink, Stack, Text, Title } from "@mantine/core";
import { NavLink as RouterLink, Navigate, Route, Routes, useLocation } from "react-router-dom";

import { Bisect } from "./pages/Bisect";
import { History } from "./pages/History";
import { GREEN } from "./theme";

// The four pages (D91). Pages not built yet say so.
const PAGES = [
  { path: "/history", label: "vLLM history", hint: "versions over time", element: <History /> },
  { path: "/bisect", label: "Bisect", hint: "finding the one commit", element: <Bisect /> },
  { path: "/games", label: "Games", hint: "frame times", element: <Soon what="games" /> },
  { path: "/ask", label: "Ask", hint: "questions in plain English", element: <Soon what="ask" /> },
];

function Soon({ what }: { what: string }) {
  return <Text c="dimmed">The {what} page is next.</Text>;
}

export function App() {
  const { pathname } = useLocation();

  return (
    <AppShell header={{ height: 64 }} navbar={{ width: 260, breakpoint: "sm" }} padding="xl">
      <AppShell.Header px="lg" style={{ borderBottom: `2px solid ${GREEN}` }}>
        <Group h="100%" gap="sm">
          <span style={{ width: 14, height: 14, background: GREEN }} />
          <Title order={3} fw={800} style={{ letterSpacing: "0.02em" }}>
            perf<span style={{ color: GREEN }}>hound</span>
          </Title>
          <span className="eyebrow">performance data platform</span>
        </Group>
      </AppShell.Header>

      <AppShell.Navbar py="md">
        <Stack gap={4}>
          {PAGES.map((p) => (
            <NavLink
              key={p.path}
              component={RouterLink}
              to={p.path}
              label={p.label}
              description={p.hint}
              active={pathname.startsWith(p.path)}
              className="nav-link"
              styles={{ label: { fontSize: 17, fontWeight: 600 }, description: { fontSize: 14 } }}
            />
          ))}
        </Stack>
      </AppShell.Navbar>

      <AppShell.Main>
        <Box maw={1400}>
          <Routes>
            {PAGES.map((p) => <Route key={p.path} path={p.path} element={p.element} />)}
            <Route path="*" element={<Navigate to="/history" replace />} />
          </Routes>
        </Box>
      </AppShell.Main>
    </AppShell>
  );
}
