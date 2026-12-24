import { HashRouter, Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "./components/AppShell";
import { useJson } from "./lib/data";
import type { Manifest } from "./lib/types";
import { DocPage } from "./pages/DocPage";
import { HomePage } from "./pages/HomePage";
import { LeaderboardPage } from "./pages/LeaderboardPage";
import { PoolsPage } from "./pages/PoolsPage";
import { ProbesPage } from "./pages/ProbesPage";
import { WhiteboxPage } from "./pages/WhiteboxPage";

export function App() {
  const { data: manifest } = useJson<Manifest>("manifest.json");

  return (
    <HashRouter>
      <AppShell manifest={manifest}>
        <Routes>
          <Route path="/" element={<HomePage manifest={manifest} />} />
          <Route path="/leaderboard" element={<LeaderboardPage manifest={manifest} />} />
          <Route path="/probes" element={<ProbesPage manifest={manifest} />} />
          <Route path="/pools" element={<PoolsPage manifest={manifest} />} />
          <Route path="/whitebox" element={<WhiteboxPage manifest={manifest} />} />
          <Route path="/docs/background" element={<DocPage slug="background" />} />
          <Route path="/docs/rubrics" element={<DocPage slug="rubrics" />} />
          <Route path="/docs/roadmap" element={<DocPage slug="roadmap" />} />
          <Route path="/docs/references" element={<DocPage slug="references" />} />
          <Route path="*" element={<Navigate to="/" replace />} />
        </Routes>
      </AppShell>
    </HashRouter>
  );
}
