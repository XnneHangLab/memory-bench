import { ReactNode, useEffect, useState } from "react";
import { Link, useLocation } from "react-router-dom";
import type { Manifest } from "../lib/types";

interface AppShellProps {
  manifest: Manifest | null;
  children: ReactNode;
}

export function AppShell({ manifest, children }: AppShellProps) {
  const { pathname, search } = useLocation();
  const [theme, setTheme] = useState<"light" | "dark">("light");

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
  }, [theme]);

  const activeBoard = manifest?.boards[0];
  const badgeText = activeBoard ? `${activeBoard.version} · 评测工作台` : "v0.8 · 工作台";

  const isTopicSuite = pathname.startsWith("/probes") || pathname.startsWith("/pools");
  const isBoardSuite = pathname.startsWith("/leaderboard") || pathname.startsWith("/whitebox");

  return (
    <>
      <header className="site-header">
        <Link className="brand" to="/">
          <img className="brand-icon" src="./assets/memu-icon.png" alt="" />
          Companion Memory
        </Link>
        <div className="header-links">
          <Link to="/" className={pathname === "/" ? "active" : ""}>
            序章
          </Link>
          <Link to="/docs/background" className={pathname === "/docs/background" ? "active" : ""}>
            项目背景
          </Link>
          <Link to="/probes" className={isTopicSuite ? "active" : ""}>
            题库与抽屉
          </Link>
          <Link to="/docs/rubrics" className={pathname === "/docs/rubrics" ? "active" : ""}>
            评分与 Rubrics
          </Link>
          <Link to="/leaderboard" className={isBoardSuite ? "active" : ""}>
            跑分榜
          </Link>
          <Link to="/docs/roadmap" className={pathname === "/docs/roadmap" ? "active" : ""}>
            Roadmap
          </Link>
          <Link to="/docs/references" className={pathname === "/docs/references" ? "active" : ""}>
            Bench 参考
          </Link>
          <a href="https://github.com/XnneHangLab/memory-bench" target="_blank" rel="noopener noreferrer">
            GitHub ↗
          </a>
          <button
            type="button"
            className="theme-btn"
            aria-pressed={theme === "dark"}
            onClick={() => setTheme((t) => (t === "light" ? "dark" : "light"))}
          >
            {theme === "dark" ? "浅色模式" : "深色模式"}
          </button>
          <span className="badge">{badgeText}</span>
        </div>
      </header>

      <div className="layout">
        <aside className="sidebar" aria-label="文档与工作台导航">
          <Link to="/" className={`nav-item ${pathname === "/" ? "active" : ""}`}>
            📖 序章：为什么重做
          </Link>
          <Link to="/docs/background" className={`nav-item ${pathname === "/docs/background" ? "active" : ""}`}>
            🧭 项目背景（三池设计）
          </Link>

          <Link to="/probes" className={`nav-item ${pathname === "/probes" ? "active" : ""}`}>
            🗂️ 题库：按 Topic 查题
          </Link>
          <div className="nav-sub">
            <Link to="/probes" className={pathname === "/probes" && !search ? "active" : ""}>
              Probe → Oracle 总索引
            </Link>
            {(manifest?.topics ?? []).map((t) => (
              <Link
                key={t.id}
                to={`/pools?pool=${encodeURIComponent(t.id)}`}
                className={pathname === "/pools" && search.includes(`pool=${t.id}`) ? "active" : ""}
              >
                {t.kind === "pool" ? `第三池 · ${t.label}` : `${t.label} 存根池`}
              </Link>
            ))}
          </div>

          <Link to="/docs/rubrics" className={`nav-item ${pathname === "/docs/rubrics" ? "active" : ""}`}>
            📐 评分标准与 Rubrics
          </Link>

          <Link to="/leaderboard" className={`nav-item ${pathname === "/leaderboard" ? "active" : ""}`}>
            🏆 跑分榜：Leaderboard
          </Link>
          <div className="nav-sub">
            <Link to="/leaderboard" className={pathname === "/leaderboard" ? "active" : ""}>
              总榜与 Token 账单
            </Link>
            <Link to="/whitebox" className={pathname === "/whitebox" ? "active" : ""}>
              白盒记忆 X 光审计
            </Link>
          </div>

          <Link to="/docs/roadmap" className={`nav-item ${pathname === "/docs/roadmap" ? "active" : ""}`}>
            🗺️ 路线图：Roadmap
          </Link>
          <Link to="/docs/references" className={`nav-item ${pathname === "/docs/references" ? "active" : ""}`}>
            📚 行业 Bench 参考
          </Link>
        </aside>

        <main className="main">{children}</main>
      </div>
    </>
  );
}
