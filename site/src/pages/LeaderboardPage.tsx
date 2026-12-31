import { useMemo, useState } from "react";
import { Link, useSearchParams } from "react-router-dom";
import { BarCharts, ChartBarItem } from "../components/BarCharts";
import { safeShardStem, useJson } from "../lib/data";
import type { AdapterSummary, BoardSummary, Manifest } from "../lib/types";

type SortKey = "default" | "p" | "n" | "tok" | "strict";

interface LeaderboardPageProps {
  manifest: Manifest | null;
}

function defaultCfgTag(adapter: string, meta: Record<string, unknown>): string {
  switch (adapter) {
    case "mem0":
      return `top_k=${String(meta.mem0_top_k ?? 20)}`;
    case "memu":
      return `top_k=${String(meta.memu_retrieve_top_k ?? 5)}`;
    case "memu-py": {
      if (meta.memu_py_route_intention === false && meta.memu_py_sufficiency_check === false) {
        return "pure-rag";
      }
      if (meta.memu_py_route_intention === false) {
        return "always-retrieve";
      }
      return `top_k=${String(meta.memu_py_top_k ?? 5)}/层`;
    }
    case "memsearch":
      return `top_k=${String(meta.memsearch_top_k ?? 10)}`;
    case "lcm-x":
      return `limit=${String(meta.lcmx_recall_limit ?? 8)}`;
    case "hindsight":
      return `${String(meta.hindsight_recall_max_tokens ?? 4096)} tok`;
    case "mirix":
      return `limit=${String(meta.mirix_retrieve_limit ?? 10)}`;
    default:
      return "default";
  }
}

export function LeaderboardPage({ manifest }: LeaderboardPageProps) {
  const [searchParams, setSearchParams] = useSearchParams();
  const boards = manifest?.boards ?? [];
  const selectedId = searchParams.get("board") || boards[0]?.board_id || null;
  const activeMeta = boards.find((b) => b.board_id === selectedId) ?? boards[0] ?? null;

  const { data: summary, loading, error } = useJson<BoardSummary>(
    activeMeta ? `boards/${safeShardStem(activeMeta.board_id)}/summary.json` : null
  );

  const bm25TargetId =
    summary?.bm25_companion_board_id && summary.bm25_companion_board_id !== activeMeta?.board_id
      ? summary.bm25_companion_board_id
      : null;
  const { data: bm25Summary } = useJson<BoardSummary>(
    bm25TargetId ? `boards/${safeShardStem(bm25TargetId)}/summary.json` : null
  );

  const alwaysRetTargetId =
    summary && activeMeta && !summary.version.endsWith("-always-retrieve") && !summary.version.endsWith("-pure-rag")
      ? boards.find((b) => b.version === `${summary.version}-always-retrieve` && b.topic === activeMeta.topic)?.board_id ?? null
      : null;
  const pureRagTargetId =
    summary && activeMeta && !summary.version.endsWith("-always-retrieve") && !summary.version.endsWith("-pure-rag")
      ? boards.find((b) => b.version === `${summary.version}-pure-rag` && b.topic === activeMeta.topic)?.board_id ?? null
      : null;
  const { data: alwaysRetSummary } = useJson<BoardSummary>(
    alwaysRetTargetId ? `boards/${safeShardStem(alwaysRetTargetId)}/summary.json` : null
  );
  const { data: pureRagSummary } = useJson<BoardSummary>(
    pureRagTargetId ? `boards/${safeShardStem(pureRagTargetId)}/summary.json` : null
  );

  const [showBm25, setShowBm25] = useState(true);
  const [showMemuPyAblation, setShowMemuPyAblation] = useState(true);
  const [sortKey, setSortKey] = useState<SortKey>("default");
  const [sortAsc, setSortAsc] = useState(false);

  const rows = useMemo(() => {
    if (!summary) return [];
    const list: Array<{ display: string; base: string; tag: string; r: AdapterSummary; boardId: string }> = [];
    const bm25ByAd = new Map((bm25Summary?.results ?? []).map((x) => [x.adapter, x]));
    const alwaysRetMemuPy = alwaysRetSummary?.results.find((x) => x.adapter === "memu-py");
    const pureRagMemuPy = pureRagSummary?.results.find((x) => x.adapter === "memu-py");

    for (const r of summary.results) {
      const isBm25Board = summary.version.endsWith("-bm25") && (r.adapter === "memu" || r.adapter === "mirix");
      const isAlwaysRetBoard = summary.version.endsWith("-always-retrieve") && r.adapter === "memu-py";
      const isPureRagBoard = summary.version.endsWith("-pure-rag") && r.adapter === "memu-py";
      const display = isBm25Board
        ? `${r.adapter}[cn-bm25]`
        : isAlwaysRetBoard
          ? `${r.adapter}[always-retrieve]`
          : isPureRagBoard
            ? `${r.adapter}[pure-rag]`
            : r.adapter;
      const tag = isBm25Board
        ? "cn-bm25"
        : isAlwaysRetBoard
          ? "always-retrieve"
          : isPureRagBoard
            ? "pure-rag"
            : defaultCfgTag(r.adapter, summary.meta);
      list.push({
        display,
        base: r.adapter,
        tag,
        r,
        boardId: summary.board_id,
      });
      if (showBm25 && bm25Summary && (r.adapter === "memu" || r.adapter === "mirix")) {
        const br = bm25ByAd.get(r.adapter);
        if (br) {
          list.push({
            display: `${r.adapter}[cn-bm25]`,
            base: r.adapter,
            tag: "cn-bm25",
            r: br,
            boardId: bm25Summary.board_id,
          });
        }
      }
      if (showMemuPyAblation && r.adapter === "memu-py") {
        if (alwaysRetSummary && alwaysRetMemuPy) {
          list.push({
            display: "memu-py[always-retrieve]",
            base: "memu-py",
            tag: "always-retrieve",
            r: alwaysRetMemuPy,
            boardId: alwaysRetSummary.board_id,
          });
        }
        if (pureRagSummary && pureRagMemuPy) {
          list.push({
            display: "memu-py[pure-rag]",
            base: "memu-py",
            tag: "pure-rag",
            r: pureRagMemuPy,
            boardId: pureRagSummary.board_id,
          });
        }
      }
    }

    if (sortKey === "default") return list;
    const sorted = [...list].sort((a, b) => {
      const pA = Number(a.r.scores.P_overall ?? a.r.scores.P_story ?? 0);
      const pB = Number(b.r.scores.P_overall ?? b.r.scores.P_story ?? 0);
      const nA = Number(a.r.scores.N_composite ?? 0);
      const nB = Number(b.r.scores.N_composite ?? 0);
      const tA = Number(a.r.performance.avg_billed_context_tokens ?? 0);
      const tB = Number(b.r.performance.avg_billed_context_tokens ?? 0);
      const sA = Number(a.r.scores.strict_pass_rate ?? 0);
      const sB = Number(b.r.scores.strict_pass_rate ?? 0);
      let diff = 0;
      if (sortKey === "p") diff = pA - pB;
      else if (sortKey === "n") diff = nA - nB;
      else if (sortKey === "tok") diff = tA - tB;
      else if (sortKey === "strict") diff = sA - sB;
      return sortAsc ? diff : -diff;
    });
    return sorted;
  }, [summary, bm25Summary, alwaysRetSummary, pureRagSummary, showBm25, showMemuPyAblation, sortKey, sortAsc]);

  const chartItems: ChartBarItem[] = useMemo(() => {
    return rows
      .filter((x) => !["no-memory", "full-history", "oracle"].includes(x.base))
      .map((x) => ({
        name: x.display,
        base: x.base,
        tag: x.tag,
        p: Number(x.r.scores.P_overall ?? x.r.scores.P_story ?? 0),
        n: Number(x.r.scores.N_composite ?? 0),
        tok: Number(x.r.performance.avg_billed_context_tokens ?? 0),
      }))
      .sort((a, b) => b.p - a.p || a.n - b.n);
  }, [rows]);

  const matrixTopics = useMemo(() => {
    if (!summary) return [];
    const seen = new Set<string>();
    const out: string[] = [];
    for (const t of summary.mix_plan.topics ?? []) {
      if (summary.results.some((r) => r.topic_matrix?.[t])) {
        seen.add(t);
        out.push(t);
      }
    }
    for (const r of summary.results) {
      for (const t of Object.keys(r.topic_matrix ?? {})) {
        if (!seen.has(t)) {
          seen.add(t);
          out.push(t);
        }
      }
    }
    return out;
  }, [summary]);

  const hasMixed = Boolean(summary?.results.some((r) => r.mixed_summary));
  const topicLabel = (id: string) => manifest?.topics.find((t) => t.id === id)?.label ?? id;

  const oracleP = Number(
    summary?.results.find((r) => r.adapter === "oracle")?.scores.P_overall ??
      summary?.results.find((r) => r.adapter === "oracle")?.scores.P_story ??
      95.2
  );
  const fullP = Number(
    summary?.results.find((r) => r.adapter === "full-history")?.scores.P_overall ??
      summary?.results.find((r) => r.adapter === "full-history")?.scores.P_story ??
      91.3
  );

  const toggleSort = (key: SortKey) => {
    if (sortKey === key) {
      setSortAsc((a) => !a);
    } else {
      setSortKey(key);
      setSortAsc(key === "n" || key === "tok");
    }
  };

  return (
    <div>
      <section className="section-block">
        <p className="eyebrow">LEADERBOARD · 跑分总榜</p>
        <h1>
          效果（<span>P / N</span>）与实测召回 Token 账单
        </h1>
        <p className="lead">
          主榜直接采用各框架<strong>源码出厂默认配置</strong>，同场固定底座模型与零角色卡提示词；切换下方榜单版本时，图表与能力列自适应展示。
        </p>

        <div className="filter-bar">
          <div className="filter-group" style={{ flex: 1 }}>
            <label htmlFor="lb-select" style={{ fontWeight: 650, fontSize: "0.86rem" }}>
              切换版本归档：
            </label>
            <select
              id="lb-select"
              className="search-input"
              style={{ maxWidth: 460 }}
              value={activeMeta?.board_id ?? ""}
              onChange={(e) => setSearchParams({ board: e.target.value })}
            >
              {boards.map((b) => (
                <option key={b.board_id} value={b.board_id}>
                  {b.label}
                </option>
              ))}
            </select>
          </div>
          <div className="filter-group">
            {bm25Summary && (
              <button
                type="button"
                className="tab-btn"
                aria-pressed={showBm25}
                onClick={() => setShowBm25((v) => !v)}
              >
                同屏对比 [cn-bm25]
              </button>
            )}
            {(alwaysRetSummary || pureRagSummary) && (
              <button
                type="button"
                className="tab-btn"
                aria-pressed={showMemuPyAblation}
                onClick={() => setShowMemuPyAblation((v) => !v)}
              >
                同屏对比 [memu-py 消融]
              </button>
            )}
            <Link className="btn" to={`/whitebox?board=${encodeURIComponent(activeMeta?.board_id ?? "")}`}>
              🔬 白盒审计
            </Link>
            <Link className="btn" to="/probes">
              🗂️ 进题库抽屉看逐题 QA
            </Link>
          </div>
        </div>

        <details style={{ marginBottom: 14 }}>
          <summary style={{ cursor: "pointer", fontWeight: 600, color: "var(--accent)" }}>
            查看各代 Epoch 演进说明（Epoch 0 → Epoch 3）
          </summary>
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>Epoch</th>
                  <th>版本 / 状态</th>
                  <th>核心考验</th>
                  <th>说明</th>
                </tr>
              </thead>
              <tbody>
                {(manifest?.epochs ?? []).map((ep) => (
                  <tr key={ep.epoch}>
                    <th>Epoch {ep.epoch}</th>
                    <td>
                      <code>{ep.version}</code>（{ep.status === "published" ? "已发榜" : "语料已入库"}）
                    </td>
                    <td>
                      <strong>{ep.title}</strong>
                      <br />
                      <small style={{ color: "var(--muted)" }}>{ep.focus}</small>
                    </td>
                    <td>{ep.summary}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>

        {loading && <p className="notice">正在加载榜单摘要…</p>}
        {error && <p className="notice">加载失败：{error}</p>}

        {summary && (
          <>
            <div className="notice">
              <strong>{summary.label}：</strong>{" "}
              <code>
                {String(summary.meta.answer_provider ?? "")}/{String(summary.meta.answer_model ?? "")}
              </code>{" "}
              · 前置人设 <code>None</code> · 节点数{" "}
              <code>{summary.mix_plan.pool_counts?.total_sessions ?? "-"}</code> 场{" "}
              {summary.mix_plan.mix_health?.global && (
                <span className={`pill ${summary.mix_plan.mix_health.global.meets_node_target ? "pill-good" : "pill-warn"}`}>
                  {summary.mix_plan.mix_health.global.node_ratio_str}（轮次{" "}
                  {summary.mix_plan.mix_health.global.turn_noise_share_pct}% / Token{" "}
                  {summary.mix_plan.mix_health.global.token_noise_share_pct}%）
                </span>
              )}
            </div>

            <BarCharts items={chartItems} oracleP={oracleP} fullP={fullP} />

            <h2>主榜成绩（点击表头排序，点方案名看白盒产物）</h2>
            <div className="table-wrap">
              <table>
                <thead>
                  <tr>
                    <th>方案</th>
                    <th>
                      <button type="button" className="sort-btn" onClick={() => toggleSort("p")}>
                        P · Positive {sortKey === "p" ? (sortAsc ? "↑" : "↓") : "↕"}
                      </button>
                    </th>
                    <th>
                      <button type="button" className="sort-btn" onClick={() => toggleSort("n")}>
                        N · Negative {sortKey === "n" ? (sortAsc ? "↑" : "↓") : "↕"}
                      </button>
                    </th>
                    <th>
                      <button type="button" className="sort-btn" onClick={() => toggleSort("tok")}>
                        平均召回 Token {sortKey === "tok" ? (sortAsc ? "↑" : "↓") : "↕"}
                      </button>
                    </th>
                    <th>
                      <button type="button" className="sort-btn" onClick={() => toggleSort("strict")}>
                        严格满分率 {sortKey === "strict" ? (sortAsc ? "↑" : "↓") : "↕"}
                      </button>
                    </th>
                    <th>写入耗时 / 检索 p50</th>
                  </tr>
                </thead>
                <tbody>
                  {rows.map((row) => {
                    const pVal = Number(row.r.scores.P_overall ?? row.r.scores.P_story ?? 0);
                    const nVal = Number(row.r.scores.N_composite ?? 0);
                    const tok = row.r.performance.avg_billed_context_tokens;
                    const strict = Number(row.r.scores.strict_pass_rate ?? 0);
                    return (
                      <tr key={row.display}>
                        <th>
                          <Link to={`/whitebox?board=${encodeURIComponent(row.boardId)}&adapter=${encodeURIComponent(row.base)}`}>
                            <code>{row.display}</code>
                          </Link>
                        </th>
                        <td>
                          <span className="metric-val">{pVal.toFixed(1)}</span>
                          <div className="bar-track">
                            <div className="bar-fill-p" style={{ width: `${Math.min(100, Math.max(0, pVal))}%` }} />
                          </div>
                        </td>
                        <td>
                          <span className="metric-val">{nVal.toFixed(1)}</span>
                          <div className="bar-track">
                            <div className="bar-fill-n" style={{ width: `${Math.min(100, Math.max(0, nVal))}%` }} />
                          </div>
                        </td>
                        <td>{tok != null ? <code>{Math.round(tok).toLocaleString()} tok</code> : "-"}</td>
                        <td>{strict.toFixed(1)}%</td>
                        <td>
                          {row.r.performance.memorize_latency_s ? `${row.r.performance.memorize_latency_s.toFixed(1)}s` : "-"} /{" "}
                          {row.r.performance.retrieve_p50_ms ? `${Math.round(row.r.performance.retrieve_p50_ms)} ms` : "-"}
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>

            {matrixTopics.length > 0 && (
              <>
                <h2>框架 × Topic 敏锐度矩阵（一次 memorize，分 Topic 结算）</h2>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>方案</th>
                        {matrixTopics.map((tid) => (
                          <th key={tid}>{topicLabel(tid)}（P / N）</th>
                        ))}
                        <th>加权综合（P / N）</th>
                      </tr>
                    </thead>
                    <tbody>
                      {rows.map((row) => {
                        const pVal = Number(row.r.scores.P_overall ?? row.r.scores.P_story ?? 0);
                        const nVal = Number(row.r.scores.N_composite ?? 0);
                        return (
                          <tr key={`${row.display}-mx`}>
                            <th>
                              <code>{row.display}</code>
                            </th>
                            {matrixTopics.map((tid) => {
                              const cell = row.r.topic_matrix?.[tid];
                              if (!cell) return <td key={tid}>-</td>;
                              return (
                                <td key={tid}>
                                  <strong>{cell.P.toFixed(1)}</strong> / {cell.N_composite.toFixed(1)}
                                  <br />
                                  <small style={{ color: "var(--muted)" }}>
                                    E={cell.P_explicit.toFixed(1)} · I={cell.P_implicit.toFixed(1)}
                                  </small>
                                </td>
                              );
                            })}
                            <td>
                              <strong>{pVal.toFixed(1)}</strong> / {nVal.toFixed(1)}
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </>
            )}

            {hasMixed && (
              <>
                <h2>Mixed 第三池单场提纯专项（P_mixed / 场内废话 N1_intra）</h2>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>方案</th>
                        <th>P_mixed</th>
                        <th>显 / 隐</th>
                        <th>场内废话误写 N1_intra</th>
                        <th>纠错翻车</th>
                      </tr>
                    </thead>
                    <tbody>
                      {rows.map((row) => {
                        const ms = row.r.mixed_summary;
                        if (!ms) return null;
                        return (
                          <tr key={`${row.display}-mixed`}>
                            <th>
                              <code>{row.display}</code>
                            </th>
                            <td>
                              <strong>{ms.P.toFixed(1)}</strong>
                            </td>
                            <td>
                              {ms.P_explicit.toFixed(1)} / {ms.P_implicit.toFixed(1)}
                            </td>
                            <td>{ms.N1_intra != null ? `${ms.N1_intra.toFixed(1)}%` : "-"}</td>
                            <td>{ms.N_correction.toFixed(1)}%</td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              </>
            )}

            <details style={{ marginTop: 14 }}>
              <summary style={{ cursor: "pointer", fontWeight: 600, color: "var(--accent)" }}>
                展开分项诊断明细（显隐 P + N1 / N2 / N3 + 纠错翻车）
              </summary>
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>方案</th>
                      <th>显性 P</th>
                      <th>隐性 P</th>
                      <th>白盒误写入 N1</th>
                      <th>检索串台 N2</th>
                      <th>反问召回 N3</th>
                      <th>纠错翻车</th>
                      <th>收录 Coding</th>
                    </tr>
                  </thead>
                  <tbody>
                    {rows.map((row) => (
                      <tr key={`${row.display}-diag`}>
                        <th>
                          <code>{row.display}</code>
                        </th>
                        <td>{row.r.scores.P_explicit ?? 0}</td>
                        <td>{row.r.scores.P_implicit ?? 0}</td>
                        <td>{row.r.scores.N_noise_write ?? 0}</td>
                        <td>{row.r.scores.N_cross_leak ?? 0}</td>
                        <td>{row.r.scores.N_neg_retrieve ?? 0}</td>
                        <td>{row.r.scores.N_correction ?? 0}</td>
                        <td>{row.r.whitebox_summary.coding_rubrics_captured ? "是" : "否"}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </details>
          </>
        )}
      </section>
    </div>
  );
}
