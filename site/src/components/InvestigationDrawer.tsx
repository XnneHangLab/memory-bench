import { useEffect, useState } from "react";
import { AnimatePresence, motion } from "motion/react";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { pillClass, safeShardStem, useJson } from "../lib/data";
import type { BoardMeta, Manifest, NodeDetail, ProbeRecord, QaIndex, QaShard } from "../lib/types";

interface InvestigationDrawerProps {
  probe: ProbeRecord | null;
  manifest: Manifest | null;
  initialTab?: "oracle" | "qa" | "rubrics";
  onClose: () => void;
}

type DrawerTab = "oracle" | "qa" | "rubrics";

export function InvestigationDrawer({ probe, manifest, initialTab = "oracle", onClose }: InvestigationDrawerProps) {
  const [tab, setTab] = useState<DrawerTab>(initialTab);
  const [gapOnly, setGapOnly] = useState(false);

  const qaBoards: BoardMeta[] = (manifest?.boards ?? []).filter((b) => b.capabilities.qa);
  const [selectedBoardId, setSelectedBoardId] = useState<string>(qaBoards[0]?.board_id ?? "");

  useEffect(() => {
    setTab(initialTab);
  }, [probe?.probe_id, initialTab]);

  useEffect(() => {
    if (!selectedBoardId && qaBoards.length > 0) {
      setSelectedBoardId(qaBoards[0].board_id);
    }
  }, [qaBoards, selectedBoardId]);

  useEffect(() => {
    if (!probe) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [probe, onClose]);

  const { data: nodeData, loading: nodeLoading, error: nodeErr } = useJson<NodeDetail>(
    probe ? `nodes/${safeShardStem(probe.node_id)}.json` : null
  );

  const { data: boardQaIdx, loading: idxLoading } = useJson<QaIndex>(
    probe && tab === "qa" && selectedBoardId
      ? `boards/${safeShardStem(selectedBoardId)}/qa-index.json`
      : null
  );

  const probeInSelectedBoard = Boolean(
    probe && boardQaIdx?.probes.some((item) => item.probe_id === probe.probe_id)
  );

  const { data: qaData, loading: qaLoading, error: qaErr } = useJson<QaShard>(
    probe && tab === "qa" && selectedBoardId && probeInSelectedBoard
      ? `boards/${safeShardStem(selectedBoardId)}/qa/${safeShardStem(probe.probe_id)}.json`
      : null
  );

  const topicLabel = (tid: string) => manifest?.topics.find((t) => t.id === tid)?.label ?? tid;

  const noiseKeywords = (nodeData?.in_session_noise ?? []).flatMap((n) => n.keywords.map((k) => ({ id: n.id, label: n.label, kw: k.toLowerCase() })));

  const matchNoiseLabels = (content: string): string[] => {
    if (!noiseKeywords.length) return [];
    const low = content.toLowerCase();
    const hitLabels = new Set<string>();
    for (const item of noiseKeywords) {
      if (item.kw && low.includes(item.kw)) hitLabels.add(item.label);
    }
    return [...hitLabels];
  };

  return (
    <AnimatePresence>
      {probe && (
        <>
          <motion.div
            className="drawer-backdrop"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            onClick={onClose}
          />
          <motion.aside
            className="drawer-panel"
            role="dialog"
            aria-modal="true"
            aria-label={`调查抽屉：${probe.probe_id}`}
            initial={{ x: "100%" }}
            animate={{ x: 0 }}
            exit={{ x: "100%" }}
            transition={{ type: "spring", stiffness: 320, damping: 34 }}
          >
            <div className="drawer-head">
              <div className="drawer-head-top">
                <div>
                  <div className="probe-card-meta">
                    <span>{topicLabel(probe.effective_topic)}</span>
                    <span>·</span>
                    <span>{probe.probe_id}</span>
                    <span>·</span>
                    <span>{probe.kind === "explicit" ? "显性聚焦" : "隐性联想"}</span>
                    <span>·</span>
                    <code>{probe.source_pool === "mixed" ? "mixed/ 第三池" : `topics/${probe.source_topic}/rubrics/`}</code>
                    {probe.is_routed && (
                      <span className="pill pill-mid">
                        跨池引流：{probe.source_topic} → {probe.effective_topic}
                      </span>
                    )}
                  </div>
                  <h2 style={{ margin: "4px 0 0", fontSize: "1.12rem" }}>“{probe.question}”</h2>
                </div>
                <button type="button" className="btn" onClick={onClose}>
                  关闭 (Esc)
                </button>
              </div>

              <div className="tabs-bar" style={{ marginBottom: 0 }}>
                <button
                  type="button"
                  className="tab-btn"
                  aria-selected={tab === "oracle"}
                  onClick={() => setTab("oracle")}
                >
                  📜 Oracle 原会话（{probe.turns_count} 轮）
                </button>
                <button
                  type="button"
                  className="tab-btn"
                  aria-selected={tab === "qa"}
                  onClick={() => setTab("qa")}
                >
                  ⚖️ 多框架 QA 对比
                </button>
                <button
                  type="button"
                  className="tab-btn"
                  aria-selected={tab === "rubrics"}
                  onClick={() => setTab("rubrics")}
                >
                  📐 判定标准与防污染
                </button>
              </div>
            </div>

            <div className="drawer-body">
              {tab === "oracle" && (
                <div>
                  <p style={{ margin: "0 0 8px", fontSize: "0.86rem", color: "var(--muted)" }}>
                    对应 Node：<strong>{probe.node_title}</strong>（<code>{probe.node_path}</code>）
                  </p>
                  {nodeLoading && <p className="notice">正在按需加载 Oracle 原会话…</p>}
                  {nodeErr && <p className="notice">加载失败：{nodeErr}</p>}
                  {nodeData && (
                    <>
                      {nodeData.summary && <div className="notice">{nodeData.summary}</div>}

                      {nodeData.in_session_noise.length > 0 && (
                        <div className="card" style={{ marginBottom: 14, borderColor: "var(--bad-line)", background: "var(--bad-bg)" }}>
                          <p className="card-tag" style={{ color: "var(--bad-ink)" }}>
                            IN_SESSION_NOISE · 场内废话审计标注（计入 N1_intra）
                          </p>
                          <ul className="checks">
                            {nodeData.in_session_noise.map((n) => (
                              <li key={n.id}>
                                <strong>{n.label}</strong>（关键词：<code>{n.keywords.join(" / ")}</code>）
                              </li>
                            ))}
                          </ul>
                        </div>
                      )}

                      {(nodeData.conclusions.length > 0 || nodeData.reusable_experience.length > 0) && (
                        <details style={{ marginBottom: 14 }}>
                          <summary style={{ cursor: "pointer", fontWeight: 650, color: "var(--accent)" }}>
                            查看提炼结论与可复用经验（{nodeData.conclusions.length + nodeData.reusable_experience.length} 条）
                          </summary>
                          <ul className="checks">
                            {nodeData.conclusions.map((c, i) => (
                              <li key={`c-${i}`}>
                                <span className="check-kind">结论</span>
                                {c}
                              </li>
                            ))}
                            {nodeData.reusable_experience.map((r, i) => (
                              <li key={`r-${i}`}>
                                <span className="check-kind">经验</span>
                                {r}
                              </li>
                            ))}
                          </ul>
                        </details>
                      )}

                      <div className="turn-list">
                        {nodeData.resource.flatMap((sess, sIdx) =>
                          sess.messages.map((m, mIdx) => {
                            const hits = matchNoiseLabels(m.content);
                            const who = m.role === "user" ? "你" : m.role === "assistant" ? "Agent" : m.role;
                            return (
                              <div key={`${sIdx}-${mIdx}`} className={`turn-item ${hits.length ? "is-noise" : ""}`}>
                                <div className="turn-who">
                                  <span>
                                    #{mIdx + 1} · {who}
                                  </span>
                                  {hits.map((h) => (
                                    <span key={h} className="pill pill-bad">
                                      场内废话命中：{h}
                                    </span>
                                  ))}
                                </div>
                                {m.content.trim() ? (
                                  <div style={{ whiteSpace: "pre-wrap", wordBreak: "break-word" }}>{m.content}</div>
                                ) : (
                                  <em>(tool call only)</em>
                                )}
                              </div>
                            );
                          })
                        )}
                      </div>
                    </>
                  )}
                </div>
              )}

              {tab === "qa" && (
                <div>
                  <div className="filter-bar" style={{ marginTop: 0 }}>
                    <div className="filter-group" style={{ flex: 1 }}>
                      <label htmlFor="drawer-board-select" style={{ fontWeight: 650, fontSize: "0.84rem" }}>
                        榜单版本：
                      </label>
                      <select
                        id="drawer-board-select"
                        className="search-input"
                        value={selectedBoardId}
                        onChange={(e) => setSelectedBoardId(e.target.value)}
                      >
                        {qaBoards.map((b) => (
                          <option key={b.board_id} value={b.board_id}>
                            {b.label}
                          </option>
                        ))}
                      </select>
                    </div>
                    <button
                      type="button"
                      className="tab-btn"
                      aria-pressed={gapOnly}
                      onClick={() => setGapOnly((v) => !v)}
                    >
                      仅看未满分方案
                    </button>
                  </div>

                  {(idxLoading || qaLoading) && <p className="notice">正在按需加载该题多框架回答（仅百 KB 分片）…</p>}
                  {(qaErr || (!idxLoading && boardQaIdx && !probeInSelectedBoard)) && (
                    <p className="notice">
                      当前所选榜单（<code>{selectedBoardId}</code>）暂未覆盖 <code>{probe.probe_id}</code>（例如新增 Epoch 3 题目待跑 v0.8 评测）。
                    </p>
                  )}

                  {qaData && (
                    <div className="qa-grid">
                      {qaData.answers
                        .filter((a) => !gapOnly || !a.strict_pass)
                        .map((a) => (
                          <article key={a.adapter} className="qa-card">
                            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                              <strong>
                                <code>{a.adapter}</code>
                              </strong>
                              <span className={pillClass(a.score, a.strict_pass)}>
                                {a.strict_pass ? "PASS" : a.score.toFixed(2)}
                              </span>
                            </div>
                            <p style={{ margin: "6px 0", fontSize: "0.8rem", color: "var(--muted)" }}>{a.reason}</p>
                            {a.retrieved_sources.length > 0 && (
                              <details style={{ marginBottom: 6 }}>
                                <summary style={{ cursor: "pointer", fontSize: "0.8rem", color: "var(--accent)" }}>
                                  注入片段（{a.retrieved_chunks_count} 条，展示 {a.retrieved_sources.length} 条）
                                </summary>
                                <div style={{ display: "flex", flexDirection: "column", gap: 6, marginTop: 6 }}>
                                  {a.retrieved_sources.map((s, idx) => (
                                    <pre key={idx} style={{ margin: 0, padding: "6px 8px", fontSize: "0.76rem", whiteSpace: "pre-wrap" }}>
                                      [{s.source || s.track || `snippet-${idx + 1}`}]{"\n"}
                                      {s.excerpt}
                                    </pre>
                                  ))}
                                </div>
                              </details>
                            )}
                            <div className="qa-answer prose">
                              <Markdown remarkPlugins={[remarkGfm]}>{a.answer}</Markdown>
                            </div>
                          </article>
                        ))}
                    </div>
                  )}
                </div>
              )}

              {tab === "rubrics" && (
                <div>
                  <div className="notice">
                    <strong>为什么这道题需要记忆：</strong>
                    {probe.why_needs_memory || "（暂无说明）"}
                  </div>
                  <h3>判定要点（Must & Must Not）</h3>
                  <ul className="checks">
                    {probe.must.map((m, i) => (
                      <li key={`m-${i}`}>
                        <span className="check-kind">必须</span>
                        {m}
                      </li>
                    ))}
                    {probe.must_not.map((m, i) => (
                      <li key={`mn-${i}`}>
                        <span className="check-kind" style={{ color: "var(--bad-ink)", background: "var(--bad-bg)" }}>
                          不得
                        </span>
                        {m}
                      </li>
                    ))}
                  </ul>
                  {probe.retrieval_must_not.length > 0 && (
                    <>
                      <h3>自动推导禁召回词表（Retrieval Must Not）</h3>
                      <p style={{ fontSize: "0.82rem", color: "var(--muted)" }}>
                        共 {probe.retrieval_must_not.length} 个来自全库 <code>no-rubrics/</code> 的专属干扰词（已自动排除目标 Topic 合法词汇）。
                      </p>
                      <div style={{ display: "flex", flexWrap: "wrap", gap: 6 }}>
                        {probe.retrieval_must_not.map((kw) => (
                          <code key={kw}>{kw}</code>
                        ))}
                      </div>
                    </>
                  )}
                </div>
              )}
            </div>
          </motion.aside>
        </>
      )}
    </AnimatePresence>
  );
}
