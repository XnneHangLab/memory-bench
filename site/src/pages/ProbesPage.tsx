import { useMemo, useState } from "react";
import { motion } from "motion/react";
import { InvestigationDrawer } from "../components/InvestigationDrawer";
import { pillClass, safeShardStem, useJson } from "../lib/data";
import type { Manifest, ProbeRecord, ProbesDoc, QaIndex } from "../lib/types";

interface ProbesPageProps {
  manifest: Manifest | null;
}

export function ProbesPage({ manifest }: ProbesPageProps) {
  const { data: probesDoc, loading, error } = useJson<ProbesDoc>("probes.json");
  const latestQaBoard = manifest?.boards.find((b) => b.capabilities.qa)?.board_id ?? null;
  const { data: qaIdx } = useJson<QaIndex>(latestQaBoard ? `boards/${safeShardStem(latestQaBoard)}/qa-index.json` : null);

  const [topicFilter, setTopicFilter] = useState("all");
  const [poolFilter, setPoolFilter] = useState<"all" | "rubrics" | "mixed">("all");
  const [kindFilter, setKindFilter] = useState<"all" | "explicit" | "implicit">("all");
  const [routedOnly, setRoutedOnly] = useState(false);
  const [query, setQuery] = useState("");
  const [activeProbe, setActiveProbe] = useState<{ probe: ProbeRecord; tab: "oracle" | "qa" | "rubrics" } | null>(null);

  const qaMap = useMemo(() => new Map((qaIdx?.probes ?? []).map((p) => [p.probe_id, p])), [qaIdx]);

  const filtered = useMemo(() => {
    const probes = probesDoc?.probes ?? [];
    const q = query.trim().toLowerCase();
    return probes.filter((p) => {
      if (topicFilter !== "all" && p.effective_topic !== topicFilter) return false;
      if (poolFilter !== "all" && p.source_pool !== poolFilter) return false;
      if (kindFilter !== "all" && p.kind !== kindFilter) return false;
      if (routedOnly && !p.is_routed) return false;
      if (q) {
        const blob = `${p.probe_id} ${p.question} ${p.node_id} ${p.node_title} ${p.effective_topic}`.toLowerCase();
        if (!blob.includes(q)) return false;
      }
      return true;
    });
  }, [probesDoc, topicFilter, poolFilter, kindFilter, routedOnly, query]);

  const topicLabel = (id: string) => manifest?.topics.find((t) => t.id === id)?.label ?? id;
  const routedCount = (probesDoc?.probes ?? []).filter((p) => p.is_routed).length;

  return (
    <div>
      <section className="section-block">
        <p className="eyebrow">PROBE → ORACLE WORKBENCH · 按 Topic 查题</p>
        <h1>
          题目总索引与 <span>Oracle 原会话抽屉</span>
        </h1>
        <p className="lead">
          底层语料按「三池」独立存根且<strong>绝不拆上下文</strong>；本页按评测归属 <code>Topic</code> 汇总全部题目，点击任意题目卡片即可在右侧滑出抽屉，同屏透视 <strong>Oracle 原文（含 <code>in_session_noise</code> 标红）</strong>、<strong>9 框架问答对比</strong>与<strong>判定 Rubrics</strong>。
        </p>

        {manifest && (
          <div className="table-wrap">
            <table>
              <thead>
                <tr>
                  <th>评测归属 Topic（点击筛选）</th>
                  <th>性质</th>
                  <th>题目分布</th>
                  <th>来源存根池</th>
                </tr>
              </thead>
              <tbody>
                {manifest.topics.map((t) => (
                  <tr key={t.id}>
                    <th>
                      <button
                        type="button"
                        className="sort-btn"
                        style={{ color: "var(--accent)" }}
                        onClick={() => setTopicFilter((cur) => (cur === t.id ? "all" : t.id))}
                      >
                        {t.label} {topicFilter === t.id ? "✓" : ""}
                      </button>
                    </th>
                    <td>{t.kind === "pool" ? "独立第三池（情况 C）" : "纯正垂直 Topic"}</td>
                    <td>
                      <strong>{t.evaluated_probes}</strong> 题（{t.explicit_probes} 显性 + {t.implicit_probes} 隐性）
                    </td>
                    <td>
                      {t.kind === "pool"
                        ? `bench/mixed/（${t.nodes ?? 0} 场 · ${t.in_session_noise_items ?? 0} 段场内废话）`
                        : `topics/${t.id}/rubrics/ (${t.rubrics_nodes ?? 0}R / ${t.no_rubrics_nodes ?? 0}N)`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}

        <div className="filter-bar">
          <input
            type="search"
            className="search-input"
            placeholder="搜索 Probe ID、问题、Node 标题或文件名…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
          <div className="filter-group">
            <button
              type="button"
              className="tab-btn"
              aria-pressed={topicFilter === "all"}
              onClick={() => setTopicFilter("all")}
            >
              全部 ({probesDoc?.count ?? 0})
            </button>
            {(manifest?.topics ?? []).map((t) => (
              <button
                key={t.id}
                type="button"
                className="tab-btn"
                aria-pressed={topicFilter === t.id}
                onClick={() => setTopicFilter(t.id)}
              >
                {t.label} ({t.evaluated_probes})
              </button>
            ))}
          </div>
          <div className="filter-group">
            <button
              type="button"
              className="tab-btn"
              aria-pressed={poolFilter === "all"}
              onClick={() => setPoolFilter("all")}
            >
              全部来源
            </button>
            <button
              type="button"
              className="tab-btn"
              aria-pressed={poolFilter === "rubrics"}
              onClick={() => setPoolFilter("rubrics")}
            >
              rubrics/
            </button>
            <button
              type="button"
              className="tab-btn"
              aria-pressed={poolFilter === "mixed"}
              onClick={() => setPoolFilter("mixed")}
            >
              mixed/
            </button>
            <button
              type="button"
              className="tab-btn"
              aria-pressed={kindFilter === "explicit"}
              onClick={() => setKindFilter((k) => (k === "explicit" ? "all" : "explicit"))}
            >
              显性
            </button>
            <button
              type="button"
              className="tab-btn"
              aria-pressed={kindFilter === "implicit"}
              onClick={() => setKindFilter((k) => (k === "implicit" ? "all" : "implicit"))}
            >
              隐性
            </button>
            <button
              type="button"
              className="tab-btn"
              aria-pressed={routedOnly}
              onClick={() => setRoutedOnly((v) => !v)}
            >
              仅跨池引流 ({routedCount})
            </button>
            <span style={{ fontSize: "0.82rem", color: "var(--muted)" }}>
              显示 {filtered.length} / {probesDoc?.count ?? 0} 题
            </span>
          </div>
        </div>

        {loading && <p className="notice">正在加载 Probe 索引…</p>}
        {error && <p className="notice">加载失败：{error}</p>}

        <div className="probe-list">
          {filtered.map((p) => {
            const qaRow = qaMap.get(p.probe_id);
            return (
              <motion.article key={p.probe_id} layout="position" className="probe-card">
                <div className="probe-card-meta">
                  <span>{topicLabel(p.effective_topic)}</span>
                  <span>·</span>
                  <span>{p.probe_id}</span>
                  <span>·</span>
                  <span>{p.kind === "explicit" ? "显性" : "隐性"}</span>
                  <span>·</span>
                  <span>Epoch {p.epoch}</span>
                  <code>{p.source_pool === "mixed" ? "mixed/" : `topics/${p.source_topic}/rubrics/`}</code>
                  {p.is_routed && (
                    <span className="pill pill-mid">
                      跨池引流：{p.source_topic} → {p.effective_topic}
                    </span>
                  )}
                </div>

                <h3>“{p.question}”</h3>

                {qaRow && (
                  <div style={{ display: "flex", flexWrap: "wrap", gap: 6, margin: "8px 0" }}>
                    {Object.entries(qaRow.adapters).map(([adName, st]) => (
                      <span key={adName} className={pillClass(st.score, st.strict_pass)}>
                        {adName}: {st.strict_pass ? "PASS" : st.score.toFixed(2)}
                      </span>
                    ))}
                  </div>
                )}

                <div className="probe-card-foot">
                  <span style={{ color: "var(--muted)" }}>
                    Oracle 源会话：<strong>{p.node_title}</strong>（<code>{p.node_id}</code> · {p.turns_count} 轮）
                  </span>
                  <div className="filter-group">
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={() => setActiveProbe({ probe: p, tab: "oracle" })}
                    >
                      📜 看 Oracle 原文
                    </button>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => setActiveProbe({ probe: p, tab: "qa" })}
                    >
                      ⚖️ 多框架 QA
                    </button>
                    <button
                      type="button"
                      className="btn"
                      onClick={() => setActiveProbe({ probe: p, tab: "rubrics" })}
                    >
                      📐 判定标准
                    </button>
                  </div>
                </div>
              </motion.article>
            );
          })}
        </div>
      </section>

      <InvestigationDrawer
        probe={activeProbe?.probe ?? null}
        manifest={manifest}
        initialTab={activeProbe?.tab ?? "oracle"}
        onClose={() => setActiveProbe(null)}
      />
    </div>
  );
}
