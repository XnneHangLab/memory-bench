import { useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import { safeShardStem, useJson } from "../lib/data";
import type { Manifest, NodeDetail, NodesIndexDoc, NodesIndexItem } from "../lib/types";

interface PoolsPageProps {
  manifest: Manifest | null;
}

function ExpandableNode({ item }: { item: NodesIndexItem }) {
  const [open, setOpen] = useState(false);
  const { data: detail, loading, error } = useJson<NodeDetail>(
    open ? `nodes/${safeShardStem(item.node_id)}.json` : null
  );

  const isTarget = item.bucket !== "no-rubrics";

  return (
    <article className={`probe-card ${item.bucket === "mixed" ? "is-mixed" : isTarget ? "" : ""}`}>
      <div className="probe-card-meta">
        <span>{item.bucket}/</span>
        <span>·</span>
        <code>{item.node_id}</code>
        <span>·</span>
        <span>Epoch {item.epoch}</span>
        <span>·</span>
        <span>
          {item.turns_count} 轮 · ~{item.est_tokens.toLocaleString()} tok
        </span>
        {item.probe_count > 0 && <span className="pill pill-good">{item.probe_count} 探针</span>}
        {item.in_session_noise_count > 0 && (
          <span className="pill pill-bad">{item.in_session_noise_count} 段场内废话</span>
        )}
      </div>

      <h3>{item.title}</h3>
      {(item.summary || item.goal) && (
        <p style={{ margin: "0 0 8px", fontSize: "0.88rem", color: "var(--muted)" }}>{item.summary || item.goal}</p>
      )}

      <div style={{ display: "flex", flexWrap: "wrap", gap: 6, marginBottom: 10 }}>
        {[...item.tags, ...item.keywords].map((t) => (
          <span key={t} className="pill">
            {t}
          </span>
        ))}
      </div>

      <button type="button" className="btn" onClick={() => setOpen((v) => !v)}>
        {open ? "收起原会话与细节" : `展开原会话（按需加载 ${item.turns_count} 轮）`}
      </button>

      {open && (
        <div style={{ marginTop: 12 }}>
          {loading && <p className="notice">正在按需加载该 Node…</p>}
          {error && <p className="notice">加载失败：{error}</p>}
          {detail && (
            <>
              {detail.in_session_noise.length > 0 && (
                <div className="card" style={{ marginBottom: 12, background: "var(--bad-bg)", borderColor: "var(--bad-line)" }}>
                  <p className="card-tag" style={{ color: "var(--bad-ink)" }}>
                    IN_SESSION_NOISE（N1_intra）
                  </p>
                  <ul className="checks">
                    {detail.in_session_noise.map((n) => (
                      <li key={n.id}>
                        <strong>{n.label}</strong>：<code>{n.keywords.join(" / ")}</code>
                      </li>
                    ))}
                  </ul>
                </div>
              )}

              {(detail.conclusions.length > 0 || detail.reusable_experience.length > 0) && (
                <ul className="checks" style={{ marginBottom: 12 }}>
                  {detail.conclusions.map((c, i) => (
                    <li key={`c-${i}`}>
                      <span className="check-kind">结论</span>
                      {c}
                    </li>
                  ))}
                  {detail.reusable_experience.map((r, i) => (
                    <li key={`r-${i}`}>
                      <span className="check-kind">经验</span>
                      {r}
                    </li>
                  ))}
                </ul>
              )}

              <div className="turn-list">
                {detail.resource.flatMap((s, si) =>
                  s.messages.map((m, mi) => {
                    const who = m.role === "user" ? "你" : m.role === "assistant" ? "Agent" : m.role;
                    return (
                      <div key={`${si}-${mi}`} className="turn-item">
                        <div className="turn-who">
                          #{mi + 1} · {who}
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
    </article>
  );
}

export function PoolsPage({ manifest }: PoolsPageProps) {
  const [searchParams, setSearchParams] = useSearchParams();
  const topics = manifest?.topics ?? [];
  const activePool = searchParams.get("pool") || topics[0]?.id || "storytalk";
  const activeDesc = topics.find((t) => t.id === activePool) ?? topics[0];

  const { data: nodesDoc, loading, error } = useJson<NodesIndexDoc>("nodes-index.json");
  const [bucketFilter, setBucketFilter] = useState<"all" | "rubrics" | "no-rubrics" | "mixed">("all");

  const poolNodes = useMemo(() => {
    const all = nodesDoc?.nodes ?? [];
    return all.filter((n) => {
      if (activePool === "mixed") {
        if (n.bucket !== "mixed") return false;
      } else if (n.topic !== activePool) {
        return false;
      }
      if (bucketFilter !== "all" && n.bucket !== bucketFilter) return false;
      return true;
    });
  }, [nodesDoc, activePool, bucketFilter]);

  return (
    <div>
      <section className="section-block">
        <p className="eyebrow">STORAGE POOLS · 源语料档案馆（按需懒加载）</p>
        <h1>
          存根池浏览：<span>{activeDesc?.label ?? activePool}</span>
        </h1>
        <p className="lead">
          {activeDesc?.description ||
            "每个原始会话在全站只存 1 份 JSON 分片（nodes/<id>.json），切换池子或展开某场对话时按需拉取，告别几百 KB 重复内联 HTML。"}
        </p>

        <div className="tabs-bar">
          {topics.map((t) => (
            <button
              key={t.id}
              type="button"
              className="tab-btn"
              aria-selected={activePool === t.id}
              onClick={() => {
                setBucketFilter("all");
                setSearchParams({ pool: t.id });
              }}
            >
              {t.kind === "pool" ? `第三池 · ${t.label}` : t.label}
            </button>
          ))}
        </div>

        {activePool !== "mixed" && (
          <div className="tabs-bar">
            <button type="button" className="tab-btn" aria-pressed={bucketFilter === "all"} onClick={() => setBucketFilter("all")}>
              全部（{poolNodes.length}）
            </button>
            <button type="button" className="tab-btn" aria-pressed={bucketFilter === "rubrics"} onClick={() => setBucketFilter("rubrics")}>
              rubrics/ 高质量正题
            </button>
            <button type="button" className="tab-btn" aria-pressed={bucketFilter === "no-rubrics"} onClick={() => setBucketFilter("no-rubrics")}>
              no-rubrics/ 浅聊对照
            </button>
          </div>
        )}

        {loading && <p className="notice">正在加载节点清单…</p>}
        {error && <p className="notice">加载失败：{error}</p>}

        <div className="probe-list">
          {poolNodes.map((item) => (
            <ExpandableNode key={item.node_id} item={item} />
          ))}
        </div>
      </section>
    </div>
  );
}
