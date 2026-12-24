import { useMemo, useState } from "react";
import { useSearchParams } from "react-router-dom";
import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { safeShardStem, useJson } from "../lib/data";
import type { Manifest, WhiteboxAdapterData, WhiteboxFileUnit, WhiteboxPayload } from "../lib/types";

interface WhiteboxPageProps {
  manifest: Manifest | null;
}

function bucketPill(b: string) {
  if (b === "rubrics") return <span className="pill pill-good">rubrics 正题</span>;
  if (b === "no-rubrics") return <span className="pill pill-bad">no-rubrics 误写入</span>;
  if (b === "mixed") return <span className="pill pill-mid">mixed 混杂长会话</span>;
  return <span className="pill">跨会话整合</span>;
}

function unitCardCls(b: string) {
  if (b === "no-rubrics") return "wb-unit-card is-noise";
  if (b === "rubrics") return "wb-unit-card is-rubric";
  if (b === "mixed") return "wb-unit-card is-mixed";
  return "wb-unit-card";
}

function EntityGraphSvg({
  graph,
  selectedEntity,
  onSelect,
  title,
}: {
  graph: NonNullable<WhiteboxAdapterData["graph"]>;
  selectedEntity: string;
  onSelect: (name: string) => void;
  title: string;
}) {
  const nodes = graph.nodes;
  const edges = graph.edges;
  if (!nodes.length) return null;

  const W = 760;
  const H = 280;
  const cx = W / 2;
  const cy = H / 2;
  const pos = new Map<string, { x: number; y: number }>();
  nodes.forEach((n, idx) => {
    const ang = (2 * Math.PI * idx) / nodes.length - Math.PI / 2;
    const rx = idx % 2 === 0 ? 280 : 190;
    const ry = idx % 2 === 0 ? 108 : 74;
    pos.set(n.name, { x: cx + Math.cos(ang) * rx, y: cy + Math.sin(ang) * ry });
  });

  return (
    <div className="card" style={{ marginBottom: 14 }}>
      <div style={{ display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center", gap: 8, marginBottom: 6 }}>
        <span style={{ fontSize: "0.84rem" }}>
          <strong>{title}</strong>（点击节点筛选下方记忆 · 绿框偏正题 / 红框偏浅聊噪音）
        </span>
        {selectedEntity && (
          <button type="button" className="tab-btn" onClick={() => onSelect("")}>
            清除筛选：{selectedEntity} ×
          </button>
        )}
      </div>
      <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", maxHeight: 300 }}>
        {edges.map((e, i) => {
          const p1 = pos.get(e.source);
          const p2 = pos.get(e.target);
          if (!p1 || !p2) return null;
          const hi = Boolean(selectedEntity && (e.source === selectedEntity || e.target === selectedEntity));
          return (
            <line
              key={i}
              x1={p1.x}
              y1={p1.y}
              x2={p2.x}
              y2={p2.y}
              stroke={hi ? "var(--accent)" : "var(--line)"}
              strokeWidth={hi ? 2.2 : 1}
              opacity={selectedEntity && !hi ? 0.2 : 0.85}
            />
          );
        })}
        {nodes.map((n) => {
          const p = pos.get(n.name)!;
          const r = Math.min(22, Math.max(10, 8 + Math.sqrt(n.count) * 2.5));
          const isSel = selectedEntity === n.name;
          const stroke = n.no_rubrics > n.rubrics ? "var(--bad-ink)" : n.rubrics > 0 ? "#1f9d78" : "var(--brand)";
          return (
            <g
              key={n.name}
              style={{ cursor: "pointer" }}
              onClick={() => onSelect(isSel ? "" : n.name)}
            >
              <circle
                cx={p.x}
                cy={p.y}
                r={r}
                fill={isSel ? "var(--brand)" : "var(--paper)"}
                stroke={stroke}
                strokeWidth={isSel ? 3 : 2}
              />
              <text
                x={p.x}
                y={p.y + r + 13}
                textAnchor="middle"
                fontSize={11}
                fill="currentColor"
                fontWeight={isSel ? 700 : 500}
              >
                {n.name} ({n.count})
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

function MemuView({ files }: { files: WhiteboxFileUnit[] }) {
  const [selectedName, setSelectedName] = useState(files[0]?.name ?? "");
  const active = files.find((f) => f.name === selectedName) ?? files[0];
  const groups = useMemo(() => {
    const map = new Map<string, WhiteboxFileUnit[]>();
    for (const f of files) {
      const dom = f.name.match(/^([a-z0-9]+)-/)?.[1] ?? "memory";
      const arr = map.get(dom) ?? [];
      arr.push(f);
      map.set(dom, arr);
    }
    return [...map.entries()].sort((a, b) => a[0].localeCompare(b[0]));
  }, [files]);

  if (!active) return <p className="notice">当前筛选条件下没有匹配的 memU 记忆文件。</p>;

  return (
    <div className="wb-memu-shell">
      <div className="wb-file-tree">
        {groups.map(([dom, list]) => (
          <div key={dom} style={{ marginBottom: 10 }}>
            <p className="eyebrow" style={{ marginBottom: 4 }}>
              {dom} ({list.length})
            </p>
            {list.map((f) => (
              <button
                key={f.name}
                type="button"
                className={`wb-tree-btn ${f.name === active.name ? "is-active" : ""}`}
                onClick={() => setSelectedName(f.name)}
              >
                <span style={{ overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{f.name}</span>
                <span style={{ fontSize: "0.74rem", color: "var(--muted)" }}>
                  {f.chars}c{f.bucket === "no-rubrics" ? " · ⚠" : ""}
                </span>
              </button>
            ))}
          </div>
        ))}
      </div>
      <div className="card">
        <div style={{ borderBottom: "1px solid var(--line)", paddingBottom: 10, marginBottom: 12 }}>
          <h3 style={{ margin: 0 }}>
            <code>
              {active.track}/{active.name}.md
            </code>{" "}
            {bucketPill(active.bucket)}
          </h3>
          <p style={{ margin: "4px 0 0", fontSize: "0.84rem", color: "var(--muted)" }}>
            {active.description} · {active.chars} / 1,500 chars 拆分阈值
          </p>
        </div>
        <div className="prose" style={{ fontSize: "0.9rem" }}>
          <Markdown remarkPlugins={[remarkGfm]}>{active.content}</Markdown>
        </div>
      </div>
    </div>
  );
}

function MirixView({ files }: { files: WhiteboxFileUnit[] }) {
  const [track, setTrack] = useState("all");
  const order = ["core", "semantic", "episodic", "knowledge_vault", "resource", "procedural"];
  const visible = files.filter((f) => track === "all" || f.track === track);
  const coreFiles = visible.filter((f) => f.track === "core");
  const otherFiles = visible.filter((f) => f.track !== "core");

  return (
    <div>
      <div className="tabs-bar">
        <button type="button" className="tab-btn" aria-pressed={track === "all"} onClick={() => setTrack("all")}>
          全部 ({files.length})
        </button>
        {order.map((k) => {
          const cnt = files.filter((f) => f.track === k).length;
          return (
            <button key={k} type="button" className="tab-btn" aria-pressed={track === k} onClick={() => setTrack(k)}>
              {k} ({cnt})
            </button>
          );
        })}
      </div>

      {coreFiles.map((f) => (
        <div key={f.name} className="card" style={{ marginBottom: 12 }}>
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
            <strong>
              <code>[core] {f.name}</code>
            </strong>
            <span className="pill">{f.chars} chars（每轮全量注入）</span>
          </div>
          <pre style={{ maxHeight: 260, overflow: "auto", whiteSpace: "pre-wrap" }}>{f.content}</pre>
        </div>
      ))}

      <div className="grid-2">
        {otherFiles.map((f, idx) => (
          <article key={`${f.track}-${f.name}-${idx}`} className={unitCardCls(f.bucket)}>
            <div style={{ display: "flex", justifyContent: "space-between", gap: 8, marginBottom: 6 }}>
              <code>
                [{f.track}] {f.name}
              </code>
              {bucketPill(f.bucket)}
            </div>
            <div style={{ fontSize: "0.78rem", color: "var(--muted)", marginBottom: 6 }}>
              {f.topic ? `${f.topic}/${f.node_id} · ` : ""}
              {f.chars}c
            </div>
            <div style={{ maxHeight: 190, overflow: "auto", whiteSpace: "pre-wrap", fontSize: "0.84rem" }}>
              {f.content}
            </div>
          </article>
        ))}
      </div>
    </div>
  );
}

function GenericUnitsView({ adapterData, files }: { adapterData: WhiteboxAdapterData; files: WhiteboxFileUnit[] }) {
  const [entity, setEntity] = useState("");
  const [hsTrack, setHsTrack] = useState<"all" | "world" | "experience" | "observation">("all");

  const filtered = files.filter((f) => {
    if (adapterData.adapter === "hindsight" && hsTrack !== "all" && f.track !== hsTrack) return false;
    if (entity) {
      if (f.entities?.length) {
        if (!f.entities.some((e) => e.name === entity)) return false;
      } else if (!f.content.includes(entity)) {
        return false;
      }
    }
    return true;
  });

  return (
    <div>
      {adapterData.graph && (
        <EntityGraphSvg
          graph={adapterData.graph}
          selectedEntity={entity}
          onSelect={setEntity}
          title={`${adapterData.title} 实体关联网络`}
        />
      )}

      {adapterData.adapter === "hindsight" && (
        <div className="tabs-bar">
          {(["all", "world", "experience", "observation"] as const).map((tk) => (
            <button key={tk} type="button" className="tab-btn" aria-pressed={hsTrack === tk} onClick={() => setHsTrack(tk)}>
              {tk}
            </button>
          ))}
        </div>
      )}

      <div className="grid-2">
        {filtered.map((f, i) => (
          <article key={`${f.track}-${f.name}-${i}`} className={unitCardCls(f.bucket)}>
            <div style={{ display: "flex", justifyContent: "space-between", gap: 8, marginBottom: 6 }}>
              <code>
                [{f.track}] {f.name}
              </code>
              {bucketPill(f.bucket)}
            </div>
            <div style={{ fontSize: "0.78rem", color: "var(--muted)", marginBottom: 6 }}>
              {f.description} · {f.chars}c
            </div>
            <div style={{ maxHeight: 200, overflow: "auto", whiteSpace: "pre-wrap", fontSize: "0.83rem" }}>
              {f.content}
            </div>
          </article>
        ))}
      </div>
    </div>
  );
}

export function WhiteboxPage({ manifest }: WhiteboxPageProps) {
  const [searchParams, setSearchParams] = useSearchParams();
  const wbBoards = (manifest?.boards ?? []).filter((b) => b.capabilities.whitebox);
  const selectedBoardId = searchParams.get("board") || wbBoards[0]?.board_id || null;
  const preferredAdapter = searchParams.get("adapter") || "";

  const { data: wb, loading, error } = useJson<WhiteboxPayload>(
    selectedBoardId ? `boards/${safeShardStem(selectedBoardId)}/whitebox.json` : null
  );

  const [selectedAdapter, setSelectedAdapter] = useState(preferredAdapter);
  const [bucketFilter, setBucketFilter] = useState<"all" | "rubrics" | "no-rubrics" | "mixed">("all");
  const [query, setQuery] = useState("");

  const activeAdapter =
    wb?.adapters.find((a) => a.adapter === (selectedAdapter || preferredAdapter)) ?? wb?.adapters[0] ?? null;

  const filteredFiles = useMemo(() => {
    if (!activeAdapter) return [];
    const q = query.trim().toLowerCase();
    return activeAdapter.files.filter((f) => {
      if (bucketFilter !== "all" && f.bucket !== bucketFilter) return false;
      if (q) {
        const blob = `${f.track} ${f.name} ${f.description} ${f.content} ${f.node_id}`.toLowerCase();
        if (!blob.includes(q)) return false;
      }
      return true;
    });
  }, [activeAdapter, bucketFilter, query]);

  return (
    <div>
      <section className="section-block">
        <p className="eyebrow">WHITE-BOX X-RAY · 白盒记忆审计</p>
        <h1>全框架记忆产物解剖台</h1>
        <p className="lead">
          按框架原生结构展示写入了什么、误写入了哪些 <code>no-rubrics/</code> 浅聊（<code>N1</code>）或场内废话（<code>N1_intra</code>），点卡片即切视图。
        </p>

        <div className="filter-bar">
          <div className="filter-group" style={{ flex: 1 }}>
            <label htmlFor="wb-board" style={{ fontWeight: 650, fontSize: "0.86rem" }}>
              榜单版本：
            </label>
            <select
              id="wb-board"
              className="search-input"
              style={{ maxWidth: 460 }}
              value={selectedBoardId ?? ""}
              onChange={(e) => setSearchParams({ board: e.target.value })}
            >
              {wbBoards.map((b) => (
                <option key={b.board_id} value={b.board_id}>
                  {b.label}
                </option>
              ))}
            </select>
          </div>
          <input
            type="search"
            className="search-input"
            placeholder="搜索文件名、实体或记忆正文…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>

        {loading && <p className="notice">正在按需加载该版本白盒快照…</p>}
        {error && <p className="notice">加载失败：{error}</p>}

        {wb && activeAdapter && (
          <>
            <div className="wb-xray-grid">
              {wb.adapters.map((ad) => {
                const tot = Math.max(1, ad.total_files);
                const wGood = (ad.rubric_units * 100) / tot;
                const wCross = (ad.cross_units * 100) / tot;
                const wBad = (ad.noise_units * 100) / tot;
                return (
                  <button
                    key={ad.adapter}
                    type="button"
                    className={`wb-stat-card ${ad.adapter === activeAdapter.adapter ? "is-active" : ""}`}
                    onClick={() => setSelectedAdapter(ad.adapter)}
                  >
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 4 }}>
                      <strong>
                        <code>{ad.adapter}</code>
                      </strong>
                      <span className={`pill ${ad.n_noise_write <= 10 ? "pill-good" : "pill-bad"}`}>
                        N1 {ad.n_noise_write.toFixed(1)}
                      </span>
                    </div>
                    <div style={{ fontSize: "0.8rem", color: "var(--muted)" }}>
                      {ad.total_files} 份 · {(ad.total_chars / 1024).toFixed(1)} KB · {ad.kind_label}
                    </div>
                    {ad.n_intra_noise_write != null && (
                      <div style={{ fontSize: "0.78rem", color: "var(--accent)", marginTop: 2 }}>
                        N1_intra: {ad.n_intra_noise_write.toFixed(1)}%
                      </div>
                    )}
                    <div className="wb-stack-bar">
                      <div style={{ width: `${wGood}%`, background: "#1f9d78" }} />
                      <div style={{ width: `${wCross}%`, background: "var(--brand)" }} />
                      <div style={{ width: `${wBad}%`, background: "var(--bad-ink)" }} />
                    </div>
                  </button>
                );
              })}
            </div>

            <div className="tabs-bar">
              {(["all", "rubrics", "no-rubrics", "mixed"] as const).map((bk) => (
                <button
                  key={bk}
                  type="button"
                  className="tab-btn"
                  aria-pressed={bucketFilter === bk}
                  onClick={() => setBucketFilter(bk)}
                >
                  {bk === "all" ? "全部产物" : bk === "rubrics" ? "仅正题 rubrics" : bk === "no-rubrics" ? "仅误写入 no-rubrics" : "仅 mixed"}
                </button>
              ))}
            </div>

            <div className="notice">
              <strong>
                <code>{activeAdapter.adapter}</code> 审计结论（<code>{activeAdapter.eval_llm}</code>）：
              </strong>
              {activeAdapter.audit_summary}
            </div>

            {activeAdapter.adapter === "memu" ? (
              <MemuView files={filteredFiles} />
            ) : activeAdapter.adapter === "mirix" ? (
              <MirixView files={filteredFiles} />
            ) : (
              <GenericUnitsView adapterData={activeAdapter} files={filteredFiles} />
            )}
          </>
        )}
      </section>
    </div>
  );
}
