import { motion } from "motion/react";

export interface ChartBarItem {
  name: string;
  base: string;
  tag: string;
  p: number;
  n: number;
  tok: number;
}

interface BarChartsProps {
  items: ChartBarItem[];
  oracleP: number;
  fullP: number;
}

export function BarCharts({ items, oracleP, fullP }: BarChartsProps) {
  if (!items.length) return null;

  const padL = 34;
  const padR = 14;
  const padT = 18;
  const padB = 38;
  const w1 = Math.max(items.length > 5 ? 540 : 440, padL + padR + items.length * 58);
  const h1 = 238;
  const plotW = w1 - padL - padR;
  const plotH = h1 - padT - padB;

  const yP = (val: number) => padT + plotH * (1 - Math.max(0, Math.min(100, val)) / 100);
  const baseY = yP(0);
  const groupW = plotW / items.length;
  const barW = items.length > 9 ? 17 : items.length > 5 ? 19 : 24;
  const gap = items.length > 5 ? 4 : 6;

  // Chart 2: Token consumption
  const maxNameLen = Math.max(8, ...items.map((x) => x.name.length));
  const pad2L = Math.max(items.length > 5 ? 110 : 74, Math.min(182, Math.round(maxNameLen * 6.5 + 14)));
  const pad2R = 138;
  const pad2T = 16;
  const pad2B = 26;
  const w2 = Math.max(540, pad2L + 270 + pad2R);
  const h2 = Math.max(238, pad2T + pad2B + items.length * 22);
  const plot2W = w2 - pad2L - pad2R;
  const plot2H = h2 - pad2T - pad2B;
  const maxTokAxis = Math.max(1200, ...items.map((x) => x.tok)) * 1.1;
  const xT = (val: number) => pad2L + plot2W * (Math.max(0, val) / maxTokAxis);

  const ticks =
    maxTokAxis > 12000
      ? [0, 5000, 10000, 15000, 20000, 25000].filter((t) => t <= maxTokAxis)
      : maxTokAxis > 6500
        ? [0, 2000, 4000, 6000, 8000, 10000].filter((t) => t <= maxTokAxis)
        : [0, 1000, 2000, 4000, 5500].filter((t) => t <= maxTokAxis);

  const rowH = plot2H / items.length;
  const bh = items.length > 5 ? 15 : 20;

  return (
    <div>
      <div className="chart-legend">
        <span>
          <i className="chart-dot" style={{ background: "#5672cd" }} />
          P（正题唤醒 · 理想 100）
        </span>
        <span>
          <i className="chart-dot" style={{ background: "#d9534f" }} />
          N（污染惩罚 · 理想 0）
        </span>
        <span>
          <i className="chart-dot" style={{ background: "#1f9d78" }} />
          平均实测召回 Token 消耗
        </span>
        <span>
          <i className="chart-dot" style={{ background: "#d97706" }} />
          full-history 橙线 P={fullP.toFixed(1)}
        </span>
      </div>

      <div className="chart-grid">
        <div className="chart-box">
          <h3>Positive P vs Negative N（动态对比）</h3>
          <svg viewBox={`0 0 ${w1} ${h1}`} role="img" aria-label="各框架 P 与 N 对比">
            {[0, 25, 50, 75, 100].map((tick) => {
              const yt = yP(tick);
              return (
                <g key={tick}>
                  <line x1={padL} y1={yt} x2={w1 - padR} y2={yt} stroke="currentColor" strokeOpacity={0.12} strokeWidth={1} />
                  <text x={padL - 6} y={yt + 3.5} textAnchor="end" fontSize={10} fill="currentColor" opacity={0.65}>
                    {tick}
                  </text>
                </g>
              );
            })}

            <line x1={padL} y1={yP(oracleP)} x2={w1 - padR} y2={yP(oracleP)} stroke="#1e9e68" strokeDasharray="4 3" strokeWidth={1.3} />
            <text x={w1 - padR} y={yP(oracleP) - 4} textAnchor="end" fontSize={9.5} fontWeight={600} fill="#1e9e68">
              oracle P={oracleP.toFixed(1)}
            </text>
            <line x1={padL} y1={yP(fullP)} x2={w1 - padR} y2={yP(fullP)} stroke="#d97706" strokeDasharray="4 3" strokeWidth={1.2} />

            {items.map((it, idx) => {
              const cx = padL + groupW * (idx + 0.5);
              const x1 = cx - barW - gap / 2;
              const x2 = cx + gap / 2;
              const yp = yP(it.p);
              const yn = yP(it.n);
              const hp = Math.max(2, baseY - yp);
              const hn = Math.max(2, baseY - yn);
              const subLbl =
                it.tag === "cn-bm25"
                  ? "[cn-bm25]"
                  : it.tag === "always-retrieve"
                    ? "[no-route]"
                    : it.tag === "pure-rag"
                      ? "[pure-rag]"
                      : `(${it.tag})`;
              return (
                <g key={it.name}>
                  <motion.rect
                    x={x1}
                    width={barW}
                    rx={4}
                    fill="#5672cd"
                    initial={{ y: baseY, height: 0 }}
                    animate={{ y: yp, height: hp }}
                    transition={{ type: "spring", stiffness: 220, damping: 24 }}
                  />
                  <text x={x1 + barW / 2} y={yp - 4} textAnchor="middle" fontSize={9.5} fontWeight={700} fill="currentColor">
                    {it.p.toFixed(1)}
                  </text>
                  <motion.rect
                    x={x2}
                    width={barW}
                    rx={4}
                    fill="#d9534f"
                    initial={{ y: baseY, height: 0 }}
                    animate={{ y: yn, height: hn }}
                    transition={{ type: "spring", stiffness: 220, damping: 24 }}
                  />
                  <text x={x2 + barW / 2} y={yn - 4} textAnchor="middle" fontSize={9.5} fontWeight={700} fill="currentColor">
                    {it.n.toFixed(1)}
                  </text>
                  <text x={cx} y={h1 - 15} textAnchor="middle" fontSize={10.2} fontWeight={700} fill="currentColor">
                    {it.base}
                  </text>
                  <text x={cx} y={h1 - 3} textAnchor="middle" fontSize={8.8} fill="currentColor" opacity={0.72}>
                    {subLbl}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>

        <div className="chart-box">
          <h3>平均实测召回 Token 消耗（越少越克制）</h3>
          <svg viewBox={`0 0 ${w2} ${h2}`} role="img" aria-label="各框架平均实测召回 Token 与 P/N 对照">
            {ticks.map((tick) => {
              const xt = xT(tick);
              const lbl = tick >= 1000 ? `${(tick / 1000).toFixed(tick % 1000 === 0 ? 0 : 1)}k` : "0";
              return (
                <g key={tick}>
                  <line
                    x1={xt}
                    y1={pad2T}
                    x2={xt}
                    y2={h2 - pad2B}
                    stroke="currentColor"
                    strokeDasharray={tick === 1000 || tick === 5000 ? "4 3" : undefined}
                    strokeOpacity={tick === 1000 || tick === 5000 ? 0.35 : 0.12}
                    strokeWidth={1}
                  />
                  <text x={xt} y={h2 - 8} textAnchor="middle" fontSize={9.5} fill="currentColor" opacity={0.65}>
                    {lbl}
                  </text>
                </g>
              );
            })}

            {items.map((it, idx) => {
              const cy = pad2T + rowH * (idx + 0.5);
              const yBar = cy - bh / 2;
              const wTok = Math.max(4, xT(it.tok) - pad2L);
              return (
                <g key={it.name}>
                  <text x={pad2L - 8} y={cy + 3.5} textAnchor="end" fontSize={9.8} fontWeight={700} fill="currentColor">
                    {it.name}
                  </text>
                  <motion.rect
                    x={pad2L}
                    y={yBar}
                    height={bh}
                    rx={4}
                    fill="#1f9d78"
                    initial={{ width: 0 }}
                    animate={{ width: wTok }}
                    transition={{ type: "spring", stiffness: 220, damping: 24 }}
                  />
                  <text x={pad2L + wTok + 6} y={cy + 3.5} fontSize={9} fontWeight={600} fill="currentColor">
                    {Math.round(it.tok)} tok · P={it.p.toFixed(1)} · N={it.n.toFixed(1)}
                  </text>
                </g>
              );
            })}
          </svg>
        </div>
      </div>
    </div>
  );
}
