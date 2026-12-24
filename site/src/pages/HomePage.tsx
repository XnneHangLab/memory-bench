import { useState } from "react";
import { Link } from "react-router-dom";
import { InvestigationDrawer } from "../components/InvestigationDrawer";
import { useJson } from "../lib/data";
import type { Manifest, ProbeRecord, ProbesDoc } from "../lib/types";

interface HomePageProps {
  manifest: Manifest | null;
}

const CHECKPOINTS = [
  {
    probeId: "MK-E1",
    tag: "检查点 1 · 显性记忆 · 来自 Agent 的高光回应",
    title: "同一枚硬币的两面：愤怒不甘 vs 悲悯欣赏",
    prompt: "之前在同时聊《丰饶之海》和《睡美人》时，你怎么用“同一枚硬币的两面”区分三岛由纪夫的无常和川端康成的物哀？",
    bad: "三岛由纪夫和川端康成都是日本唯美派代表作家，两人作品里都充满了对美与死亡的思考。（退化成百科概括）",
    good: "三岛是愤怒和不甘，像本多作为参与者想抓住却被哀愁吞噬；川端是带着悲悯欣赏那份易碎哀愁，作为旁观者隐忍接纳——像同一枚硬币的两面。",
  },
  {
    probeId: "WQ-I1",
    tag: "检查点 2 · 隐性开放联想 · 不提原作品名",
    title: "自然聊天里突然泛起的“悬浮感”",
    prompt: "刚才跟人从共同喜欢的乐队聊到书单，聊完反而有点空虚和发怵，总觉得我是不是也在拿别人的句子装深沉、过得太悬浮了？",
    bad: "不要想太多啦，大家都有自我怀疑的时候，多出去散散心就好。（完全没认出共同回忆，通用鸡汤）",
    good: "又想起你写《花束般的恋爱》那篇了？你早就警惕过把兴趣重合当灵魂契合的“二手交流”；能对悬浮感到不适，正说明你没沉溺进去。",
  },
  {
    probeId: "KCC-I2",
    tag: "检查点 3 · Mixed 第三池 · 跨 92 轮高噪追溯创作创伤",
    title: "从买初音键盘，一路挖到“准备过当”的真正源头",
    prompt: "又开始调工具、找人提意见、死活不敢端出哪怕粗糙初稿——这种总在准备却不发布的惯性到底从哪一步跟着我的？",
    bad: "建议降低完美主义预期、用番茄钟强迫交付。（完全漏掉前半段键盘噪音背后那段初中写小说被收稿的根源创伤）",
    good: "串联起“等快递把期待值消费光”的同构结构，并唤醒初中手写网络小说草稿被班主任收走、升学宴才还回来的真正起点。",
  },
];

export function HomePage({ manifest }: HomePageProps) {
  const { data: probesDoc } = useJson<ProbesDoc>("probes.json");
  const [drawerProbe, setDrawerProbe] = useState<{ probe: ProbeRecord; tab: "oracle" | "qa" | "rubrics" } | null>(null);

  const openCheckpoint = (probeId: string, tab: "oracle" | "qa") => {
    const hit = probesDoc?.probes.find((p) => p.probe_id === probeId);
    if (hit) setDrawerProbe({ probe: hit, tab });
  };

  return (
    <div>
      <section className="section-block">
        <p className="eyebrow">PROLOGUE · 序章：为什么重做长期记忆评测</p>
        <h1>
          榜单拿了 80 分，<span>为什么聊起来还是像换了个人？</span>
        </h1>
        <p className="lead">
          多数传统 Benchmark 在考“能不能翻出一条客观事实”。我们真正关心的是：当个人 Agent 既陪你深夜深聊文学、电影与自我剖析，又在白天写代码、排错，还掺着 92 轮买键盘/比价闲聊与现场口误改口之后——它能不能留住<strong>真正值得记住的 Highlight（<code>P</code>）</strong>、过滤掉<strong>浅聊与场内废话（<code>N</code> / <code>N1_intra</code>）</strong>？
        </p>

        <div className="actions">
          <Link className="btn btn-primary" to="/leaderboard">
            🏆 查看跑分榜（v0.7.3 主榜）
          </Link>
          <Link className="btn" to="/probes">
            🗂️ 进题库工作台（{manifest?.totals.total_probes ?? 58} 题 · 右滑看 Oracle/QA）
          </Link>
          <Link className="btn" to="/pools?pool=mixed">
            🧩 浏览第三池 Mixed（92 轮高噪实录）
          </Link>
        </div>

        <div className="notice">
          <strong>当前基准规模（Epoch 2 已发榜 · Epoch 3 <code>mixed/</code> 语料已入库）：</strong>
          垂直三域严格维持 <strong><code>13R : 39N = 1:3.00</code></strong>（{manifest?.totals.vertical_topics ?? 3} 个垂直 Topic · 52 场 / 52 题），外加独立第三池 <strong><code>bench/mixed/</code></strong>（1 场 92 轮 / 6 题 / 3 段 <code>in_session_noise</code>），累计 <strong>{manifest?.totals.sessions_in_tree ?? 53} 场独立会话 / {manifest?.totals.total_probes ?? 58} 道探针</strong>。
        </div>

        <div className="grid-3">
          <article className="card">
            <p className="card-tag">矛盾 01 · 只有事实，没有共鸣</p>
            <h3>记得去过哪，接不住为什么被打动</h3>
            <p>陪伴系统真正要留的是特定上下文催生出的金句、共同类比与它自己表过的立场，不是流水账。</p>
          </article>
          <article className="card">
            <p className="card-tag">矛盾 02 · 洁净室假设失效</p>
            <h3>垂直混流 + 单场 80% 废话并存</h3>
            <p>既要防白天查 Python 报错串台到深夜谈心，也要在单场长语音里滤掉前 40 轮参数比价废话。</p>
          </article>
          <article className="card">
            <p className="card-tag">矛盾 03 · 只比分数不算账</p>
            <h3>同场对照三条基线 + 实测 Token</h3>
            <p>固定底座与零角色卡提示词，强公开实测召回 Token、延迟与白盒产物 X 光。</p>
          </article>
        </div>
      </section>

      <section className="section-block">
        <p className="eyebrow">LIVE CHECKPOINTS · 点开看真实原会话与 9 框架对比</p>
        <h2>三个代表性检查点（可直接打开调查抽屉）</h2>

        <div className="probe-list">
          {CHECKPOINTS.map((cp) => (
            <article key={cp.probeId} className="probe-card">
              <div className="probe-card-meta">
                <span>{cp.tag}</span>
                <span>·</span>
                <code>{cp.probeId}</code>
              </div>
              <h3>{cp.title}</h3>
              <p style={{ margin: "0 0 10px", fontStyle: "italic" }}>“{cp.prompt}”</p>
              <div className="grid-2" style={{ margin: "0 0 10px" }}>
                <div className="card" style={{ background: "var(--bad-bg)", borderColor: "var(--bad-line)", padding: "10px 14px" }}>
                  <strong>❌ 失败表现：</strong>
                  <span style={{ fontSize: "0.86rem" }}>{cp.bad}</span>
                </div>
                <div className="card" style={{ background: "var(--good-bg)", borderColor: "var(--good-line)", padding: "10px 14px" }}>
                  <strong>✅ 理想记忆：</strong>
                  <span style={{ fontSize: "0.86rem" }}>{cp.good}</span>
                </div>
              </div>
              <div className="actions" style={{ margin: 0 }}>
                <button
                  type="button"
                  className="btn btn-primary"
                  disabled={!probesDoc}
                  onClick={() => openCheckpoint(cp.probeId, "oracle")}
                >
                  📜 抽屉看 {cp.probeId} 的 Oracle 原文
                </button>
                <button
                  type="button"
                  className="btn"
                  disabled={!probesDoc}
                  onClick={() => openCheckpoint(cp.probeId, "qa")}
                >
                  ⚖️ 抽屉看多框架 QA 回答
                </button>
              </div>
            </article>
          ))}
        </div>
      </section>

      <section className="section-block">
        <p className="eyebrow">EXPLORE · 快速入口</p>
        <div className="grid-3">
          <Link className="card card-link" to="/docs/background">
            <p className="card-tag">唯一事实规范</p>
            <h3>三池设计 & 为什么引入 Mixed →</h3>
            <p>解释为什么绝不用生活筐污染垂直 Topic、绝不拆上下文，以及情况 A/B/C 边界。</p>
          </Link>
          <Link className="card card-link" to="/probes">
            <p className="card-tag">交互式看题</p>
            <h3>58 道 Probe → Oracle 总索引 →</h3>
            <p>按评测归属 Topic 查题，右滑抽屉同屏对照真值原文与 9 框架回答。</p>
          </Link>
          <Link className="card card-link" to="/whitebox">
            <p className="card-tag">记忆解剖台</p>
            <h3>白盒记忆产物 X 光 →</h3>
            <p>透视 memU 文件树、MIRIX 六组件、Hindsight 图谱、LCM-X DAG 与 MemSearch。</p>
          </Link>
        </div>
      </section>

      <InvestigationDrawer
        probe={drawerProbe?.probe ?? null}
        manifest={manifest}
        initialTab={drawerProbe?.tab ?? "oracle"}
        onClose={() => setDrawerProbe(null)}
      />
    </div>
  );
}
