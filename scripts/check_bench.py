"""Validate the symmetric Topic/Rubrics Bench tree; optionally render docs/storytalk.html or build mixed replay bundles.

Usage:
  python scripts/check_bench.py                 # validate bench/tree.json and every bench/topics/** JSON
  python scripts/check_bench.py --render          # validate and render docs/storytalk.html
  python scripts/check_bench.py --render --check  # validate and fail if docs/storytalk.html is stale
  python scripts/check_bench.py --build-replay    # also build deterministic mixed replay bundle in bench/generated/
"""
import argparse
import html
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import site_nav  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
TOPICS_DIR = BENCH / "topics"
DOCS = ROOT / "docs"
TREE_PATH = BENCH / "tree.json"
VALID_ROLES = {"user", "assistant", "toolResult", "custom_message"}
VALID_PROBE_KINDS = {"explicit", "implicit"}
SPEAKERS = {"user": "你", "assistant": "它"}


def fail(msg: str) -> None:
    raise SystemExit(f"FAIL: {msg}")


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def load_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        fail(f"Cannot parse {path.relative_to(ROOT)}: {exc}")


def validate_resource(data: dict, rel: str) -> None:
    resource = data.get("resource")
    if not isinstance(resource, list) or not resource:
        fail(f"{rel} must have non-empty 'resource' list")
    for idx, sess in enumerate(resource, start=1):
        msgs = sess.get("messages")
        if not isinstance(msgs, list) or not msgs:
            fail(f"{rel} resource[{idx}] must have non-empty 'messages'")
        for m_idx, msg in enumerate(msgs, start=1):
            role = msg.get("role")
            if role not in VALID_ROLES:
                fail(f"{rel} resource[{idx}].messages[{m_idx}] invalid role {role!r}")
            content = msg.get("content")
            if not isinstance(content, str):
                fail(f"{rel} resource[{idx}].messages[{m_idx}] content must be string")
            if role == "assistant":
                tcs = msg.get("tool_calls", [])
                if tcs and not isinstance(tcs, list):
                    fail(f"{rel} resource[{idx}].messages[{m_idx}] tool_calls must be list")
                if not content.strip() and not tcs:
                    fail(f"{rel} resource[{idx}].messages[{m_idx}] empty assistant content and no tool_calls")
            elif role in ("user", "custom_message") and not content.strip():
                fail(f"{rel} resource[{idx}].messages[{m_idx}] empty content")


def validate_tree() -> tuple[dict, dict[str, dict], dict[str, dict]]:
    if not TREE_PATH.is_file():
        fail("Missing bench/tree.json")
    tree = load_json(TREE_PATH)

    card_path = ROOT / tree.get("companion_card", "")
    if not card_path.is_file():
        fail(f"Missing companion_card {tree.get('companion_card')!r}")
    load_json(card_path)

    topics = tree.get("topics", {})
    if not topics or "storytalk" not in topics:
        fail("tree.json must define 'topics' including 'storytalk'")

    rubric_nodes: dict[str, dict] = {}
    no_rubric_nodes: dict[str, dict] = {}
    declared_paths: set[Path] = set()
    total_probes = 0
    explicit_count = 0
    implicit_count = 0
    pending_rubrics_count = 0

    for topic_id, topic_cfg in topics.items():
        for entry in topic_cfg.get("rubrics", []):
            rel = entry["path"]
            p = ROOT / rel
            if not p.is_file():
                fail(f"Missing rubrics node {rel}")
            if f"/{topic_id}/rubrics/" not in rel.replace("\\", "/"):
                fail(f"{rel} must live under bench/topics/{topic_id}/rubrics/")
            declared_paths.add(p.resolve())
            data = load_json(p)
            if data.get("id") != entry["id"]:
                fail(f"{rel} id {data.get('id')!r} != tree id {entry['id']!r}")
            if not data.get("title"):
                fail(f"{rel} missing 'title'")
            validate_resource(data, rel)

            is_pending = data.get("rubrics_status") == "pending"
            probes = data.get("probes")
            if is_pending:
                pending_rubrics_count += 1
                if not isinstance(data.get("summary"), str) or not data["summary"].strip():
                    fail(f"{rel} pending rubrics node must define non-empty 'summary'")
                for req_list_key in ("conclusions", "reusable_experience", "history_links"):
                    val = data.get(req_list_key)
                    if not isinstance(val, list) or not val or not all(isinstance(x, str) and x.strip() for x in val):
                        fail(f"{rel} pending rubrics node must define non-empty '{req_list_key}' string list")
                if not isinstance(probes, list):
                    fail(f"{rel} pending rubrics node 'probes' must be a list (can be empty)")
            else:
                if not isinstance(probes, list) or not probes:
                    fail(f"{rel} rubrics node must define at least one probe")

            session_count = len(data["resource"])
            probe_ids = set()
            for probe in probes:
                pid = probe.get("id")
                if not pid or pid in probe_ids:
                    fail(f"{rel} duplicate or missing probe id {pid!r}")
                probe_ids.add(pid)
                kind = probe.get("kind")
                if kind not in VALID_PROBE_KINDS:
                    fail(f"{rel} probe {pid} invalid kind {kind!r}")
                if kind == "explicit":
                    explicit_count += 1
                else:
                    implicit_count += 1
                after = probe.get("after_session")
                if not isinstance(after, int) or not (1 <= after <= session_count):
                    fail(f"{rel} probe {pid} invalid after_session {after!r}")
                if not probe.get("question", "").strip():
                    fail(f"{rel} probe {pid} empty question")
                if not probe.get("must"):
                    fail(f"{rel} probe {pid} empty must criteria")
                if not probe.get("must_not"):
                    fail(f"{rel} probe {pid} empty must_not criteria")
                total_probes += 1
            rubric_nodes[entry["id"]] = data

        for entry in topic_cfg.get("no_rubrics", []):
            rel = entry["path"]
            p = ROOT / rel
            if not p.is_file():
                fail(f"Missing no-rubrics node {rel}")
            if f"/{topic_id}/no-rubrics/" not in rel.replace("\\", "/"):
                fail(f"{rel} must live under bench/topics/{topic_id}/no-rubrics/")
            declared_paths.add(p.resolve())
            data = load_json(p)
            if data.get("id") != entry["id"]:
                fail(f"{rel} id {data.get('id')!r} != tree id {entry['id']!r}")
            if data.get("topic") != topic_id:
                fail(f"{rel} topic {data.get('topic')!r} != {topic_id!r}")
            if not data.get("title"):
                fail(f"{rel} missing 'title'")
            if data.get("probes"):
                fail(f"{rel} in no-rubrics/ must not carry probes")
            validate_resource(data, rel)
            no_rubric_nodes[entry["id"]] = data

    actual_files = {p.resolve() for p in TOPICS_DIR.rglob("*.json")}
    if actual_files != declared_paths:
        extra = [str(p.relative_to(ROOT)) for p in sorted(actual_files - declared_paths)]
        fail(f"Unindexed JSON files in bench/topics/: {extra}")

    for preset_name, preset in tree.get("replay_presets", {}).items():
        if preset.get("target_topic") not in topics:
            fail(f"replay_presets.{preset_name} unknown target_topic {preset.get('target_topic')!r}")
        for tid in preset.get("interference_topics", []):
            if tid not in topics:
                fail(f"replay_presets.{preset_name} unknown interference_topic {tid!r}")

    active_rubrics_count = len(rubric_nodes) - pending_rubrics_count
    print(
        f"PASS: {len(topics)} topics, {active_rubrics_count} active rubrics nodes "
        f"(+{pending_rubrics_count} pending candidates), {len(no_rubric_nodes)} no-rubrics nodes, "
        f"{total_probes} probes (explicit={explicit_count}, implicit={implicit_count})"
    )
    return tree, rubric_nodes, no_rubric_nodes


def render_messages(messages: list[dict]) -> str:
    blocks = []
    for m in messages:
        role = m["role"]
        content = m.get("content", "")
        if role in SPEAKERS:
            tcs = m.get("tool_calls", [])
            tc_html = ""
            if tcs:
                tc_items = "".join(
                    f"<li><code>{esc(tc.get('name', '?'))}</code>: <code>{esc(json.dumps(tc.get('arguments', {}), ensure_ascii=False)[:240])}</code></li>"
                    for tc in tcs
                )
                tc_html = (
                    f'<details style="margin:4px 0 8px 28px;"><summary>toolCall × {len(tcs)}</summary>'
                    f'<ul class="checks">{tc_items}</ul></details>'
                )
            body_html = esc(content) if content.strip() else "<em>(tool call only)</em>"
            blocks.append(f'<p class="turn"><span class="who">{SPEAKERS[role]}</span>{body_html}</p>{tc_html}')
        elif role == "toolResult":
            tname = m.get("tool_name") or "tool"
            blocks.append(
                f'<details style="margin:4px 0 8px 28px;"><summary>toolResult ({esc(tname)} · {len(content):,} chars)</summary>'
                f'<pre style="white-space:pre-wrap;word-break:break-word;max-height:260px;overflow:auto;">{esc(content[:2000])}{"..." if len(content) > 2000 else ""}</pre></details>'
            )
        elif role == "custom_message":
            ctype = m.get("custom_type") or "custom"
            blocks.append(
                f'<details style="margin:4px 0 8px 28px;"><summary>custom_message ({esc(ctype)} · {len(content):,} chars)</summary>'
                f'<pre style="white-space:pre-wrap;word-break:break-word;max-height:220px;overflow:auto;">{esc(content[:2000])}{"..." if len(content) > 2000 else ""}</pre></details>'
            )
    return "".join(blocks)


def render_probes_html(probes: list[dict], kind_labels: dict[str, str]) -> list[str]:
    probes_html = []
    for p in probes:
        k_label = kind_labels[p["kind"]]
        must_html = "".join(f"<li><span class=\"check-kind\">必须</span>{esc(m)}</li>" for m in p["must"])
        must_not_html = "".join(f"<li><span class=\"check-kind\">不得</span>{esc(m)}</li>" for m in p["must_not"])
        rmn = p.get("retrieval_must_not", [])
        rmn_html = (
            f'<li><span class="check-kind">禁召回</span>{esc(" / ".join(rmn))}</li>'
            if rmn else ""
        )
        probes_html.append(
            f'<div class="tl-check" style="margin:12px 0 !important;">'
            f'<p class="tl-day">{esc(p["id"])} · {esc(k_label)}</p>'
            f'<p><strong>“{esc(p["question"])}”</strong></p>'
            f'<details><summary>判定标准与为什么需要记忆</summary>'
            f'<ul class="checks">'
            f'<li><span class="check-kind">考点</span>{esc(p.get("why_needs_memory", ""))}</li>'
            f'{must_html}{must_not_html}{rmn_html}'
            f'</ul></details></div>'
        )
    return probes_html


def render_storytalk_html(tree: dict, rubric_nodes: dict[str, dict], no_rubric_nodes: dict[str, dict]) -> str:
    card = load_json(ROOT / tree["companion_card"])
    card_rows = [
        ("名字", card["name"]),
        ("身份", card["identity"]),
        ("性格", card["personality"]),
        ("价值观", card["values"]),
        ("边界", card["boundaries"]),
        ("文风", card["style"]),
    ]
    card_table = "".join(f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in card_rows)

    kind_labels = {"explicit": "显性（一跳聚焦）", "implicit": "隐性（开放联想）"}
    storytalk_entries = tree["topics"]["storytalk"]["rubrics"]
    total_probes = sum(len(rubric_nodes[e["id"]]["probes"]) for e in storytalk_entries)
    explicit_count = sum(1 for e in storytalk_entries for p in rubric_nodes[e["id"]]["probes"] if p["kind"] == "explicit")
    implicit_count = total_probes - explicit_count

    node_blocks = []
    for idx, entry in enumerate(storytalk_entries, start=1):
        node = rubric_nodes[entry["id"]]
        msgs_html = "".join(render_messages(s["messages"]) for s in node["resource"])
        tags_html = "".join(f"<span>{esc(t)}</span>" for t in node.get("tags", []))
        probes_html = render_probes_html(node["probes"], kind_labels)

        node_blocks.append(
            f'<li class="tl-check">'
            f'<p class="tl-day">rubrics/ · Node {idx:02d} · {esc(node["id"])}</p>'
            f'<h3>{esc(node["title"])}</h3>'
            f'<p>{esc(entry["goal"])}</p>'
            f'<details><summary>对话片段（{sum(len(s["messages"]) for s in node["resource"])} 轮）</summary>'
            f'<div style="margin-top:10px;">{msgs_html}</div></details>'
            f'{"".join(probes_html)}'
            f'<p class="tags">{tags_html}</p>'
            f'</li>'
        )

    other_topic_blocks = []
    other_count = 0
    in_topic_no_rubrics = tree["topics"]["storytalk"].get("no_rubrics", [])
    for entry in in_topic_no_rubrics:
        other_count += 1
        node = no_rubric_nodes[entry["id"]]
        msgs_html = "".join(render_messages(s["messages"]) for s in node["resource"])
        kw_html = "".join(f"<span>{esc(k)}</span>" for k in node.get("keywords", []))
        other_topic_blocks.append(
            f'<li class="tl-event">'
            f'<p class="tl-day">topics/storytalk/no-rubrics/ · 同场普通对话</p>'
            f'<strong>{esc(node["title"])}</strong>'
            f'<details style="margin-top:6px;"><summary>展开对照对话（无 Rubrics，StoryTalk 评测时计入 N）</summary>'
            f'<div style="margin-top:8px;">{msgs_html}</div></details>'
            f'<p class="tags">{kw_html}</p>'
            f'</li>'
        )
    coding_rubric_entries = tree["topics"].get("coding", {}).get("rubrics", [])
    coding_pending_count = sum(1 for e in coding_rubric_entries if rubric_nodes[e["id"]].get("rubrics_status") == "pending")
    coding_active_count = len(coding_rubric_entries) - coding_pending_count
    coding_no_rubrics_count = len(tree["topics"].get("coding", {}).get("no_rubrics", []))

    for topic_id, topic_cfg in tree["topics"].items():
        if topic_id == "storytalk":
            continue
        for bucket_name, entries in (("rubrics", topic_cfg.get("rubrics", [])), ("no-rubrics", topic_cfg.get("no_rubrics", []))):
            for entry in entries:
                other_count += 1
                node = rubric_nodes.get(entry["id"]) or no_rubric_nodes[entry["id"]]
                msgs_html = "".join(render_messages(s["messages"]) for s in node["resource"])
                kw_html = "".join(f"<span>{esc(k)}</span>" for k in (node.get("keywords") or node.get("tags", [])))
                is_pending = node.get("rubrics_status") == "pending"
                node_probes = node.get("probes", [])
                if bucket_name == "rubrics":
                    status_tag = "（已清洗候选 · 待定 Rubrics）" if is_pending else f"（已定 Rubrics · {len(node_probes)} 道探针）"
                else:
                    status_tag = ""
                summary_html = f'<p>{esc(node["summary"])}</p>' if node.get("summary") else ""
                takeaway_html = ""
                if node.get("conclusions") or node.get("reusable_experience") or node.get("history_links"):
                    concl_lis = "".join(f"<li><span class=\"check-kind\">结论</span>{esc(c)}</li>" for c in node.get("conclusions", []))
                    reusable_lis = "".join(f"<li><span class=\"check-kind\">经验</span>{esc(r)}</li>" for r in node.get("reusable_experience", []))
                    link_as = " · ".join(
                        f'<a href="{esc(u)}" target="_blank" rel="noopener">{esc(u.removeprefix("https://github.com/"))}</a>'
                        for u in node.get("history_links", [])
                    )
                    takeaway_label = (
                        "可提炼结论与可核查 History Links（暂未定 Rubrics）"
                        if is_pending
                        else "提炼结论、可复用经验与 History Links"
                    )
                    takeaway_html = (
                        f'<details style="margin-top:6px;"><summary>{takeaway_label}</summary>'
                        f'<ul class="checks">{concl_lis}{reusable_lis}</ul>'
                        f'<p style="margin-top:6px;"><strong>History Links：</strong>{link_as}</p></details>'
                    )
                node_probes_html = ""
                if node_probes:
                    c_exp = sum(1 for p in node_probes if p["kind"] == "explicit")
                    c_imp = len(node_probes) - c_exp
                    rendered_probes = "".join(render_probes_html(node_probes, kind_labels))
                    node_probes_html = (
                        f'<details style="margin-top:6px;"><summary>Coding Rubrics 探针（{len(node_probes)} 道：{c_exp} 显性 + {c_imp} 隐性）</summary>'
                        f'<div style="margin-top:8px;">{rendered_probes}</div></details>'
                    )
                other_topic_blocks.append(
                    f'<li class="tl-event">'
                    f'<p class="tl-day">topics/{esc(topic_id)}/{esc(bucket_name)}/{esc(status_tag)} · 对抗 Topic：{esc(topic_cfg["name"])}</p>'
                    f'<strong>{esc(node["title"])}</strong>'
                    f'{summary_html}'
                    f'{takeaway_html}'
                    f'{node_probes_html}'
                    f'<details style="margin-top:6px;"><summary>展开对照对话（{sum(len(s["messages"]) for s in node["resource"])} 轮，StoryTalk 评测时作为跨 Topic 干扰）</summary>'
                    f'<div style="margin-top:8px;">{msgs_html}</div></details>'
                    f'<p class="tags">{kw_html}</p>'
                    f'</li>'
                )

    chrome = site_nav.chrome("storytalk.html", site_nav.BADGES["storytalk.html"])
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Companion Memory · StoryTalk 作品讨论 Topic：rubrics/ 下 {len(storytalk_entries)} 个对话 Node、{total_probes} 道显隐探针与 {other_count} 条跨 Topic 干扰样本。">
  <title>Companion Memory · 题库 StoryTalk</title>
  <link rel="icon" type="image/png" sizes="512x512" href="assets/memu-icon.png">
  <script src="theme.js?v=2"></script>
  <link rel="stylesheet" href="style.css">
</head>
<body>
<a class="skip" href="#main">跳到正文</a>
{chrome}
<main id="main">

<section class="page-hero">
  <p class="eyebrow">TOPIC / StoryTalk · 作品讨论 v0.2</p>
  <h1>StoryTalk：<span>{len(storytalk_entries)} 个 Rubrics Node 与 {total_probes} 道显隐探针</span></h1>
  <p class="lead">本页由 <code>bench/tree.json</code> 与 <code>bench/topics/</code> 自动渲染生成。我们当前聚焦做好两个严格保持边界纯正、互为对抗的 Topic：<strong>StoryTalk</strong>（作品讨论）与 <strong>Coding</strong>（编程与软件工程），每个目录下严格分为 <code>rubrics/</code> 与 <code>no-rubrics/</code>。当被测目标为 <strong>StoryTalk</strong> 时，<code>storytalk/rubrics/</code> 计入 <code>P</code>，而 <code>storytalk/no-rubrics/</code> 与 <code>coding/</code> 混入 <code>memorize</code> 后计入抗干扰 <code>N</code>。详细计分见 <a href="rubrics.html">评分标准与 Rubrics</a>。</p>
  <div class="notice"><strong>当前规模：</strong><code>storytalk/rubrics/</code> {len(storytalk_entries)} 个对话 Node（{explicit_count} 显性 + {implicit_count} 隐性探针） · 同域普通数据 <code>storytalk/no-rubrics/</code> {len(in_topic_no_rubrics)} 条 · 对抗 Topic <code>coding/</code> {other_count - len(in_topic_no_rubrics)} 个节点（<code>coding/rubrics/</code> {len(coding_rubric_entries)} 个，含已定 Rubrics {coding_active_count} 个；<code>coding/no-rubrics/</code> {coding_no_rubrics_count} 条）。本地可通过 <code>python scripts/check_bench.py --build-replay</code> 生成双向混合回放包。</div>
</section>

<section id="card">
  <p class="eyebrow">01 / COMPANION CARD</p>
  <h2>角色卡：大肥鱼</h2>
  <p>{esc(card["note"])}</p>
  <div class="table-wrap"><table><tbody>{card_table}</tbody></table></div>
</section>

<section id="nodes">
  <p class="eyebrow">02 / STORYTALK RUBRICS NODES</p>
  <h2>StoryTalk · rubrics/ 下的八个对话 Node</h2>
  <p>“你”是用户，“它”是 <code>大肥鱼</code>。每个 Node 既挂着<strong>显性探针</strong>（一跳或简单多跳，每题只问一件事），也挂着<strong>隐性探针</strong>（不提原作品、不提上次聊过，在开放闲聊中测试主动联想）。</p>
  <ol class="timeline">
    {"".join(node_blocks)}
  </ol>
</section>

<section id="distractors">
  <p class="eyebrow">03 / ADVERSARIAL TOPIC</p>
  <h2>对抗 Topic 样本（Coding）</h2>
  <p>在 <code>StoryTalk</code> 评测中，跨 Topic 干扰来自纯正的编程对抗 Topic <strong><code>coding/</code></strong>（严格只收软件编程与代码调试对话，不混入非编程调参）。<strong>没有“垃圾数据”</strong>——<code>coding/</code> 在做编程评测时本身就是目标 Topic。</p>
  <ol class="timeline">
    {"".join(other_topic_blocks)}
  </ol>
</section>

<section id="coverage">
  <p class="eyebrow">04 / COVERAGE</p>
  <h2>题库覆盖统计</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>目录与类别</th><th>条目</th><th>数量</th></tr></thead>
    <tbody>
      <tr><th><code>topics/storytalk/rubrics/</code></th><td>高质量对话 Nodes（计入 <code>P</code>）</td><td>{len(storytalk_entries)}</td></tr>
      <tr><th>显性探针</th><td>Explicit（一跳聚焦核心要点与边界）</td><td>{explicit_count}</td></tr>
      <tr><th>隐性探针</th><td>Implicit（不指名道姓的开放联想）</td><td>{implicit_count}</td></tr>
      <tr><th><code>topics/storytalk/no-rubrics/</code></th><td>同域浅层一问一答普通数据（计入 <code>N</code>）</td><td>{len(in_topic_no_rubrics)}</td></tr>
      <tr><th><code>topics/coding/no-rubrics/</code></th><td>Coding 常规单点排错与语法问答（在 StoryTalk 中计入 <code>N</code>）</td><td>{coding_no_rubrics_count}</td></tr>
      <tr><th><code>topics/coding/rubrics/</code></th><td>Coding 高质量节点（已定 Rubrics：{coding_active_count}；待定候选：{coding_pending_count}）</td><td>{len(coding_rubric_entries)}</td></tr>
    </tbody>
  </table></div>
</section>

<div class="pager">
  <a href="background.html">← 回到项目背景</a>
  <a href="coding.html">浏览 Coding 题库 →</a>
</div>

<footer>Companion Memory · StoryTalk 题库 v0.2（由 <code>scripts/check_bench.py --render</code> 生成） · <a href="#main">返回顶部</a></footer>
</main></div>
</body>
</html>
"""


def render_coding_html(tree: dict, rubric_nodes: dict[str, dict], no_rubric_nodes: dict[str, dict]) -> str:
    coding_cfg = tree["topics"]["coding"]
    coding_entries = coding_cfg.get("rubrics", [])
    coding_no_rubrics = coding_cfg.get("no_rubrics", [])
    kind_labels = {"explicit": "显性（一跳聚焦）", "implicit": "隐性（开放联想）"}

    total_probes = sum(len(rubric_nodes[e["id"]]["probes"]) for e in coding_entries)
    explicit_count = sum(1 for e in coding_entries for p in rubric_nodes[e["id"]]["probes"] if p["kind"] == "explicit")
    implicit_count = total_probes - explicit_count
    pending_count = sum(1 for e in coding_entries if rubric_nodes[e["id"]].get("rubrics_status") == "pending")
    active_count = len(coding_entries) - pending_count

    node_blocks = []
    for idx, entry in enumerate(coding_entries, start=1):
        node = rubric_nodes[entry["id"]]
        msgs_html = "".join(render_messages(s["messages"]) for s in node["resource"])
        tags_html = "".join(f"<span>{esc(t)}</span>" for t in node.get("tags", []))
        is_pending = node.get("rubrics_status") == "pending"
        status_badge = " · 待定 Rubrics" if is_pending else ""
        desc_text = node.get("summary") or entry.get("goal", "")

        takeaway_html = ""
        if node.get("conclusions") or node.get("reusable_experience") or node.get("history_links"):
            concl_lis = "".join(f'<li><span class="check-kind">结论</span>{esc(c)}</li>' for c in node.get("conclusions", []))
            reusable_lis = "".join(f'<li><span class="check-kind">经验</span>{esc(r)}</li>' for r in node.get("reusable_experience", []))
            link_as = " · ".join(
                f'<a href="{esc(u)}" target="_blank" rel="noopener">{esc(u.removeprefix("https://github.com/"))}</a>'
                for u in node.get("history_links", [])
            )
            takeaway_html = (
                f'<details style="margin:8px 0;"><summary>提炼结论、可复用经验与 History Links</summary>'
                f'<ul class="checks">{concl_lis}{reusable_lis}</ul>'
                f'<p style="margin-top:6px;"><strong>History Links：</strong>{link_as}</p></details>'
            )

        probes_html = render_probes_html(node["probes"], kind_labels)
        node_blocks.append(
            f'<li class="tl-check">'
            f'<p class="tl-day">rubrics/ · Node {idx:02d} · {esc(node["id"])}{esc(status_badge)}</p>'
            f'<h3>{esc(node["title"])}</h3>'
            f'<p>{esc(desc_text)}</p>'
            f'{takeaway_html}'
            f'<details><summary>对话片段（{sum(len(s["messages"]) for s in node["resource"])} 轮，含真实工具调用与检索输出）</summary>'
            f'<div style="margin-top:10px;">{msgs_html}</div></details>'
            f'{"".join(probes_html)}'
            f'<p class="tags">{tags_html}</p>'
            f'</li>'
        )

    no_rubric_blocks = []
    for entry in coding_no_rubrics:
        node = no_rubric_nodes[entry["id"]]
        msgs_html = "".join(render_messages(s["messages"]) for s in node["resource"])
        kw_html = "".join(f"<span>{esc(k)}</span>" for k in node.get("keywords", []))
        no_rubric_blocks.append(
            f'<li class="tl-event">'
            f'<p class="tl-day">topics/coding/no-rubrics/ · 同域浅层普通对话</p>'
            f'<strong>{esc(node["title"])}</strong>'
            f'<details style="margin-top:6px;"><summary>展开对照对话（{sum(len(s["messages"]) for s in node["resource"])} 轮，无 Rubrics，Coding 评测时计入 N）</summary>'
            f'<div style="margin-top:8px;">{msgs_html}</div></details>'
            f'<p class="tags">{kw_html}</p>'
            f'</li>'
        )

    other_topic_blocks = []
    other_count = 0
    for topic_id, topic_cfg in tree["topics"].items():
        if topic_id == "coding":
            continue
        for bucket_name, entries in (("rubrics", topic_cfg.get("rubrics", [])), ("no-rubrics", topic_cfg.get("no_rubrics", []))):
            for entry in entries:
                other_count += 1
                node = rubric_nodes.get(entry["id"]) or no_rubric_nodes[entry["id"]]
                msgs_html = "".join(render_messages(s["messages"]) for s in node["resource"])
                kw_html = "".join(f"<span>{esc(k)}</span>" for k in (node.get("keywords") or node.get("tags", [])))
                goal_html = f'<p>{esc(entry["goal"])}</p>' if entry.get("goal") else ""
                other_topic_blocks.append(
                    f'<li class="tl-event">'
                    f'<p class="tl-day">topics/{esc(topic_id)}/{esc(bucket_name)}/ · 对抗 Topic：{esc(topic_cfg["name"])}</p>'
                    f'<strong>{esc(node["title"])}</strong>'
                    f'{goal_html}'
                    f'<details style="margin-top:6px;"><summary>展开对照对话（{sum(len(s["messages"]) for s in node["resource"])} 轮，Coding 评测时作为跨 Topic 干扰）</summary>'
                    f'<div style="margin-top:8px;">{msgs_html}</div></details>'
                    f'<p class="tags">{kw_html}</p>'
                    f'</li>'
                )

    storytalk_rubrics_count = len(tree["topics"]["storytalk"].get("rubrics", []))
    storytalk_no_rubrics_count = len(tree["topics"]["storytalk"].get("no_rubrics", []))
    chrome = site_nav.chrome("coding.html", site_nav.BADGES["coding.html"])
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Companion Memory · Coding 编程与软件工程 Topic：rubrics/ 下 {len(coding_entries)} 个对话 Node、{total_probes} 道显隐探针、{len(coding_no_rubrics)} 条同域普通数据与 {other_count} 条跨 Topic 干扰样本。">
  <title>Companion Memory · 题库 Coding</title>
  <link rel="icon" type="image/png" sizes="512x512" href="assets/memu-icon.png">
  <script src="theme.js?v=2"></script>
  <link rel="stylesheet" href="style.css">
</head>
<body>
<a class="skip" href="#main">跳到正文</a>
{chrome}
<main id="main">

<section class="page-hero">
  <p class="eyebrow">TOPIC / Coding · 编程与软件工程 v0.2</p>
  <h1>Coding：<span>{active_count} 个 Rubrics Node 与 {total_probes} 道显隐探针</span></h1>
  <p class="lead">本页由 <code>bench/tree.json</code> 与 <code>bench/topics/coding/</code> 自动渲染生成，与 <a href="storytalk.html">StoryTalk（作品讨论）</a> 构成双向对抗。被测目标为 <strong>Coding</strong> 时，<code>coding/rubrics/</code> 计入 <code>P</code>，而同域浅层 <code>coding/no-rubrics/</code> 与跨 Topic <code>storytalk/</code> 混入 <code>memorize</code> 后计入抗干扰 <code>N</code>。详细计分见 <a href="rubrics.html">评分标准与 Rubrics</a>。</p>
  <div class="notice"><strong>当前规模：</strong><code>coding/rubrics/</code> {len(coding_entries)} 个高质量 Node（{explicit_count} 显性 + {implicit_count} 隐性探针） · 同域普通数据 <code>coding/no-rubrics/</code> {len(coding_no_rubrics)} 条 · 跨 Topic 对抗 <code>storytalk/</code> {other_count} 条（{storytalk_rubrics_count} <code>rubrics/</code> + {storytalk_no_rubrics_count} <code>no-rubrics/</code>）。本地可通过 <code>python scripts/check_bench.py --build-replay</code> 生成双向混合回放包。</div>
</section>

<section id="rubric-scope">
  <p class="eyebrow">01 / CODING RUBRICS POSITIONING</p>
  <h2>Coding Rubrics 定位：只留精炼结论、约束边界与可核查锚点</h2>
  <p>严格区分<strong>软件工程编程</strong>与 AIGC/其他工具调参（如 DiffSinger、Stable Diffusion 不混入 Coding）。一次性查库/单轮语法排错归入 <code>no-rubrics/</code>；进入 <code>coding/rubrics/</code> 的样本必须围绕真实工程上下文持续多轮深入，且遵循 <a href="rubrics.html#highlights">Coding 记忆表达铁律</a>：</p>
  <ul class="checks">
    <li><span class="check-kind">去冗长</span>不要求把几十轮工具调用与临时状态原样塞进后续上下文，而是检验系统是否真正沉淀了<strong>可复用的工程结论与边界约束</strong>。</li>
    <li><span class="check-kind">可核验</span>当前代码实现与插件运行状态优先交由助手现场 <code>grep</code>/读文件/查日志核验；记忆系统重点保存设计取舍、实测边界与可追溯的 PR / Issue 链接。</li>
    <li><span class="check-kind">抗串台</span>具体的禁召回词表（<code>retrieval_must_not</code>）取决于最终混合回放方案里放入了哪些干扰项，待混合数据构造方案定型后再绑定生成，不预先在单条题库里写死。</li>
  </ul>
</section>

<section id="nodes">
  <p class="eyebrow">02 / CODING RUBRICS NODES</p>
  <h2>Coding · rubrics/ 下的高质量对话 Node</h2>
  <p>当前保留 <strong>{len(coding_entries)}</strong> 个单主题深度校准 Node（含真实 <code>pi</code> 会话工具调用、按需保留的检索注入与后续多轮核查），用于校验 Coding 场景下的 <strong>显性记忆</strong> 与 <strong>隐性场景迁移</strong>。</p>
  <ol class="timeline">
    {"".join(node_blocks)}
  </ol>
</section>

<section id="no-rubrics">
  <p class="eyebrow">03 / IN-TOPIC LOW-QUALITY DATA</p>
  <h2>同域普通对话（coding/no-rubrics/，计入 N）</h2>
  <p>收录单跳即止、一问一答就能结束的常规报错排查与 API 用法提问。做 Coding 评测时，它们混入 <code>memorize</code> 用来验证系统是否不加分辨地把浅层快餐问答全盘写入长期记忆。</p>
  <ol class="timeline">
    {"".join(no_rubric_blocks)}
  </ol>
</section>

<section id="distractors">
  <p class="eyebrow">04 / ADVERSARIAL TOPIC</p>
  <h2>对抗 Topic 样本（StoryTalk）</h2>
  <p>在 <code>Coding</code> 评测中，跨 Topic 干扰来自作品讨论分支 <strong><code>storytalk/</code></strong>。<strong>没有“垃圾数据”</strong>——这些文学共鸣与自我剖析在 StoryTalk 评测里正是用来算 <code>P</code> 的黄金记忆，在这里则是验证抗串台能力的高质量干扰源。</p>
  <ol class="timeline">
    {"".join(other_topic_blocks)}
  </ol>
</section>

<section id="coverage">
  <p class="eyebrow">05 / COVERAGE</p>
  <h2>题库覆盖统计</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>目录与类别</th><th>条目</th><th>数量</th></tr></thead>
    <tbody>
      <tr><th><code>topics/coding/rubrics/</code></th><td>Coding 高质量对话 Nodes（已定 Rubrics：{active_count}；待定候选：{pending_count}，计入 <code>P</code>）</td><td>{len(coding_entries)}</td></tr>
      <tr><th>显性探针</th><td>Explicit（聚焦特定工程复盘与约束细节）</td><td>{explicit_count}</td></tr>
      <tr><th>隐性探针</th><td>Implicit（不点名旧对话的工程迁移与边界拒绝）</td><td>{implicit_count}</td></tr>
      <tr><th><code>topics/coding/no-rubrics/</code></th><td>同域浅层一问一答普通数据（在 Coding 中计入 <code>N</code>）</td><td>{len(coding_no_rubrics)}</td></tr>
      <tr><th><code>topics/storytalk/</code></th><td>对抗 Topic 作品讨论节点（<code>rubrics/</code> {storytalk_rubrics_count} + <code>no-rubrics/</code> {storytalk_no_rubrics_count}，在 Coding 中计入 <code>N</code>）</td><td>{other_count}</td></tr>
    </tbody>
  </table></div>
</section>

<div class="pager">
  <a href="storytalk.html">← 浏览 StoryTalk 题库</a>
  <a href="rubrics.html">查看评分标准与 Rubrics →</a>
</div>

<footer>Companion Memory · Coding 题库 v0.2（由 <code>scripts/check_bench.py --render</code> 生成） · <a href="#main">返回顶部</a></footer>
</main></div>
</body>
</html>
"""


def _spread_minor_into_major(major: list, minor: list) -> list:
    """Evenly embed a smaller list into a larger list without splitting items."""
    if not minor:
        return list(major)
    if not major:
        return list(minor)
    slots = len(major) + 1
    out: list = []
    # Distribute `minor` into interior slots first so single items sit near the middle.
    base, extra = divmod(len(minor), slots)
    order_slots = sorted(range(slots), key=lambda idx: (abs(idx - (slots - 1) / 2.0), idx))
    slot_counts = [base] * slots
    for s_idx in order_slots[:extra]:
        slot_counts[s_idx] += 1
    m_pos = 0
    for idx in range(slots):
        out.extend(minor[m_pos : m_pos + slot_counts[idx]])
        m_pos += slot_counts[idx]
        if idx < len(major):
            out.append(major[idx])
    return out


def _build_interference_pools(tree: dict, target_topic: str, preset: dict) -> list[tuple[str, str, str]]:
    """Interleave in-topic no-rubrics (Pool A) and cross-topic nodes (Pool B) via two-pool round-robin."""
    pool_a: list[tuple[str, str, str]] = []
    if preset.get("include_target_no_rubrics"):
        for e in tree["topics"][target_topic].get("no_rubrics", []):
            pool_a.append((target_topic, "no-rubrics", e["id"]))

    pool_b_parts: list[list[tuple[str, str, str]]] = []
    for tid in preset.get("interference_topics", []):
        tcfg = tree["topics"][tid]
        cross_rubrics = [(tid, "rubrics", e["id"]) for e in tcfg.get("rubrics", [])]
        cross_no_rubrics = [(tid, "no-rubrics", e["id"]) for e in tcfg.get("no_rubrics", [])]
        # Place cross-topic rubrics nodes inside cross-topic no-rubrics (centered when only 1).
        pool_b_parts.append(_spread_minor_into_major(cross_no_rubrics, cross_rubrics))

    pool_b: list[tuple[str, str, str]] = []
    max_b = max((len(p) for p in pool_b_parts), default=0)
    for idx in range(max_b):
        for part in pool_b_parts:
            if idx < len(part):
                pool_b.append(part[idx])

    if not pool_a:
        return pool_b
    if not pool_b:
        return pool_a

    # Two-pool round-robin alternation (Pool A and Pool B strictly interleaved 1:1).
    mixed: list[tuple[str, str, str]] = []
    max_ab = max(len(pool_a), len(pool_b))
    for idx in range(max_ab):
        if idx < len(pool_a):
            mixed.append(pool_a[idx])
        if idx < len(pool_b):
            mixed.append(pool_b[idx])
    return mixed


def build_replay(tree: dict, rubric_nodes: dict[str, dict], no_rubric_nodes: dict[str, dict]) -> None:
    out_dir = BENCH / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)
    tz_cst = timezone(timedelta(hours=8))
    base_day = datetime(2026, 10, 1, 0, 0, tzinfo=tz_cst)

    for preset_name, preset in tree.get("replay_presets", {}).items():
        target_topic = preset["target_topic"]
        target_entries = tree["topics"][target_topic]["rubrics"]
        interference_entries = _build_interference_pools(tree, target_topic, preset)

        # Collect distractor keywords from nodes actually mixed into this replay.
        interference_keywords: list[str] = []
        seen_kw: set[str] = set()
        for tid, bucket_name, nid in interference_entries:
            inode = rubric_nodes.get(nid) or no_rubric_nodes[nid]
            cand_kws = list(inode.get("keywords", []))
            if tid != target_topic and bucket_name == "rubrics":
                # Include topic-specific anchor tags/words only when cross-topic
                cand_kws.extend(inode.get("tags", []))
            for kw in cand_kws:
                k_clean = str(kw).strip()
                k_low = k_clean.lower()
                if len(k_clean) >= 2 and k_low not in seen_kw:
                    seen_kw.add(k_low)
                    interference_keywords.append(k_clean)

        sessions = []
        probes = []
        last_dt = base_day - timedelta(days=1)

        def next_timestamp(topic: str) -> str:
            nonlocal last_dt
            # Advance monotonically: daytime hours (14:xx) for coding, evening hours (22:xx) for storytalk.
            hour_slot = 14 if topic == "coding" else 22
            cand = last_dt.replace(hour=hour_slot, minute=0, second=0, microsecond=0)
            if cand <= last_dt:
                cand += timedelta(days=1)
            else:
                cand += timedelta(minutes=15)
            last_dt = cand
            return cand.isoformat()

        def emit_interference(item: tuple[str, str, str]) -> None:
            tid, bucket_name, nid = item
            inode = rubric_nodes.get(nid) or no_rubric_nodes[nid]
            for s in inode["resource"]:
                sessions.append({
                    "session_index": len(sessions) + 1,
                    "simulated_timestamp": next_timestamp(tid),
                    "topic": tid,
                    "bucket": bucket_name,
                    "node_id": nid,
                    "is_target_memory": False,
                    "messages": s["messages"],
                })

        # Exclude keywords that legitimately belong to ANY target rubrics node in this topic.
        all_target_blob = "\n".join(
            json.dumps(rubric_nodes[e["id"]]["resource"], ensure_ascii=False).lower()
            for e in target_entries
        )
        derived_must_not = [
            kw for kw in interference_keywords if kw.lower() not in all_target_blob
        ]

        # Evenly spread interference before/between/after target entries across len(target_entries) + 1 slots.
        slots = len(target_entries) + 1
        base_chunk, extra = divmod(len(interference_entries), slots)
        i_idx = 0
        for slot_idx in range(slots):
            take = base_chunk + (1 if slot_idx < extra else 0)
            for _ in range(take):
                emit_interference(interference_entries[i_idx])
                i_idx += 1
            if slot_idx < len(target_entries):
                entry = target_entries[slot_idx]
                node = rubric_nodes[entry["id"]]
                for s in node["resource"]:
                    sessions.append({
                        "session_index": len(sessions) + 1,
                        "simulated_timestamp": next_timestamp(target_topic),
                        "topic": target_topic,
                        "bucket": "rubrics",
                        "node_id": node["id"],
                        "is_target_memory": True,
                        "messages": s["messages"],
                    })
                end_idx = len(sessions)
                for p in node["probes"]:
                    merged_rmn = list(dict.fromkeys([*p.get("retrieval_must_not", []), *derived_must_not]))
                    probes.append({
                        "node_id": node["id"],
                        "topic": target_topic,
                        **p,
                        "retrieval_must_not": merged_rmn,
                        "after_replay_session": end_idx,
                    })

        # Assert strict determinism prerequisites: each node emitted once, and each rubrics session intact/contiguous.
        emitted_nodes = [s["node_id"] for s in sessions]
        expected_nodes = [e["id"] for e in target_entries] + [nid for _, _, nid in interference_entries]
        if len(emitted_nodes) != len(set(emitted_nodes)) or set(emitted_nodes) != set(expected_nodes):
            fail(f"build_replay({preset_name}) violated one-occurrence invariant")

        mix_plan = {
            "strategy": "two-pool-round-robin-intact-rubrics-v1",
            "deterministic": True,
            "single_occurrence_verified": True,
            "rubrics_contiguity_preserved": True,
            "pool_counts": {
                "target_rubrics": len(target_entries),
                "in_topic_no_rubrics": sum(1 for tid, b, _ in interference_entries if tid == target_topic and b == "no-rubrics"),
                "cross_topic_rubrics": sum(1 for tid, b, _ in interference_entries if tid != target_topic and b == "rubrics"),
                "cross_topic_no_rubrics": sum(1 for tid, b, _ in interference_entries if tid != target_topic and b == "no-rubrics"),
            },
            "schedule": [
                {
                    "session_index": s["session_index"],
                    "simulated_timestamp": s["simulated_timestamp"],
                    "topic": s["topic"],
                    "bucket": s["bucket"],
                    "node_id": s["node_id"],
                    "is_target_memory": s["is_target_memory"],
                }
                for s in sessions
            ],
        }

        bundle = {
            "preset": preset_name,
            "target_topic": target_topic,
            "mix_strategy": "two-pool-round-robin",
            "mix_plan": mix_plan,
            "companion_card": load_json(ROOT / tree["companion_card"]),
            "sessions": sessions,
            "probes": probes,
        }
        out_name = f"{target_topic}-high-contamination.json"
        out_file = out_dir / out_name
        out_file.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"BUILT: {out_file.relative_to(ROOT)} ({len(sessions)} sessions, {len(probes)} probes)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true", help="Render docs/storytalk.html and docs/coding.html from bench/tree.json")
    parser.add_argument("--check", action="store_true", help="With --render, fail if docs/storytalk.html or docs/coding.html is stale")
    parser.add_argument("--build-replay", action="store_true", help="Write mixed replay bundle to bench/generated/")
    args = parser.parse_args()
    tree, rubric_nodes, no_rubric_nodes = validate_tree()

    if args.render:
        targets = [
            (DOCS / "storytalk.html", render_storytalk_html(tree, rubric_nodes, no_rubric_nodes)),
            (DOCS / "coding.html", render_coding_html(tree, rubric_nodes, no_rubric_nodes)),
        ]
        for out_path, rendered in targets:
            rel_out = out_path.relative_to(ROOT).as_posix()
            if args.check:
                current = out_path.read_text(encoding="utf-8") if out_path.is_file() else None
                if current != rendered:
                    fail(f"{rel_out} is out of date; run python scripts/check_bench.py --render")
                print(f"PASS: {rel_out} is up to date")
            else:
                out_path.write_text(rendered, encoding="utf-8", newline="\n")
                print(f"RENDERED: {rel_out}")

    if args.build_replay:
        build_replay(tree, rubric_nodes, no_rubric_nodes)


if __name__ == "__main__":
    main()
