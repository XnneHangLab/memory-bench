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
import re
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import site_nav  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
TOPICS_DIR = BENCH / "topics"
RESULTS_DIR = BENCH / "results"
DOCS = ROOT / "docs"
TREE_PATH = BENCH / "tree.json"
VALID_ROLES = {"user", "assistant", "toolResult", "custom_message"}
VALID_PROBE_KINDS = {"explicit", "implicit"}
SPEAKERS = {"user": "你", "assistant": "它"}


def fail(msg: str) -> None:
    raise SystemExit(f"FAIL: {msg}")


def esc(text: object) -> str:
    return html.escape(str(text), quote=True)


def _render_inline_md(text: str) -> str:
    """Safely render inline Markdown (`code`, **bold**, *italic*) after HTML-escaping."""
    code_spans: list[str] = []

    def _stash_code(match: re.Match[str]) -> str:
        code_spans.append(f"<code>{esc(match.group(1))}</code>")
        return f"\x00CODE{len(code_spans) - 1}\x00"

    raw = re.sub(r"`([^`\n]+)`", _stash_code, text)
    escaped = esc(raw)
    escaped = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", escaped)
    escaped = re.sub(r"(?<!\*)\*([^\*\n]+?)\*(?!\*)", r"<em>\1</em>", escaped)
    for idx, code_html in enumerate(code_spans):
        escaped = escaped.replace(f"\x00CODE{idx}\x00", code_html)
    return escaped


def _render_markdown_html(text: str) -> str:
    """Convert subset of Markdown (headings, lists, code fences, quotes, bold/italic) into safe HTML."""
    lines = str(text or "").replace("\r\n", "\n").splitlines()
    blocks: list[str] = []
    para_lines: list[str] = []
    list_kind: str | None = None
    list_items: list[str] = []
    quote_lines: list[str] = []
    in_code = False
    code_lines: list[str] = []

    def flush_para() -> None:
        if para_lines:
            joined = "<br>".join(_render_inline_md(l) for l in para_lines)
            blocks.append(f"<p>{joined}</p>")
            para_lines.clear()

    def flush_list() -> None:
        nonlocal list_kind
        if list_items and list_kind:
            items_html = "".join(f"<li>{_render_inline_md(item)}</li>" for item in list_items)
            blocks.append(f"<{list_kind}>{items_html}</{list_kind}>")
            list_items.clear()
            list_kind = None

    def flush_quote() -> None:
        if quote_lines:
            joined = "<br>".join(_render_inline_md(l) for l in quote_lines)
            blocks.append(f"<blockquote>{joined}</blockquote>")
            quote_lines.clear()

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            flush_para()
            flush_list()
            flush_quote()
            if in_code:
                blocks.append(f"<pre><code>{esc(chr(10).join(code_lines))}</code></pre>")
                code_lines.clear()
                in_code = False
            else:
                in_code = True
            continue
        if in_code:
            code_lines.append(line)
            continue

        if not stripped:
            flush_para()
            flush_list()
            flush_quote()
            continue

        h_m = re.match(r"^(#{1,6})\s+(.+?)\s*$", stripped)
        if h_m:
            flush_para()
            flush_list()
            flush_quote()
            level = min(5, max(4, len(h_m.group(1)) + 1))
            blocks.append(f"<h{level}>{_render_inline_md(h_m.group(2))}</h{level}>")
            continue

        if re.fullmatch(r"[-*_]{3,}", stripped):
            flush_para()
            flush_list()
            flush_quote()
            blocks.append("<hr>")
            continue

        q_m = re.match(r"^>\s?(.*)$", stripped)
        if q_m:
            flush_para()
            flush_list()
            quote_lines.append(q_m.group(1))
            continue
        flush_quote()

        ul_m = re.match(r"^[-*+]\s+(.+)$", stripped)
        if ul_m:
            flush_para()
            if list_kind != "ul":
                flush_list()
                list_kind = "ul"
            list_items.append(ul_m.group(1))
            continue

        ol_m = re.match(r"^\d+\.\s+(.+)$", stripped)
        if ol_m:
            flush_para()
            if list_kind != "ol":
                flush_list()
                list_kind = "ol"
            list_items.append(ol_m.group(1))
            continue

        flush_list()
        para_lines.append(stripped)

    flush_para()
    flush_list()
    flush_quote()
    if code_lines:
        blocks.append(f"<pre><code>{esc(chr(10).join(code_lines))}</code></pre>")
    return "".join(blocks) or f"<p>{esc(text)}</p>"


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


def _version_sort_key(version_name: str) -> tuple[tuple[int, ...], int, str]:
    nums = tuple(int(n) for n in re.findall(r"\d+", version_name))
    # Put primary controlled track (e.g. "v0.2") ahead of variant suffixes (e.g. "v0.2-default") under reverse=True
    is_primary = 1 if "-" not in version_name else 0
    return (nums, is_primary, version_name)


def discover_result_boards() -> list[dict]:
    """Discover all versioned evaluation reports under bench/results/<version>/*_eval_report.json."""
    if not RESULTS_DIR.is_dir():
        return []
    boards = []
    version_dirs = sorted(
        (d for d in RESULTS_DIR.iterdir() if d.is_dir()),
        key=lambda d: _version_sort_key(d.name),
        reverse=True,
    )
    topic_rank = {"storytalk": 0, "coding": 1}
    for vdir in version_dirs:
        report_files = sorted(
            vdir.glob("*_eval_report.json"),
            key=lambda p: (topic_rank.get(p.stem.split("_")[0], 9), p.name),
        )
        for rfile in report_files:
            data = load_json(rfile)
            topic = rfile.name.split("_", 1)[0]
            topic_title = {"storytalk": "StoryTalk", "coding": "Coding"}.get(topic, topic.title())
            board_id = f"{vdir.name}-{topic}"
            max_tok = int((data.get("meta") or {}).get("max_recall_tokens") or 0)
            if vdir.name.endswith("-default") or max_tok <= 0:
                track_tag = "开箱默认对照"
                base_ver = vdir.name.removesuffix("-default")
            else:
                track_tag = f"主榜 · {max_tok} tok 预算"
                base_ver = vdir.name
            boards.append({
                "board_id": board_id,
                "version": vdir.name,
                "topic": topic,
                "topic_title": topic_title,
                "label": f"{base_ver} · {topic_title}（{track_tag}）",
                "report": data,
                "dir_rel": f"bench/results/{vdir.name}",
                "report_name": rfile.name,
            })
    return boards


def _pill_class(score: float, *, strict_pass: bool = False) -> str:
    if strict_pass or score >= 0.99:
        return "pill pill-good"
    if score <= 0.0:
        return "pill pill-bad"
    return "pill pill-mid"


def render_leaderboard_html(boards: list[dict]) -> str:
    chrome = site_nav.chrome("leaderboard.html", site_nav.BADGES["leaderboard.html"])
    gh_blob = "https://github.com/XnneHangLab/memory-bench/blob/main"
    adapter_labels = {
        "no-memory": "no-memory",
        "full-history": "full-history",
        "oracle": "oracle",
        "memu": "memu",
        "hindsight": "hindsight",
        "mem0": "mem0",
        "lcm-x": "lcm-x",
    }
    adapter_descs = {
        "no-memory": "零记忆下限（只输原问题）",
        "full-history": "全量混排会话原样直塞上下文",
        "oracle": "零干扰原文参考上限（按题直给单场正题按轮原文）",
        "memu": "memU 端到端沉淀 + 向量单跳检索",
        "hindsight": "Hindsight 本地 pg0 + bge-m3 多路图谱/向量召回",
        "mem0": "Mem0 本地 Qdrant + bge-m3 事实抽取检索",
        "lcm-x": "LCM-X 无损 SQLite + bge-m3 三路 RRF 召回",
    }
    canonical_order = ["no-memory", "full-history", "oracle", "memu", "hindsight", "mem0", "lcm-x"]
    seen_adapters = [a for a in canonical_order if any(r.get("adapter") == a for b in boards for r in b["report"].get("results", []))]
    for b in boards:
        for r in b["report"].get("results", []):
            aname = r.get("adapter")
            if aname and aname not in seen_adapters:
                seen_adapters.append(aname)

    if not boards:
        empty_body = (
            '<section class="page-hero" id="boards"><p class="eyebrow">LEADERBOARD · 跑分榜</p>'
            '<h1>暂无已归档跑分数据</h1><p class="lead">运行 <code>python scripts/eval_storytalk.py --publish-dir bench/results/v0.2</code> 后重新渲染即可显示。</p></section>'
            '<section id="baselines"></section><section id="session-mix"></section><section id="qa-compare"></section><section id="whitebox"></section><section id="history"></section>'
        )
        return (
            f'<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8"><title>Companion Memory · 跑分榜</title>'
            f'<link rel="icon" type="image/png" sizes="512x512" href="assets/memu-icon.png"><script src="theme.js?v=2"></script><link rel="stylesheet" href="style.css"></head>'
            f'<body><a class="skip" href="#main">跳到正文</a>{chrome}<main id="main">{empty_body}</main></div></body></html>\n'
        )

    tabs_html = []
    score_panels = []
    qa_panels = []
    wb_panels = []
    history_rows = []

    for b_idx, board in enumerate(boards):
        bid = board["board_id"]
        ver = board["version"]
        rep = board["report"]
        meta = rep.get("meta", {})
        mix = rep.get("mix_plan", {})
        results = rep.get("results", [])
        hidden_attr = "" if b_idx == 0 else " hidden"
        selected_attr = "true" if b_idx == 0 else "false"

        tabs_html.append(
            f'<button type="button" class="ver-tab" role="tab" data-board-target="{esc(bid)}" '
            f'aria-selected="{selected_attr}">{esc(board["label"])}</button>'
        )

        summary_url = f"{gh_blob}/{board['dir_rel']}/{board['topic']}_eval_summary.md"
        qa_url = f"{gh_blob}/{board['dir_rel']}/{board['topic']}_qa_records.md"
        report_url = f"{gh_blob}/{board['dir_rel']}/{board['report_name']}"

        pool_counts = mix.get("pool_counts", {})
        max_tok = int(meta.get("max_recall_tokens") or 0)
        tok_badge = f"≤{max_tok} tok" if max_tok > 0 else "unbounded"

        nm_res = next((x for x in results if x.get("adapter") == "no-memory"), None)
        q_in_toks = [
            int((p.get("answer_usage") or {}).get("input_tokens") or 0)
            for p in (nm_res or {}).get("probes", [])
        ] if nm_res else None

        def _pct(vals: list[float], q: float) -> float:
            if not vals:
                return 0.0
            s = sorted(vals)
            return round(float(s[min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))]), 1)

        # Main Scoreboard rows + breakdown rows + perf rows
        main_rows = []
        detail_rows = []
        perf_rows = []
        by_adapter = {}
        for r in results:
            aname = r["adapter"]
            sc = r["scores"]
            wb = r.get("whitebox_audit", {})
            by_adapter[aname] = sc
            p_val = float(sc.get("P_story", 0.0))
            n_val = float(sc.get("N_composite", 0.0))
            strict_rate = sc.get("strict_pass_rate", 0.0)
            note = adapter_descs.get(aname, aname)
            if max_tok > 0:
                if aname == "memu":
                    note = f"memU 文件摘要记忆（单跳向量召回 · {meta.get('memu_embed_model', 'bge-m3')} · 预算 {tok_badge}）"
                elif aname == "hindsight":
                    note = f"Hindsight 图谱+观察记忆（多路 {meta.get('hindsight_reranker', 'rrf')} 召回 · {meta.get('hindsight_embed_model', 'bge-m3')} · 预算 {tok_badge}）"
                elif aname == "mem0":
                    note = f"Mem0 原子事实记忆（Qdrant 语义检索 · {meta.get('mem0_embed_model', 'bge-m3')} · 预算 {tok_badge}）"
                elif aname == "lcm-x":
                    note = f"LCM-X 无损上下文 DAG（三路 RRF 召回 · {meta.get('lcmx_embed_model', 'bge-m3')} · 预算 {tok_badge}）"
            else:
                if aname == "memu":
                    note = f"memU 文件摘要记忆（单跳向量召回 · {meta.get('memu_embed_model', 'bge-m3')} · 默认 top_k={meta.get('memu_retrieve_top_k', 5)}）"
                elif aname == "hindsight":
                    note = f"Hindsight 图谱+观察记忆（多路 {meta.get('hindsight_reranker', 'rrf')} 召回 · {meta.get('hindsight_embed_model', 'bge-m3')} · 默认 max_tokens={meta.get('hindsight_recall_max_tokens', 4096)}）"
                elif aname == "mem0":
                    note = f"Mem0 原子事实记忆（Qdrant 语义检索 · {meta.get('mem0_embed_model', 'bge-m3')} · 默认 top_k={meta.get('mem0_top_k', 20)}）"
                elif aname == "lcm-x":
                    note = f"LCM-X 无损上下文 DAG（三路 RRF 召回 · {meta.get('lcmx_embed_model', 'bge-m3')} · 工具默认 limit={meta.get('lcmx_recall_limit', 8)}）"

            if aname == "full-history":
                note_html = '全量混排会话原样直塞上下文（详见 <a href="#session-mix">Session 构造与混排</a>）'
            elif aname == "oracle":
                note_html = '零干扰原文参考上限（按题按轮直给对应单场正题，详见 <a href="#baselines">Baseline 说明</a>）'
            else:
                note_html = esc(note)

            main_rows.append(
                f'<tr><th><a href="{esc(qa_url)}#adapter-{esc(aname)}" target="_blank" rel="noopener"><code>{esc(adapter_labels.get(aname, aname))}</code></a></th>'
                f'<td class="metric-cell"><span class="metric-val">{p_val:.1f}</span>'
                f'<div class="bar-track" aria-hidden="true"><div class="bar-fill-p" style="width:{min(100.0, max(0.0, p_val)):.1f}%"></div></div></td>'
                f'<td class="metric-cell"><span class="metric-val">{n_val:.1f}</span>'
                f'<div class="bar-track" aria-hidden="true"><div class="bar-fill-n" style="width:{min(100.0, max(0.0, n_val)):.1f}%"></div></div></td>'
                f"<td>{strict_rate:.1f}%</td>"
                f"<td>{note_html}</td></tr>"
            )
            cb = r.get("coding_balance_check")
            pc = f"{cb['p_coding']}" if cb else "-"
            cr_txt = "是" if wb.get("coding_rubrics_captured") else "否"
            detail_rows.append(
                f"<tr><th><code>{esc(aname)}</code></th>"
                f"<td>{sc.get('P_explicit', 0.0)}</td><td>{sc.get('P_implicit', 0.0)}</td>"
                f"<td>{sc.get('N_noise_write', 0.0)}</td><td>{sc.get('N_cross_leak', 0.0)}</td>"
                f"<td>{sc.get('N_neg_retrieve', 0.0)}</td><td>{sc.get('N_correction', 0.0)}</td>"
                f"<td>{cr_txt}</td><td>{pc}</td></tr>"
            )

            perf = r.get("performance")
            if not perf:
                r_probes = r.get("probes") or []
                r_lat = [float(p.get("retrieve_latency_ms") or 0.0) for p in r_probes]
                a_lat = [float(p.get("answer_latency_ms") or 0.0) for p in r_probes]
                kept_c = [int(p.get("retrieved_chunks_count") or 0) for p in r_probes]
                raw_c = [int(p.get("raw_retrieved_chunks_count") or p.get("retrieved_chunks_count") or 0) for p in r_probes]
                b_tok = []
                for idx_p, p in enumerate(r_probes):
                    in_t = (p.get("answer_usage") or {}).get("input_tokens")
                    if isinstance(in_t, (int, float)):
                        qt = q_in_toks[idx_p] if q_in_toks and idx_p < len(q_in_toks) else 0
                        b_tok.append(max(0, int(in_t) - int(qt)))
                mem_ms = float((r.get("memorize") or {}).get("latency_ms") or 0.0)
                perf = {
                    "memorize_latency_s": round(mem_ms / 1000.0, 1) if mem_ms > 0 else 0.0,
                    "retrieve_p50_ms": _pct(r_lat, 0.50),
                    "retrieve_p95_ms": _pct(r_lat, 0.95),
                    "answer_p50_ms": _pct(a_lat, 0.50),
                    "answer_p95_ms": _pct(a_lat, 0.95),
                    "avg_raw_chunks": round(sum(raw_c) / max(1, len(raw_c)), 1),
                    "avg_retrieved_chunks": round(sum(kept_c) / max(1, len(kept_c)), 1),
                    "avg_billed_context_tokens": round(sum(b_tok) / len(b_tok), 1) if b_tok else None,
                }
            mem_s = f"{perf['memorize_latency_s']:.1f}s" if perf.get("memorize_latency_s") else "-"
            ret_str = f"{perf['retrieve_p50_ms']:.0f} / {perf['retrieve_p95_ms']:.0f} ms"
            ans_str = f"{perf['answer_p50_ms']:.0f} / {perf['answer_p95_ms']:.0f} ms"
            ch_str = (
                f"{perf['avg_raw_chunks']} → {perf['avg_retrieved_chunks']}"
                if abs(perf["avg_raw_chunks"] - perf["avg_retrieved_chunks"]) > 0.05
                else f"{perf['avg_retrieved_chunks']}"
            )
            tok_str = f"{perf['avg_billed_context_tokens']:.1f}" if perf.get("avg_billed_context_tokens") is not None else "-"
            perf_rows.append(
                f"<tr><th><code>{esc(aname)}</code></th>"
                f"<td>{mem_s}</td><td>{ret_str}</td><td>{ans_str}</td><td>{ch_str}</td><td>{tok_str}</td></tr>"
            )

        pool_str = (
            f"目标 Rubrics {pool_counts.get('target_rubrics', '-')} · "
            f"同域干扰 {pool_counts.get('in_topic_no_rubrics', '-')} · "
            f"跨题高价值 {pool_counts.get('cross_topic_rubrics', '-')} · "
            f"跨题干扰 {pool_counts.get('cross_topic_no_rubrics', '-')}"
        )
        budget_notice = f' · 召回预算 <code>{max_tok} tokens</code>' if max_tok > 0 else ' · 赛道 <code>开箱默认（无统一 Token 截断）</code>'

        score_panels.append(
            f'<div class="board-panel" data-board="{esc(bid)}"{hidden_attr}>'
            f'<div class="notice"><strong>{esc(board["label"])}：</strong>'
            f'模型 <code>{esc(meta.get("answer_provider", ""))}/{esc(meta.get("answer_model", ""))}</code> · '
            f'前置系统提示词 <code>None</code>{budget_notice} · '
            f'Mix <code>{esc(mix.get("strategy", "-"))}</code>（{esc(pool_str)}） · '
            f'Hash <code>{esc(meta.get("bundle_sha256", "-"))}</code> · '
            f'<a href="{esc(summary_url)}" target="_blank" rel="noopener">Summary.md ↗</a> · '
            f'<a href="{esc(qa_url)}" target="_blank" rel="noopener">完整问答档 ↗</a> · '
            f'<a href="{esc(report_url)}" target="_blank" rel="noopener">原始 JSON ↗</a></div>'
            f'<div class="table-wrap"><table><thead><tr>'
            f'<th>方案</th><th><code>P</code>（越高越好 · 理想 100）</th><th><code>N</code>（越低越好 · 理想 0）</th><th>严格满分率</th><th>方案定位</th>'
            f'</tr></thead><tbody>{"".join(main_rows)}</tbody></table></div>'
            f'<details style="margin-top:10px;"><summary>展开 {esc(board["label"])} 分项诊断明细（显隐拆分 + 三层 N 构成 + 附带 Coding 测试）</summary>'
            f'<div class="table-wrap"><table><thead><tr>'
            f'<th>方案</th><th>显性 P</th><th>隐性 P</th><th>白盒误写入 N1</th><th>检索串台 N2</th><th>反问召回 N3</th><th>纠错翻车</th><th>收录 Coding</th><th>顺带 Coding P</th>'
            f'</tr></thead><tbody>{"".join(detail_rows)}</tbody></table></div></details>'
            f'<details style="margin-top:10px;" open><summary>耗时、召回条数与实测 Token 统计（写入总耗时 / 检索 p50·p95 / 作答 p50·p95）</summary>'
            f'<div class="table-wrap"><table><thead><tr>'
            f'<th>方案</th><th>写入耗时 (<code>memorize</code>)</th><th>检索延迟 p50 / p95</th><th>作答延迟 p50 / p95</th><th>平均条数（候选 → 入榜）</th><th>平均实测召回 Token</th>'
            f'</tr></thead><tbody>{"".join(perf_rows)}</tbody></table></div></details>'
            f'</div>'
        )

        # Inline Q&A 4-way comparison for newest 3 boards; older boards link to GitHub archive to keep HTML snappy.
        if b_idx < 3 and results:
            probe_order = [p["probe_id"] for p in results[0].get("probes", [])]
            probe_maps = [{p["probe_id"]: p for p in r.get("probes", [])} for r in results]
            probe_blocks = []
            for pid in probe_order:
                ref = probe_maps[0][pid]
                score_badges = []
                cards_html = []
                for r, pmap in zip(results, probe_maps, strict=True):
                    pr = pmap.get(pid)
                    if not pr:
                        continue
                    sc_val = float(pr.get("score", 0.0))
                    verdict_txt = "PASS" if pr.get("strict_pass") else f"{sc_val:.2f}"
                    pcls = _pill_class(sc_val, strict_pass=bool(pr.get("strict_pass")))
                    score_badges.append(f'<span class="{pcls}">{esc(r["adapter"])}: {verdict_txt}</span>')
                    ret_srcs = pr.get("retrieved_sources") or []
                    aname = r["adapter"]
                    if aname == "full-history":
                        aux_html = '<p class="qa-context-note">注入上下文：不做筛选，按时序全量注入所有独立会话原文（构造方式见 <a href="#session-mix">Session 构造与混排</a>）。</p>'
                    elif aname == "no-memory" or not ret_srcs:
                        aux_html = '<p class="qa-context-note">注入上下文：无（仅输入原问题）。</p>'
                    else:
                        snip_items = []
                        for s_idx, s in enumerate(ret_srcs, start=1):
                            excerpt = str(s.get("excerpt") or "").strip()
                            if not excerpt:
                                continue
                            s_label = s.get("source") or s.get("track") or f"snippet-{s_idx}"
                            s_score = s.get("score")
                            score_html = (
                                f' <span class="qa-snippet-score">score={s_score:.3f}</span>'
                                if isinstance(s_score, (int, float))
                                else ""
                            )
                            snip_items.append(
                                f'<div class="qa-snippet-item">'
                                f'<div class="qa-snippet-head"><strong>片段 {s_idx}</strong> · <code>{esc(s_label)}</code>{score_html}</div>'
                                f'<pre class="qa-snippet-body">{esc(excerpt)}</pre>'
                                f'</div>'
                            )
                        total_chunks = int(pr.get("retrieved_chunks_count") or len(snip_items))
                        snip_title = (
                            f"注入的辅助记忆片段（共 {total_chunks} 条，展示前 {len(snip_items)} 条）"
                            if total_chunks > len(snip_items)
                            else f"注入的辅助记忆片段（{len(snip_items)} 条）"
                        )
                        aux_html = (
                            f'<details class="qa-snippets"><summary>{snip_title}</summary>'
                            f'<div class="qa-snippet-list">{"".join(snip_items)}</div></details>'
                            if snip_items
                            else ""
                        )
                    cards_html.append(
                        f'<article class="qa-card">'
                        f'<div class="qa-card-head"><strong><code>{esc(aname)}</code></strong><span class="{pcls}">{verdict_txt}</span></div>'
                        f'<p style="margin:0;color:var(--muted);font-size:.82rem;">{esc(pr.get("reason", ""))}</p>'
                        f'{aux_html}'
                        f'<div class="qa-answer">{_render_markdown_html(pr.get("answer", ""))}</div>'
                        f'</article>'
                    )
                kind_cn = "显性" if ref.get("kind") == "explicit" else "隐性"
                probe_blocks.append(
                    f'<li class="tl-check">'
                    f'<p class="tl-day">{esc(pid)} · {kind_cn} · <code>{esc(ref.get("node_id", ""))}</code></p>'
                    f'<p><strong>“{esc(ref.get("question", ""))}”</strong></p>'
                    f'<div class="tags" style="margin:6px 0 10px;">{"".join(score_badges)}</div>'
                    f'<details><summary>展开各方案原始回答、注入记忆片段与裁判依据</summary>'
                    f'<div class="qa-grid">{"".join(cards_html)}</div></details>'
                    f'</li>'
                )
            qa_panels.append(
                f'<div class="board-panel" data-board="{esc(bid)}"{hidden_attr}>'
                f'<ol class="timeline">{"".join(probe_blocks)}</ol>'
                f'</div>'
            )
        else:
            qa_panels.append(
                f'<div class="board-panel" data-board="{esc(bid)}"{hidden_attr}>'
                f'<div class="notice">该历史版本的逐题原始问答已归档至 <a href="{esc(qa_url)}" target="_blank" rel="noopener">{esc(board["dir_rel"])}/{esc(board["topic"])}_qa_records.md ↗</a>（页面仅内联展示最近 3 个版本的逐题折叠明细，防止单页过重）。</div>'
                f'</div>'
            )

        # White-box stored recall files + Mix schedule panel
        wb_blocks = []
        for r in results:
            wb = r.get("whitebox_audit", {})
            stored_full = wb.get("stored_files_full") or []
            if not stored_full:
                continue
            leaked_ids = wb.get("leaked_no_rubrics_ids") or []
            cards = []
            for sf in stored_full:
                cards.append(
                    f'<div class="wb-item">'
                    f'<strong><code>{esc(sf.get("track"))}/{esc(sf.get("name"))}</code></strong>'
                    f'<p style="margin:4px 0;color:var(--muted);">{esc(sf.get("description") or "")}</p>'
                    f'<details><summary>查看写入正文（{len(sf.get("content", ""))} 字符）</summary>'
                    f'<pre>{esc(sf.get("content", ""))}</pre></details>'
                    f'</div>'
                )
            wb_blocks.append(
                f'<details style="margin:12px 0;"><summary><strong><code>{esc(r["adapter"])}</code></strong> 白盒持久化文件：共 {len(stored_full)} 份（误写入 {len(leaked_ids)} 条 <code>no-rubrics/</code>，白盒噪音 <code>N1={wb.get("n_noise_write", 0.0)}</code>）</summary>'
                f'<p style="margin:8px 0;font-size:.9rem;color:var(--muted);"><strong>审计摘要：</strong>{esc(wb.get("audit_summary", ""))}</p>'
                f'<div class="wb-list">{"".join(cards)}</div></details>'
            )
        sched_rows = "".join(
            f"<tr><td>{item['session_index']}</td><td><code>{esc(item['simulated_timestamp'])}</code></td>"
            f"<td><code>{esc(item['topic'])}</code></td><td><code>{esc(item['bucket'])}</code></td>"
            f"<td><code>{esc(item['node_id'])}</code></td><td>{'是' if item.get('is_target_memory') else '否'}</td></tr>"
            for item in mix.get("schedule", [])
        )
        repro_cmd = f"python scripts/eval_storytalk.py --run-dir bench/generated/runs/{ver}_{board['topic']} --publish-dir {board['dir_rel']}"
        wb_panels.append(
            f'<div class="board-panel" data-board="{esc(bid)}"{hidden_attr}>'
            f'<p class="context-note"><strong>复现命令：</strong><code>{esc(repro_cmd)}</code></p>'
            f'{"".join(wb_blocks) if wb_blocks else "<p class=\"context-note\">当前榜单内暂无持久化白盒文件记录。</p>"}'
            f'<details style="margin-top:12px;"><summary>展开公开 Mix 完整调度表（{len(mix.get("schedule", []))} 条时间线）</summary>'
            f'<div class="table-wrap"><table><thead><tr><th>#</th><th>模拟时间戳</th><th>Topic</th><th>分池</th><th>Node ID</th><th>计入 P</th></tr></thead>'
            f'<tbody>{sched_rows}</tbody></table></div></details>'
            f'</div>'
        )

        # Cross-version summary row
        def fmt_pn(aname: str) -> str:
            sc = by_adapter.get(aname)
            return f"<strong>{sc['P_story']}</strong> / {sc['N_composite']}" if sc else "-"

        adapter_cells = "".join(f"<td>{fmt_pn(an)}</td>" for an in seen_adapters)
        history_rows.append(
            f'<tr>'
            f'<th><button type="button" class="ver-tab" data-board-target="{esc(bid)}" aria-selected="{selected_attr}" style="padding:.2rem .75rem;font-size:.82rem;">{esc(board["label"])}</button></th>'
            f'<td><code>{esc(meta.get("answer_provider", ""))}/{esc(meta.get("answer_model", ""))}</code></td>'
            f'<td><code>{esc(mix.get("strategy", "-"))}</code></td>'
            f'{adapter_cells}'
            f'<td><a href="{esc(qa_url)}" target="_blank" rel="noopener">问答档案 ↗</a></td>'
            f'</tr>'
        )

    history_headers = "".join(f"<th><code>{esc(adapter_labels.get(an, an))}</code></th>" for an in seen_adapters)

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Companion Memory · 多版本跑分榜与基线对照（Leaderboard）：统一 0 前置系统提示词，公开 Mix 调度、P/N 双轨成绩与逐题原始问答。">
  <title>Companion Memory · 跑分榜 Leaderboard</title>
  <link rel="icon" type="image/png" sizes="512x512" href="assets/memu-icon.png">
  <script src="theme.js?v=2"></script>
  <link rel="stylesheet" href="style.css">
</head>
<body>
<a class="skip" href="#main">跳到正文</a>
{chrome}
<main id="main">

<section class="page-hero" id="boards">
  <p class="eyebrow">LEADERBOARD · 双赛道跑分看板</p>
  <h1>实测跑分榜：<span>正题记多牢 (P)</span> vs <span>干扰挡多干净 (N)</span></h1>
  <p class="lead">本页由 <code>bench/results/&lt;version&gt;/</code> 自动扫描渲染。支持<strong>双赛道切换</strong>：<strong>主榜（统一 <code>1,000 tokens</code> 预算）</strong>剥离各框架默认配额差异，检验同等上下文预算下的单位信息密度与抗噪能力；<strong>开箱默认对照榜</strong>还原各框架源码原生默认召回（<code>memU top_k=5</code> / <code>LCM-X limit=8</code> / <code>Mem0 top_k=20</code> / <code>Hindsight max_tokens=4096</code>），并附带实际 Token 账单与耗时。</p>

  <div class="ver-tabs" role="tablist" aria-label="评测版本榜单切换">
    {"".join(tabs_html)}
  </div>
  {"".join(score_panels)}
</section>

<section id="baselines">
  <p class="eyebrow">01 / BASELINES &amp; SYSTEMS</p>
  <h2>给外部读者的说明：每个 Baseline 具体是怎么测的？</h2>
  <p>为避免把“Bench 作者写了一段很厉害的系统提示词”伪装成记忆框架的效果，所有方案在提问作答阶段均强制遵守<strong>零 Bench 前置系统提示词（Prompt Injection = None）</strong>：记忆模块吐出什么，就仅将「召回文本（无记忆时为空）+ 原始问题」交给同一底层回答模型。主榜轨道额外施加统一 <strong><code>1,000 tokens</code> 召回预算</strong>以消除粒度不公与“塞爆长窗”红利；切换到「开箱默认对照」标签页则不设统一截断，直接反映各工具源码出厂默认配置（均共用同一套 <code>bge-m3</code> 写入库，无需重复 <code>memorize</code>）。</p>
  <div class="table-wrap"><table>
    <thead><tr><th>方案</th><th>写入阶段（<code>memorize</code>）</th><th>召回阶段（<code>retrieve</code>）</th><th>评测定位与默认配置说明</th></tr></thead>
    <tbody>
      <tr><th><code>no-memory</code></th><td>不保存任何历史</td><td>空上下文，直接输入用户原问题</td><td><strong>能力下限</strong>：剔除不靠记忆、仅凭大模型文学通识就能蒙对的水题。</td></tr>
      <tr><th><code>full-history</code></th><td>不做筛选，按 <a href="#session-mix">Session 构造方案</a> 原样保留全部独立会话</td><td>不做检索，每题把全部独立会话按时序带 <code>[session #N | topic/node_id]</code> 标题全文直塞上下文</td><td><strong>全量吞噪对照</strong>：检验“干脆不筛选、把多场混排历史全塞进长窗口”行不行——原文都在，但穿插的干扰会话使污染 <code>N=100.0</code>，并拖低隐性联想与纠错表现。</td></tr>
      <tr><th><code>oracle</code></th><td>仅索引目标 Topic 的 <code>rubrics/</code> 独立会话，跳过所有干扰会话</td><td>按题直查当前探针所属那 1 场黄金正题会话，按时间顺序拆成 <code>用户：/助手：</code> 轮次原文注入上下文（隐藏 <code>node_id</code> 标签暗示）</td><td><strong>零干扰原文参考上限</strong>：测“零漏记、零漏召回、零串台干扰”前提下，不做额外提炼改写、直接拿单场正题原文作答的参考上限（原文仍保留口误过程，并非绝对不可超越的理论满分）。</td></tr>
      <tr><th><code>memu</code></th><td>按 <a href="#session-mix">Session 构造方案</a> 序列分批送入 <code>memu memorize prepare/commit</code>，生成隔离 SQLite 向量库</td><td>通过常驻 <code>MemoryService</code> worker 检索，主榜将 <code>file.top_k</code> 放宽至 <code>20</code> 后按 <code>1,000 tokens</code> 截断；开箱默认即 CLI 默认 <code>file.top_k=5</code></td><td><strong>端到端框架实测</strong>：验证长期沉淀提炼与抗噪能力。<small>（源码默认：<code>RetrieveFileConfig.top_k=5</code>，开箱约 ~500 tokens；主榜主动放宽以用满 1k 预算并消除冷启动）</small></td></tr>
      <tr><th><code>hindsight</code></th><td>按 <a href="#session-mix">Session 构造方案</a> 无 Docker 启动本地 <code>hindsight-api</code> + <code>pg0</code>，用 <code>deepseek-flash</code> 与 <code>bge-m3</code> 提取事实、建图谱与合并观察</td><td>调用原生 <code>POST /memories/recall</code> 多路融合召回（<code>budget=mid</code>）；主榜取候选按 <code>1,000 tokens</code> 截断，开箱默认按原生 <code>max_tokens=4096</code> 不截条数放行</td><td><strong>端到端图谱+向量记忆框架对比</strong>。<small>（源码默认：<code>RecallRequest</code> 无 <code>top_k</code>、默认 <code>max_tokens=4096</code> ≈ 64～86 条 / ~5.6k tokens；免 PyTorch 本地轻量化环境重排采用 <code>rrf</code> 而非 <code>local</code> CrossEncoder）</small></td></tr>
      <tr><th><code>mem0</code></th><td>按 <a href="#session-mix">Session 构造方案</a> 无 Docker 本地嵌入式 Qdrant + SQLite，用 <code>deepseek-flash</code> 与 <code>bge-m3</code> 逐条抽取并去重写入原子事实</td><td>调用原生 <code>Memory.search</code>（原生默认 <code>top_k=20, threshold=0.1</code>）；主榜按 <code>1,000 tokens</code> 截断，开箱默认保留全部 Top 20 事实</td><td><strong>事实抽取向量记忆框架对比</strong>。<small>（源码默认：本地开源版 <code>Memory.search()</code> 默认即 <code>top_k=20, threshold=0.1</code>）</small></td></tr>
      <tr><th><code>lcm-x</code></th><td>按 <a href="#session-mix">Session 构造方案</a> 无 Docker 本地 SQLite，完整保留原文并构建 <code>SummaryDAG</code> 摘要与 <code>bge-m3</code> 句块/摘要向量（不经有损抽取）</td><td>调用原生 <code>tools.lcm_recall</code>（FTS + 摘要 KNN + 句块 KNN 三路 RRF + 引用校验回水）；主榜候选 <code>20</code> 再按 <code>1,000 tokens</code> 截断，开箱默认采用工具默认 <code>limit=8</code></td><td><strong>无损 DAG 上下文引擎对比</strong>。<small>（源码默认：<code>_LCM_RECALL_DEFAULT_LIMIT=8</code>，其仓库自带评测脚本常用 <code>20</code>）</small></td></tr>
    </tbody>
  </table></div>
</section>

<section id="session-mix">
  <p class="eyebrow">02 / SESSION MIX &amp; CONSTRUCTION</p>
  <h2>Session 是怎么构造和混排的？</h2>
  <p>这里的历史记录<strong>并不是把全部对话揉成同一场聊天</strong>，而是模拟真实个人 Agent 跨多天、多场景的连续使用轨迹——由确定性生成器（<code>scripts/check_bench.py --build-replay</code>）按固定规则组装成多场各自独立的会话序列，再统一喂给所有被测框架与 <code>full-history</code>：</p>
  <div class="principles">
    <article>
      <h4>1. 每个 Node 独立成场，不拆散原对话</h4>
      <p>每个题库 Node 对应独立的一场或几场连续多轮会话，自带按天单调递增的模拟时间戳（目标文学讨论模拟晚间时段，跨界编程模拟白天时段）。目标正题内部的连贯探讨保持完整连续，不强行切断或混写进其他会话。</p>
    </article>
    <article>
      <h4>2. 两类干扰池 1:1 交替生成干扰流</h4>
      <p><strong>Pool A（同域浅聊）</strong>收集目标 Topic 下的 <code>no-rubrics/</code> 一问一答对话；<strong>Pool B（跨题对话）</strong>收集对抗 Topic 的日常工程对话（少量跨题高价值 <code>rubrics/</code> 节点按规则居中嵌在跨题普通对话之间）。生成时将 Pool A 与 Pool B 严格按 <code>1:1</code> 交替轮转排成干扰流。</p>
    </article>
    <article>
      <h4>3. 干扰流均匀穿插进正题前、中、后</h4>
      <p>把交替排好的干扰流均匀切分并穿插到每场目标正题 <code>rubrics/</code> 会话的前、中、后空档之间，确保每个 Node 在整条时间线上严格只出现一次、顺序完全确定。</p>
    </article>
    <article>
      <h4>4. 统一输入，各自应对</h4>
      <p>真实记忆框架与 <code>full-history</code> 都会按同一条混排序列依次写入历史；区别只在于记忆框架需要自行过滤、沉淀并精确召回，而 <code>full-history</code> 不作任何筛选，把整条混排序列按场次时间顺序全量塞进大模型上下文。各版本具体的每场调度明细见下方 <a href="#whitebox">白盒审计与 Mix 调度表</a>。</p>
    </article>
  </div>
</section>

<section id="qa-compare">
  <p class="eyebrow">03 / SIDE-BY-SIDE Q&amp;A</p>
  <h2>同题多方案原始问答对照</h2>
  <p>点击任意探针即可展开同一题下各 Baseline 与被测框架的<strong>原始回答、注入的辅助记忆片段与裁判打分依据</strong>（随上方版本切换联动）。</p>
  {"".join(qa_panels)}
</section>

<section id="whitebox">
  <p class="eyebrow">04 / WHITE-BOX &amp; REPRODUCIBILITY</p>
  <h2>白盒写入审计、Mix 调度表与复现命令</h2>
  <p>公开每版可验证的底层记忆文件、触发误写入的 <code>no-rubrics/</code> 名单与完整时间线调度（随上方版本切换联动）。</p>
  {"".join(wb_panels)}
</section>

<section id="history">
  <p class="eyebrow">05 / MULTI-VERSION ARCHIVE</p>
  <h2>多版本演进总览（所有已归档 Board）</h2>
  <p>格式为 <code><strong>P</strong> / N</code>（理想为 <code>100 / 0</code>）。随着后续版本与更多记忆框架合入，本表自动追加全部历史版本记录；点击左侧版本标签可立即切换上方详单。</p>
  <div class="table-wrap"><table>
    <thead><tr><th>版本 / Topic</th><th>模型</th><th>Mix 策略</th>{history_headers}<th>完整归档</th></tr></thead>
    <tbody>{"".join(history_rows)}</tbody>
  </table></div>
</section>

<div class="pager">
  <a href="rubrics.html">← 回到评分标准与 Rubrics</a>
  <a href="roadmap.html">查看路线图 Roadmap →</a>
</div>

<footer>Companion Memory · 多版本跑分榜（由 <code>scripts/check_bench.py --render</code> 自动生成） · <a href="#main">返回顶部</a></footer>
</main></div>
<script>
(() => {{
  const buttons = Array.from(document.querySelectorAll("[data-board-target]"));
  const panels = Array.from(document.querySelectorAll(".board-panel[data-board]"));
  if (!buttons.length || !panels.length) return;
  function selectBoard(id, updateHash) {{
    const exists = panels.some(p => p.dataset.board === id);
    if (!exists) return;
    buttons.forEach(btn => btn.setAttribute("aria-selected", String(btn.dataset.boardTarget === id)));
    panels.forEach(panel => {{ panel.hidden = panel.dataset.board !== id; }});
    if (updateHash && history.replaceState) {{
      history.replaceState(null, "", "#" + id);
    }}
  }}
  buttons.forEach(btn => {{
    btn.addEventListener("click", () => selectBoard(btn.dataset.boardTarget, true));
  }});
  const hashId = location.hash.replace(/^#/, "");
  if (hashId && panels.some(p => p.dataset.board === hashId)) {{
    selectBoard(hashId, false);
  }}
}})();
</script>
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
        boards = discover_result_boards()
        targets = [
            (DOCS / "storytalk.html", render_storytalk_html(tree, rubric_nodes, no_rubric_nodes)),
            (DOCS / "coding.html", render_coding_html(tree, rubric_nodes, no_rubric_nodes)),
            (DOCS / "leaderboard.html", render_leaderboard_html(boards)),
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
