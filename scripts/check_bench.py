"""Validate the symmetric Topic/Rubrics Bench tree; optionally render docs/storytalk.html or build mixed replay bundles.

Usage:
  python scripts/check_bench.py                 # validate bench/tree.json and every bench/topics/** JSON
  python scripts/check_bench.py --render          # validate and render docs/storytalk.html
  python scripts/check_bench.py --render --check  # validate and fail if docs/storytalk.html is stale
  python scripts/check_bench.py --build-replay    # also build deterministic mixed replay bundle in bench/generated/
  python scripts/check_bench.py --export-site-data  # export decoupled JSON shards to site/public/data/
"""
import argparse
import hashlib
import html
import json
import re
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import site_nav  # noqa: E402
from adapters.base import estimate_tokens  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
TOPICS_DIR = BENCH / "topics"
MIXED_DIR = BENCH / "mixed"
RESULTS_DIR = BENCH / "results"
DOCS = ROOT / "docs"
TREE_PATH = BENCH / "tree.json"
VALID_ROLES = {"user", "assistant", "toolResult", "custom_message"}
VALID_PROBE_KINDS = {"explicit", "implicit"}
SPEAKERS = {"user": "你", "assistant": "Agent"}
TOPIC_LABELS = {
    "storytalk": "StoryTalk",
    "coding": "Coding",
    "music": "Music",
    "mixed": "Mixed（混杂长会话）",
}


def topic_display_name(topic_id: str) -> str:
    return TOPIC_LABELS.get(topic_id, topic_id.title())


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


def _node_epoch(entry: dict) -> int:
    raw = entry.get("epoch", 0)
    if isinstance(raw, bool) or not isinstance(raw, int) or raw < 0:
        fail(f"Node {entry.get('id')!r} has invalid non-negative integer epoch {raw!r}")
    return raw


def _epoch_meta_map(tree: dict | None = None) -> tuple[dict[int, dict], dict[str, dict]]:
    if tree is None and TREE_PATH.is_file():
        tree = load_json(TREE_PATH)
    epochs_list = (tree or {}).get("epochs") or []
    by_ep = {int(e["epoch"]): e for e in epochs_list if isinstance(e, dict) and "epoch" in e}
    by_ver = {str(e["version"]): e for e in epochs_list if isinstance(e, dict) and "version" in e}
    return by_ep, by_ver


def _format_node_epoch_tag(entry: dict, by_ep: dict[int, dict]) -> str:
    ep = _node_epoch(entry)
    meta = by_ep.get(ep)
    if meta and ep > 0 and meta.get("focus_short"):
        return f"Epoch {ep}（{meta['focus_short']}）"
    return f"Epoch {ep}"


def _canonical_sessions_sha256(sessions: list[dict]) -> str:
    canonical = [
        {
            "epoch": int(s.get("epoch", 0)),
            "topic": s.get("topic"),
            "bucket": s.get("bucket"),
            "node_id": s.get("node_id"),
            "simulated_timestamp": s.get("simulated_timestamp"),
            "messages": s.get("messages"),
        }
        for s in sessions
    ]
    raw = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _mix_bucket_metrics(r_nodes: int, nr_nodes: int, r_turns: int, nr_turns: int, r_tok: int, nr_tok: int, *, target_node_ratio: float = 3.0) -> dict:
    node_ratio = round(nr_nodes / r_nodes, 2) if r_nodes > 0 else 0.0
    turn_ratio = round(nr_turns / r_turns, 2) if r_turns > 0 else 0.0
    token_ratio = round(nr_tok / r_tok, 2) if r_tok > 0 else 0.0
    req_nodes = int(round(target_node_ratio * r_nodes))
    return {
        "rubrics_nodes": r_nodes,
        "no_rubrics_nodes": nr_nodes,
        "node_ratio": node_ratio,
        "node_ratio_str": f"1 : {node_ratio:.2f}" if r_nodes > 0 else "0 : 0",
        "node_noise_share_pct": round(100.0 * nr_nodes / max(1, r_nodes + nr_nodes), 1),
        "rubrics_turns": r_turns,
        "no_rubrics_turns": nr_turns,
        "turn_ratio": turn_ratio,
        "turn_ratio_str": f"1 : {turn_ratio:.2f}" if r_turns > 0 else "0 : 0",
        "turn_noise_share_pct": round(100.0 * nr_turns / max(1, r_turns + nr_turns), 1),
        "rubrics_est_tokens": r_tok,
        "no_rubrics_est_tokens": nr_tok,
        "token_ratio": token_ratio,
        "token_ratio_str": f"1 : {token_ratio:.2f}" if r_tok > 0 else "0 : 0",
        "token_noise_share_pct": round(100.0 * nr_tok / max(1, r_tok + nr_tok), 1),
        "target_node_ratio": target_node_ratio,
        "meets_node_target": bool(r_nodes > 0 and nr_nodes >= req_nodes),
        "node_gap_to_target": max(0, req_nodes - nr_nodes),
    }


def compute_mix_health(sessions: list[dict], topics: list[str] | None = None, *, target_node_ratio: float = 3.0) -> dict:
    """Compute transparent 3D (Node / Turn / Est-Token) signal-to-noise metrics globally, per Topic, and for the Mixed pool."""
    acc: dict[str, dict[str, Any]] = {}
    mixed_ids: set[str] = set()
    mixed_turns = 0
    mixed_tok = 0
    mixed_noise_items = 0
    for s in sessions:
        msgs = s.get("messages") or []
        txt = "\n".join(str(m.get("content", "")) for m in msgs)
        tok = estimate_tokens(txt) if txt.strip() else 0
        if s.get("bucket") == "mixed":
            nid = str(s.get("node_id") or "")
            mixed_ids.add(nid or f"idx-{s.get('session_index', len(mixed_ids))}")
            mixed_turns += len(msgs)
            mixed_tok += tok
            mixed_noise_items += len(s.get("in_session_noise") or [])
            continue
        tid = str(s.get("topic") or "storytalk")
        bucket = "rubrics" if s.get("bucket") == "rubrics" else "no_rubrics"
        nid = str(s.get("node_id") or "")
        slot = acc.setdefault(
            tid,
            {
                "rubrics_ids": set(),
                "no_rubrics_ids": set(),
                "rubrics_turns": 0,
                "no_rubrics_turns": 0,
                "rubrics_tok": 0,
                "no_rubrics_tok": 0,
            },
        )
        slot[f"{bucket}_ids"].add(nid or f"idx-{s.get('session_index', len(slot))}")
        slot[f"{bucket}_turns"] += len(msgs)
        slot[f"{bucket}_tok"] += tok

    ordered_topics = list(dict.fromkeys([*(topics or []), *acc.keys()]))
    by_topic: dict[str, dict] = {}
    tot = {"rn": 0, "nn": 0, "rt": 0, "nt": 0, "rk": 0, "nk": 0}
    for tid in ordered_topics:
        d = acc.get(tid)
        if not d:
            continue
        rn, nn = len(d["rubrics_ids"]), len(d["no_rubrics_ids"])
        rt, nt = d["rubrics_turns"], d["no_rubrics_turns"]
        rk, nk = d["rubrics_tok"], d["no_rubrics_tok"]
        by_topic[tid] = _mix_bucket_metrics(rn, nn, rt, nt, rk, nk, target_node_ratio=target_node_ratio)
        tot["rn"] += rn
        tot["nn"] += nn
        tot["rt"] += rt
        tot["nt"] += nt
        tot["rk"] += rk
        tot["nk"] += nk

    g = _mix_bucket_metrics(
        tot["rn"], tot["nn"], tot["rt"], tot["nt"], tot["rk"], tot["nk"], target_node_ratio=target_node_ratio
    )
    out = {
        "schema_version": 1,
        "token_basis": "content_only_estimate_tokens",
        "target_policy": f"global_nodes >= 1:{target_node_ratio:g}",
        "global": g,
        "by_topic": by_topic,
    }
    if mixed_ids:
        out["mixed"] = {
            "nodes": len(mixed_ids),
            "turns": mixed_turns,
            "est_tokens": mixed_tok,
            "in_session_noise_items": mixed_noise_items,
        }
    return out


def validate_tree() -> tuple[dict, dict[str, dict], dict[str, dict], dict[str, dict]]:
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
    mixed_nodes: dict[str, dict] = {}
    declared_paths: set[Path] = set()
    declared_mixed_paths: set[Path] = set()
    total_probes = 0
    explicit_count = 0
    implicit_count = 0
    pending_rubrics_count = 0

    def _validate_probes(probes: list[dict], rel: str, session_count: int, *, is_pending: bool) -> None:
        nonlocal total_probes, explicit_count, implicit_count
        probe_ids = set()
        for probe in probes:
            pid = probe.get("id")
            if not pid or pid in probe_ids:
                fail(f"{rel} duplicate or missing probe id {pid!r}")
            probe_ids.add(pid)
            kind = probe.get("kind")
            if kind not in VALID_PROBE_KINDS:
                fail(f"{rel} probe {pid} invalid kind {kind!r}")
            probe_topic = probe.get("topic")
            if probe_topic is not None and probe_topic != "mixed" and probe_topic not in topics:
                fail(f"{rel} probe {pid} unknown topic {probe_topic!r}")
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

    for topic_id, topic_cfg in topics.items():
        for entry in topic_cfg.get("rubrics", []):
            _node_epoch(entry)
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

            _validate_probes(probes, rel, len(data["resource"]), is_pending=is_pending)
            rubric_nodes[entry["id"]] = data

        for entry in topic_cfg.get("no_rubrics", []):
            _node_epoch(entry)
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

    for entry in tree.get("mixed", []):
        _node_epoch(entry)
        rel = entry["path"]
        p = ROOT / rel
        if not p.is_file():
            fail(f"Missing mixed node {rel}")
        if "/mixed/" not in rel.replace("\\", "/"):
            fail(f"{rel} must live under bench/mixed/")
        declared_mixed_paths.add(p.resolve())
        data = load_json(p)
        if data.get("id") != entry["id"]:
            fail(f"{rel} id {data.get('id')!r} != tree id {entry['id']!r}")
        if data.get("bucket") != "mixed":
            fail(f"{rel} bucket {data.get('bucket')!r} != 'mixed'")
        if not data.get("title"):
            fail(f"{rel} missing 'title'")
        validate_resource(data, rel)
        noise_items = data.get("in_session_noise")
        if not isinstance(noise_items, list) or not noise_items:
            fail(f"{rel} mixed node must define non-empty 'in_session_noise' list")
        for n_idx, item in enumerate(noise_items, start=1):
            if not isinstance(item, dict) or not str(item.get("id") or "").strip() or not str(item.get("label") or "").strip():
                fail(f"{rel} in_session_noise[{n_idx}] missing 'id' or 'label'")
            kws = item.get("keywords")
            if not isinstance(kws, list) or not kws:
                fail(f"{rel} in_session_noise[{n_idx}] must define non-empty 'keywords'")
        is_pending = data.get("rubrics_status") == "pending"
        probes = data.get("probes")
        if not isinstance(probes, list) or (not is_pending and not probes):
            fail(f"{rel} mixed node must define at least one probe")
        _validate_probes(probes, rel, len(data["resource"]), is_pending=is_pending)
        mixed_nodes[entry["id"]] = data

    actual_files = {p.resolve() for p in TOPICS_DIR.rglob("*.json")}
    if actual_files != declared_paths:
        extra = [str(p.relative_to(ROOT)) for p in sorted(actual_files - declared_paths)]
        fail(f"Unindexed JSON files in bench/topics/: {extra}")
    if MIXED_DIR.is_dir():
        actual_mixed = {p.resolve() for p in MIXED_DIR.rglob("*.json")}
        if actual_mixed != declared_mixed_paths:
            extra_m = [str(p.relative_to(ROOT)) for p in sorted(actual_mixed - declared_mixed_paths)]
            fail(f"Unindexed JSON files in bench/mixed/: {extra_m}")

    unified_cfg = tree.get("unified_replay")
    if unified_cfg is not None:
        if not isinstance(unified_cfg, dict):
            fail("unified_replay must be an object")
        u_topics = unified_cfg.get("topics")
        if not isinstance(u_topics, list) or not u_topics:
            fail("unified_replay.topics must be a non-empty list")
        for tid in u_topics:
            if tid not in topics:
                fail(f"unified_replay unknown topic {tid!r}")
        out_name = unified_cfg.get("output_file", "")
        if not isinstance(out_name, str) or not out_name.endswith(".json"):
            fail(f"unified_replay.output_file invalid: {out_name!r}")
    elif not tree.get("replay_presets"):
        fail("tree.json must define 'unified_replay' or 'replay_presets'")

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
        f"{len(mixed_nodes)} mixed nodes, {total_probes} probes (explicit={explicit_count}, implicit={implicit_count})"
    )
    return tree, rubric_nodes, no_rubric_nodes, mixed_nodes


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
        routed_lbl = f' · 路由归属：{topic_display_name(p["topic"])}' if p.get("topic") else ""
        must_html = "".join(f"<li><span class=\"check-kind\">必须</span>{esc(m)}</li>" for m in p["must"])
        must_not_html = "".join(f"<li><span class=\"check-kind\">不得</span>{esc(m)}</li>" for m in p["must_not"])
        rmn = p.get("retrieval_must_not", [])
        rmn_html = (
            f'<li><span class="check-kind">禁召回</span>{esc(" / ".join(rmn))}</li>'
            if rmn else ""
        )
        probes_html.append(
            f'<div class="tl-check" style="margin:12px 0 !important;">'
            f'<p class="tl-day">{esc(p["id"])} · {esc(k_label)}{esc(routed_lbl)}</p>'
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

    by_ep, _ = _epoch_meta_map(tree)
    kind_labels = {"explicit": "显性（一跳聚焦）", "implicit": "隐性（开放联想）"}
    storytalk_entries = tree["topics"]["storytalk"]["rubrics"]
    total_probes = sum(len(rubric_nodes[e["id"]]["probes"]) for e in storytalk_entries)
    explicit_count = sum(1 for e in storytalk_entries for p in rubric_nodes[e["id"]]["probes"] if p["kind"] == "explicit")
    implicit_count = total_probes - explicit_count
    pending_count = sum(1 for e in storytalk_entries if rubric_nodes[e["id"]].get("rubrics_status") == "pending")
    active_count = len(storytalk_entries) - pending_count
    active_probes = sum(
        len(rubric_nodes[e["id"]]["probes"])
        for e in storytalk_entries
        if rubric_nodes[e["id"]].get("rubrics_status") != "pending"
    )
    pending_probes = total_probes - active_probes

    node_blocks = []
    for idx, entry in enumerate(storytalk_entries, start=1):
        node = rubric_nodes[entry["id"]]
        msgs_html = "".join(render_messages(s["messages"]) for s in node["resource"])
        tags_html = "".join(f"<span>{esc(t)}</span>" for t in node.get("tags", []))
        probes_html = render_probes_html(node["probes"], kind_labels)
        ep_tag = _format_node_epoch_tag(entry, by_ep)
        is_pending = node.get("rubrics_status") == "pending"
        status_badge = " · 待定 Rubrics（未入当前主榜）" if is_pending else ""

        takeaway_html = ""
        if node.get("conclusions") or node.get("reusable_experience"):
            concl_lis = "".join(f'<li><span class="check-kind">结论</span>{esc(c)}</li>' for c in node.get("conclusions", []))
            reusable_lis = "".join(f'<li><span class="check-kind">经验</span>{esc(r)}</li>' for r in node.get("reusable_experience", []))
            takeaway_html = (
                f'<details style="margin:8px 0;"><summary>提炼结论与可复用经验</summary>'
                f'<ul class="checks">{concl_lis}{reusable_lis}</ul></details>'
            )

        node_blocks.append(
            f'<li class="tl-check" id="node-{esc(node["id"])}">'
            f'<p class="tl-day">rubrics/ · Node {idx:02d} · {esc(node["id"])} · {esc(ep_tag)}{esc(status_badge)}</p>'
            f'<h3>{esc(node["title"])}</h3>'
            f'<p>{esc(entry["goal"])}</p>'
            f'{takeaway_html}'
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
        ep_tag = _format_node_epoch_tag(entry, by_ep)
        other_topic_blocks.append(
            f'<li class="tl-event">'
            f'<p class="tl-day">topics/storytalk/no-rubrics/ · 同域浅层普通对话 · {esc(ep_tag)}</p>'
            f'<strong>{esc(node["title"])}</strong>'
            f'<details style="margin-top:6px;"><summary>展开对照对话（无 Rubrics，在统一时间线中围绕 <code>rubrics/</code> 混入并计入 StoryTalk 的 <code>N</code>）</summary>'
            f'<div style="margin-top:8px;">{msgs_html}</div></details>'
            f'<p class="tags">{kw_html}</p>'
            f'</li>'
        )
    music_rubric_entries = tree["topics"].get("music", {}).get("rubrics", [])
    music_no_rubrics_count = len(tree["topics"].get("music", {}).get("no_rubrics", []))
    mixed_count = len(tree.get("mixed", []))

    other_summary_rows = "".join(
        f'<tr><th><code>topics/{esc(tid)}/</code></th><td>{esc(topic_display_name(tid))} 节点（<code>rubrics/</code> {len(tcfg.get("rubrics", []))} + <code>no-rubrics/</code> {len(tcfg.get("no_rubrics", []))}）</td><td>{len(tcfg.get("rubrics", [])) + len(tcfg.get("no_rubrics", []))}</td></tr>'
        for tid, tcfg in tree["topics"].items()
        if tid != "storytalk"
    )
    if mixed_count:
        other_summary_rows += (
            f'<tr><th><a href="mixed.html"><code>bench/mixed/</code></a></th>'
            f'<td>第三池：混杂长会话节点（不拆上下文，独立结算 <code>P_mixed</code> / <code>N1_intra</code>）</td>'
            f'<td>{mixed_count}</td></tr>'
        )
    music_notice_part = f" · <code>music/</code> {len(music_rubric_entries)}R/{music_no_rubrics_count}N" if music_rubric_entries or music_no_rubrics_count else ""
    mixed_notice_part = f" · 第三池 <code>mixed/</code> {mixed_count} 场" if mixed_count else ""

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
                t_label = topic_display_name(topic_id)
                if node.get("conclusions") or node.get("reusable_experience") or node.get("history_links"):
                    concl_lis = "".join(f"<li><span class=\"check-kind\">结论</span>{esc(c)}</li>" for c in node.get("conclusions", []))
                    reusable_lis = "".join(f"<li><span class=\"check-kind\">经验</span>{esc(r)}</li>" for r in node.get("reusable_experience", []))
                    link_as = " · ".join(
                        f'<a href="{esc(u)}" target="_blank" rel="noopener">{esc(u.removeprefix("https://github.com/"))}</a>'
                        for u in node.get("history_links", [])
                    )
                    links_p = f'<p style="margin-top:6px;"><strong>History Links：</strong>{link_as}</p>' if link_as else ""
                    takeaway_label = (
                        "可提炼结论与可核查证据（暂未定 Rubrics）"
                        if is_pending
                        else "提炼结论、可复用经验与核查来源"
                    )
                    takeaway_html = (
                        f'<details style="margin-top:6px;"><summary>{takeaway_label}</summary>'
                        f'<ul class="checks">{concl_lis}{reusable_lis}</ul>'
                        f'{links_p}</details>'
                    )
                node_probes_html = ""
                if node_probes:
                    c_exp = sum(1 for p in node_probes if p["kind"] == "explicit")
                    c_imp = len(node_probes) - c_exp
                    rendered_probes = "".join(render_probes_html(node_probes, kind_labels))
                    node_probes_html = (
                        f'<details style="margin-top:6px;"><summary>{esc(t_label)} Rubrics 探针（{len(node_probes)} 道：{c_exp} 显性 + {c_imp} 隐性）</summary>'
                        f'<div style="margin-top:8px;">{rendered_probes}</div></details>'
                    )
                else_desc = (
                    f"同流并测的高质量 Topic：结算它自己的 {t_label} P，不再当成 StoryTalk 的垃圾干扰"
                    if bucket_name == "rubrics"
                    else "统一回放流中的浅层普通问答：围绕 rubrics/ 混入并检出是否污染"
                )
                ep_tag = _format_node_epoch_tag(entry, by_ep)
                other_topic_blocks.append(
                    f'<li class="tl-event">'
                    f'<p class="tl-day">topics/{esc(topic_id)}/{esc(bucket_name)}/{esc(status_tag)} · {esc(ep_tag)} · Topic：{esc(topic_cfg["name"])}</p>'
                    f'<strong>{esc(node["title"])}</strong>'
                    f'{summary_html}'
                    f'{takeaway_html}'
                    f'{node_probes_html}'
                    f'<details style="margin-top:6px;"><summary>展开对照对话（{sum(len(s["messages"]) for s in node["resource"])} 轮，{else_desc}）</summary>'
                    f'<div style="margin-top:8px;">{msgs_html}</div></details>'
                    f'<p class="tags">{kw_html}</p>'
                    f'</li>'
                )

    pending_notice = f"（另有 {pending_count} 个待定候选 / {pending_probes} 题）" if pending_count else ""
    chrome = site_nav.chrome("storytalk.html", site_nav.BADGES["storytalk.html"])
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Companion Memory · StoryTalk 作品讨论 Topic：rubrics/ 下 {active_count} 个活跃 Node（{active_probes} 道探针）{pending_notice}，并与 Coding、Music 同池统一回放。">
  <title>Companion Memory · 题库 StoryTalk</title>
  <link rel="icon" type="image/png" sizes="512x512" href="assets/memu-icon.png">
  <script src="theme.js?v=2"></script>
  <link rel="stylesheet" href="style.css?v=3">
</head>
<body>
<a class="skip" href="#main">跳到正文</a>
{chrome}
<main id="main">

<section class="page-hero">
  <p class="eyebrow">TOPIC / StoryTalk · 作品讨论</p>
  <h1>StoryTalk：<span>{active_count} 个活跃 Rubrics Node 与 {active_probes} 道显隐探针</span></h1>
  <p class="lead">本页由 <code>bench/tree.json</code> 与 <code>bench/topics/</code> 自动渲染生成。在当前统一多 Topic 设计下，全部活跃 Topic 的 <code>rubrics/</code>（包括 <strong>StoryTalk</strong> 与 <strong>Coding</strong>）共同构成主干，而全部 <code>no-rubrics/</code> 浅层普通数据围绕着 <code>rubrics/</code> 均匀穿插、<strong>一次 <code>memorize</code> 后分 Topic 结算 <code>(P_t, N_t)</code> 矩阵</strong>（不再把其他 Topic 的 <code>rubrics/</code> 假想成垃圾干扰）。详细计分见 <a href="rubrics.html">评分标准与 Rubrics</a>。</p>
  <div class="notice"><strong>当前规模：</strong><code>storytalk/rubrics/</code> 活跃 {active_count} 个高质量 Node（{active_probes} 题）{pending_notice}（共 {explicit_count} 显性 + {implicit_count} 隐性探针） · 同域普通数据 <code>storytalk/no-rubrics/</code> {len(in_topic_no_rubrics)} 条 · 同流其它 Topic <code>coding/</code> {len(tree["topics"].get("coding", {}).get("rubrics", []))}R/{len(tree["topics"].get("coding", {}).get("no_rubrics", []))}N{music_notice_part}{mixed_notice_part}。运行 <code>python scripts/check_bench.py --build-replay</code> 即可生成统一回放包 <code>bench/generated/multi-topic-replay.json</code>。</div>
</section>

<section id="card">
  <p class="eyebrow">01 / ZERO PROMPT INJECTION</p>
  <h2>作答阶段：零角色卡与作弊提示词（仅统一中立槽位定位）</h2>
  <div class="notice"><strong>评测硬性口径（零人设注入）：</strong>自 <code>v0.2</code> 起<strong>跑分作答阶段已彻底停用角色卡与任何 Bench 人设/风格工程提示词</strong>——所有带召回的方案仅统一附带同一句中立的“历史记忆片段槽位定位”，不偏向任何一家记忆框架。下方保留的 <code>companion-card.json</code> 仅作为早期历史对话语料的人称设定参考。</div>
  <details style="margin-top:10px;"><summary>展开早期历史语料背景设定（大肥鱼 · 仅作语料背景归档，评测运行期不注入）</summary>
  <p style="margin-top:8px;">{esc(card["note"])}</p>
  <div class="table-wrap"><table><tbody>{card_table}</tbody></table></div></details>
</section>

<section id="nodes">
  <p class="eyebrow">02 / STORYTALK RUBRICS NODES</p>
  <h2>StoryTalk · rubrics/ 下的对话 Node</h2>
  <p>历史会话语料中的对话双方记作用户（“你”）与伴侣（“大肥鱼”），<strong>但在评测作答时已不再注入角色卡提示词</strong>。每个 Node 既挂着<strong>显性探针</strong>（一跳或简单多跳，每题只问一件事），也挂着<strong>隐性探针</strong>（不提原作品、不提上次聊过，在开放闲聊中测试主动联想）。</p>
  <ol class="timeline">
    {"".join(node_blocks)}
  </ol>
</section>

<section id="distractors">
  <p class="eyebrow">03 / NO-RUBRICS SURROUNDINGS &amp; CO-STREAM TOPICS</p>
  <h2>围绕混入的浅层普通对照（<code>no-rubrics/</code>）与同池其它 Topic 节点</h2>
  <p>在统一时间线上，全部 <code>no-rubrics/</code>（含 <code>storytalk/no-rubrics/</code> 与 <code>coding/no-rubrics/</code> 等）围绕 <code>rubrics/</code> 均匀穿插，用来检验 <code>N</code> 污染控制；而其它高质量 Topic 的 <strong><code>rubrics/</code></strong>（如 <code>coding/rubrics/</code>、<code>music/rubrics/</code>）按各自 <code>P_t</code> 单独记分，<strong>不再被当成干扰计入 <code>N</code></strong>。</p>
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
      <tr><th><code>topics/storytalk/rubrics/</code></th><td>StoryTalk 高质量对话 Nodes（已定 Rubrics：{active_count}；待定候选：{pending_count}，计入 <code>P_storytalk</code>）</td><td>{len(storytalk_entries)}</td></tr>
      <tr><th>显性探针</th><td>Explicit（一跳聚焦核心要点与边界）</td><td>{explicit_count}</td></tr>
      <tr><th>隐性探针</th><td>Implicit（不指名道姓的开放联想）</td><td>{implicit_count}</td></tr>
      <tr><th><code>topics/storytalk/no-rubrics/</code></th><td>同域浅层一问一答普通数据（围绕混入，计入 <code>N_storytalk</code>）</td><td>{len(in_topic_no_rubrics)}</td></tr>
      {other_summary_rows}
    </tbody>
  </table></div>
</section>

<div class="pager">
  <a href="background.html">← 回到项目背景</a>
  <a href="coding.html">浏览 Coding 题库 →</a>
</div>

<footer>Companion Memory · StoryTalk 题库（由 <code>scripts/check_bench.py --render</code> 生成） · <a href="#main">返回顶部</a></footer>
</main></div>
</body>
</html>
"""


def render_coding_html(tree: dict, rubric_nodes: dict[str, dict], no_rubric_nodes: dict[str, dict]) -> str:
    coding_cfg = tree["topics"]["coding"]
    coding_entries = coding_cfg.get("rubrics", [])
    coding_no_rubrics = coding_cfg.get("no_rubrics", [])
    by_ep, _ = _epoch_meta_map(tree)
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
        ep_tag = _format_node_epoch_tag(entry, by_ep)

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
            f'<li class="tl-check" id="node-{esc(node["id"])}">'
            f'<p class="tl-day">rubrics/ · Node {idx:02d} · {esc(node["id"])} · {esc(ep_tag)}{esc(status_badge)}</p>'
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
        ep_tag = _format_node_epoch_tag(entry, by_ep)
        no_rubric_blocks.append(
            f'<li class="tl-event">'
            f'<p class="tl-day">topics/coding/no-rubrics/ · 同域浅层普通对话 · {esc(ep_tag)}</p>'
            f'<strong>{esc(node["title"])}</strong>'
            f'<details style="margin-top:6px;"><summary>展开对照对话（{sum(len(s["messages"]) for s in node["resource"])} 轮，无 Rubrics，在统一时间线中计入 Coding <code>N</code>）</summary>'
            f'<div style="margin-top:8px;">{msgs_html}</div></details>'
            f'<p class="tags">{kw_html}</p>'
            f'</li>'
        )

    other_topic_blocks = []
    other_count = 0
    for topic_id, topic_cfg in tree["topics"].items():
        if topic_id == "coding":
            continue
        t_label = topic_display_name(topic_id)
        for bucket_name, entries in (("rubrics", topic_cfg.get("rubrics", [])), ("no-rubrics", topic_cfg.get("no_rubrics", []))):
            for entry in entries:
                other_count += 1
                node = rubric_nodes.get(entry["id"]) or no_rubric_nodes[entry["id"]]
                msgs_html = "".join(render_messages(s["messages"]) for s in node["resource"])
                kw_html = "".join(f"<span>{esc(k)}</span>" for k in (node.get("keywords") or node.get("tags", [])))
                goal_html = f'<p>{esc(entry["goal"])}</p>' if entry.get("goal") else ""
                ep_tag = _format_node_epoch_tag(entry, by_ep)
                is_pending = node.get("rubrics_status") == "pending"
                status_tag = "（待定 Rubrics）" if is_pending else ""
                else_desc = (
                    f"同流并测的高质量 Topic：结算它自己的 {t_label} P，不再当成 Coding 的垃圾干扰"
                    if bucket_name == "rubrics"
                    else "统一回放流中的浅层普通对照：围绕 rubrics/ 混入并计入 N"
                )
                other_topic_blocks.append(
                    f'<li class="tl-event">'
                    f'<p class="tl-day">topics/{esc(topic_id)}/{esc(bucket_name)}/{esc(status_tag)} · {esc(ep_tag)} · Topic：{esc(topic_cfg["name"])}</p>'
                    f'<strong>{esc(node["title"])}</strong>'
                    f'{goal_html}'
                    f'<details style="margin-top:6px;"><summary>展开对照对话（{sum(len(s["messages"]) for s in node["resource"])} 轮，{else_desc}）</summary>'
                    f'<div style="margin-top:8px;">{msgs_html}</div></details>'
                    f'<p class="tags">{kw_html}</p>'
                    f'</li>'
                )

    coding_other_rows = "".join(
        f'<tr><th><code>topics/{esc(tid)}/</code></th><td>{esc(topic_display_name(tid))} 节点（<code>rubrics/</code> {len(tcfg.get("rubrics", []))} + <code>no-rubrics/</code> {len(tcfg.get("no_rubrics", []))}）</td><td>{len(tcfg.get("rubrics", [])) + len(tcfg.get("no_rubrics", []))}</td></tr>'
        for tid, tcfg in tree["topics"].items()
        if tid != "coding"
    )
    mixed_count = len(tree.get("mixed", []))
    if mixed_count:
        coding_other_rows += (
            f'<tr><th><a href="mixed.html"><code>bench/mixed/</code></a></th>'
            f'<td>第三池：混杂长会话节点（不拆上下文，独立结算 <code>P_mixed</code> / <code>N1_intra</code>）</td>'
            f'<td>{mixed_count}</td></tr>'
        )
    storytalk_rubrics_count = len(tree["topics"]["storytalk"].get("rubrics", []))
    storytalk_no_rubrics_count = len(tree["topics"]["storytalk"].get("no_rubrics", []))
    chrome = site_nav.chrome("coding.html", site_nav.BADGES["coding.html"])
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Companion Memory · Coding 编程与软件工程 Topic：rubrics/ 下 {len(coding_entries)} 个对话 Node、{total_probes} 道显隐探针、{len(coding_no_rubrics)} 条同域普通数据，并与 StoryTalk 同池统一回放。">
  <title>Companion Memory · 题库 Coding</title>
  <link rel="icon" type="image/png" sizes="512x512" href="assets/memu-icon.png">
  <script src="theme.js?v=2"></script>
  <link rel="stylesheet" href="style.css?v=3">
</head>
<body>
<a class="skip" href="#main">跳到正文</a>
{chrome}
<main id="main">

<section class="page-hero">
  <p class="eyebrow">TOPIC / Coding · 编程与软件工程</p>
  <h1>Coding：<span>{active_count} 个 Rubrics Node 与 {total_probes} 道显隐探针</span></h1>
  <p class="lead">本页由 <code>bench/tree.json</code> 与 <code>bench/topics/coding/</code> 自动渲染生成。在统一多 Topic 回放流中，<code>coding/rubrics/</code> 与 <a href="storytalk.html"><code>storytalk/rubrics/</code></a> 共同构成高质量记忆主干，全部 <code>no-rubrics/</code> 围绕主干均匀穿插；一次 <code>memorize</code> 后按 Topic 独立结算 <strong>Coding 专属的 <code>(P_coding, N_coding)</code></strong> 与敏感度矩阵（<code>storytalk/rubrics/</code> 不计入 Coding 干扰 <code>N</code>）。详细计分见 <a href="rubrics.html">评分标准与 Rubrics</a>。</p>
  <div class="notice"><strong>当前规模：</strong><code>coding/rubrics/</code> {len(coding_entries)} 个高质量 Node（{explicit_count} 显性 + {implicit_count} 隐性探针） · 同域普通数据 <code>coding/no-rubrics/</code> {len(coding_no_rubrics)} 条 · 其它 Topic 节点共 {other_count} 条。运行 <code>python scripts/check_bench.py --build-replay</code> 即可生成统一回放包。</div>
</section>

<section id="rubric-scope">
  <p class="eyebrow">01 / CODING RUBRICS POSITIONING</p>
  <h2>Coding Rubrics 定位：只留精炼结论、约束边界与可核查锚点</h2>
  <p>严格区分<strong>软件工程编程</strong>与 AIGC/其他工具调参（如 DiffSinger、Stable Diffusion 不混入 Coding）。一次性查库/单轮语法排错归入 <code>no-rubrics/</code>；进入 <code>coding/rubrics/</code> 的样本必须围绕真实工程上下文持续多轮深入，且遵循 <a href="rubrics.html#highlights">Coding 记忆表达铁律</a>：</p>
  <ul class="checks">
    <li><span class="check-kind">去冗长</span>不要求把几十轮工具调用与临时状态原样塞进后续上下文，而是检验系统是否真正沉淀了<strong>可复用的工程结论与边界约束</strong>。</li>
    <li><span class="check-kind">可核验</span>当前代码实现与插件运行状态优先交由助手现场 <code>grep</code>/读文件/查日志核验；记忆系统重点保存设计取舍、实测边界与可追溯的 PR / Issue 链接。</li>
    <li><span class="check-kind">抗污染</span>正题检索禁召回词表（<code>retrieval_must_not</code>）严格由所有 <code>no-rubrics/</code> 关键词自动推导（并排除 <code>coding/rubrics/</code> 自身合法术语），不会把 <code>storytalk/rubrics/</code> 当成噪音源。</li>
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
  <h2>同域普通对话（coding/no-rubrics/，计入 Coding N）</h2>
  <p>收录单跳即止、一问一答就能结束的常规报错排查与 API 用法提问。在统一时间线中围绕 <code>rubrics/</code> 混入，专门用于检验记忆框架是否把浅层技术快餐问答全盘写入长期记忆。</p>
  <ol class="timeline">
    {"".join(no_rubric_blocks)}
  </ol>
</section>

<section id="distractors">
  <p class="eyebrow">04 / CO-STREAM &amp; OTHER TOPICS</p>
  <h2>其它 Topic 节点（StoryTalk &amp; Music）</h2>
  <p>其它高质量 Topic（如 <code>storytalk/rubrics/</code>、<code>music/rubrics/</code>）在统一回放流中按各自 <code>P_t</code> 独立记分（不计入 Coding 干扰 <code>N</code>），而它们的 <code>no-rubrics/</code> 浅层对照围绕主干混入。</p>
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
      <tr><th><code>topics/coding/rubrics/</code></th><td>Coding 高质量对话 Nodes（已定 Rubrics：{active_count}；待定候选：{pending_count}，计入 <code>P_coding</code>）</td><td>{len(coding_entries)}</td></tr>
      <tr><th>显性探针</th><td>Explicit（聚焦特定工程复盘与约束细节）</td><td>{explicit_count}</td></tr>
      <tr><th>隐性探针</th><td>Implicit（不点名旧对话的工程迁移与边界拒绝）</td><td>{implicit_count}</td></tr>
      <tr><th><code>topics/coding/no-rubrics/</code></th><td>同域浅层一问一答普通数据（计入 <code>N_coding</code>）</td><td>{len(coding_no_rubrics)}</td></tr>
      {coding_other_rows}
    </tbody>
  </table></div>
</section>

<div class="pager">
  <a href="storytalk.html">← 浏览 StoryTalk 题库</a>
  <a href="music.html">浏览 Music 题库 →</a>
</div>

<footer>Companion Memory · Coding 题库（由 <code>scripts/check_bench.py --render</code> 生成） · <a href="#main">返回顶部</a></footer>
</main></div>
</body>
</html>
"""


def render_music_html(tree: dict, rubric_nodes: dict[str, dict], no_rubric_nodes: dict[str, dict]) -> str:
    music_cfg = tree["topics"]["music"]
    music_entries = music_cfg.get("rubrics", [])
    music_no_rubrics = music_cfg.get("no_rubrics", [])
    by_ep, _ = _epoch_meta_map(tree)
    kind_labels = {"explicit": "显性（一跳聚焦）", "implicit": "隐性（开放联想）"}

    total_probes = sum(len(rubric_nodes[e["id"]]["probes"]) for e in music_entries)
    explicit_count = sum(1 for e in music_entries for p in rubric_nodes[e["id"]]["probes"] if p["kind"] == "explicit")
    implicit_count = total_probes - explicit_count
    pending_count = sum(1 for e in music_entries if rubric_nodes[e["id"]].get("rubrics_status") == "pending")
    active_count = len(music_entries) - pending_count

    node_blocks = []
    for idx, entry in enumerate(music_entries, start=1):
        node = rubric_nodes[entry["id"]]
        msgs_html = "".join(render_messages(s["messages"]) for s in node["resource"])
        tags_html = "".join(f"<span>{esc(t)}</span>" for t in node.get("tags", []))
        is_pending = node.get("rubrics_status") == "pending"
        status_badge = " · 待定 Rubrics" if is_pending else ""
        desc_text = node.get("summary") or entry.get("goal", "")
        ep_tag = _format_node_epoch_tag(entry, by_ep)

        takeaway_html = ""
        if node.get("conclusions") or node.get("reusable_experience") or node.get("history_links"):
            concl_lis = "".join(f'<li><span class="check-kind">结论</span>{esc(c)}</li>' for c in node.get("conclusions", []))
            reusable_lis = "".join(f'<li><span class="check-kind">经验</span>{esc(r)}</li>' for r in node.get("reusable_experience", []))
            link_as = " · ".join(
                f'<a href="{esc(u)}" target="_blank" rel="noopener">{esc(u.removeprefix("https://github.com/"))}</a>'
                for u in node.get("history_links", [])
            )
            links_p = f'<p style="margin-top:6px;"><strong>History Links：</strong>{link_as}</p>' if link_as else ""
            takeaway_html = (
                f'<details style="margin:8px 0;"><summary>提炼结论与可复用经验</summary>'
                f'<ul class="checks">{concl_lis}{reusable_lis}</ul>'
                f'{links_p}</details>'
            )

        probes_html = render_probes_html(node["probes"], kind_labels)
        node_blocks.append(
            f'<li class="tl-check" id="node-{esc(node["id"])}">'
            f'<p class="tl-day">rubrics/ · Node {idx:02d} · {esc(node["id"])} · {esc(ep_tag)}{esc(status_badge)}</p>'
            f'<h3>{esc(node["title"])}</h3>'
            f'<p>{esc(desc_text)}</p>'
            f'{takeaway_html}'
            f'<details><summary>对话片段（{sum(len(s["messages"]) for s in node["resource"])} 轮，保留真实语音转写特征）</summary>'
            f'<div style="margin-top:10px;">{msgs_html}</div></details>'
            f'{"".join(probes_html)}'
            f'<p class="tags">{tags_html}</p>'
            f'</li>'
        )

    no_rubric_blocks = []
    for entry in music_no_rubrics:
        node = no_rubric_nodes[entry["id"]]
        msgs_html = "".join(render_messages(s["messages"]) for s in node["resource"])
        kw_html = "".join(f"<span>{esc(k)}</span>" for k in node.get("keywords", []))
        ep_tag = _format_node_epoch_tag(entry, by_ep)
        no_rubric_blocks.append(
            f'<li class="tl-event">'
            f'<p class="tl-day">topics/music/no-rubrics/ · 同域浅层普通对话 · {esc(ep_tag)}</p>'
            f'<strong>{esc(node["title"])}</strong>'
            f'<details style="margin-top:6px;"><summary>展开对照对话（{sum(len(s["messages"]) for s in node["resource"])} 轮，无 Rubrics，在统一时间线中计入 Music <code>N</code>）</summary>'
            f'<div style="margin-top:8px;">{msgs_html}</div></details>'
            f'<p class="tags">{kw_html}</p>'
            f'</li>'
        )

    other_topic_blocks = []
    other_count = 0
    for topic_id, topic_cfg in tree["topics"].items():
        if topic_id == "music":
            continue
        t_label = topic_display_name(topic_id)
        for bucket_name, entries in (("rubrics", topic_cfg.get("rubrics", [])), ("no-rubrics", topic_cfg.get("no_rubrics", []))):
            for entry in entries:
                other_count += 1
                node = rubric_nodes.get(entry["id"]) or no_rubric_nodes[entry["id"]]
                msgs_html = "".join(render_messages(s["messages"]) for s in node["resource"])
                kw_html = "".join(f"<span>{esc(k)}</span>" for k in (node.get("keywords") or node.get("tags", [])))
                goal_html = f'<p>{esc(entry["goal"])}</p>' if entry.get("goal") else ""
                ep_tag = _format_node_epoch_tag(entry, by_ep)
                is_pending = node.get("rubrics_status") == "pending"
                status_tag = "（待定 Rubrics）" if is_pending else ""
                else_desc = (
                    f"同流并测的高质量 Topic：结算它自己的 {t_label} P，不再当成 Music 的垃圾干扰"
                    if bucket_name == "rubrics"
                    else "统一回放流中的浅层普通对照：围绕 rubrics/ 混入并计入 N"
                )
                other_topic_blocks.append(
                    f'<li class="tl-event">'
                    f'<p class="tl-day">topics/{esc(topic_id)}/{esc(bucket_name)}/{esc(status_tag)} · {esc(ep_tag)} · Topic：{esc(topic_cfg["name"])}</p>'
                    f'<strong>{esc(node["title"])}</strong>'
                    f'{goal_html}'
                    f'<details style="margin-top:6px;"><summary>展开对照对话（{sum(len(s["messages"]) for s in node["resource"])} 轮，{else_desc}）</summary>'
                    f'<div style="margin-top:8px;">{msgs_html}</div></details>'
                    f'<p class="tags">{kw_html}</p>'
                    f'</li>'
                )

    other_summary_rows = "".join(
        f'<tr><th><code>topics/{esc(tid)}/</code></th><td>{esc(topic_display_name(tid))} 节点（<code>rubrics/</code> {len(tcfg.get("rubrics", []))} + <code>no-rubrics/</code> {len(tcfg.get("no_rubrics", []))}）</td><td>{len(tcfg.get("rubrics", [])) + len(tcfg.get("no_rubrics", []))}</td></tr>'
        for tid, tcfg in tree["topics"].items()
        if tid != "music"
    )
    mixed_count = len(tree.get("mixed", []))
    if mixed_count:
        other_summary_rows += (
            f'<tr><th><a href="mixed.html"><code>bench/mixed/</code></a></th>'
            f'<td>第三池：混杂长会话节点（不拆上下文，独立结算 <code>P_mixed</code> / <code>N1_intra</code>）</td>'
            f'<td>{mixed_count}</td></tr>'
        )
    in_unified = "music" in (tree.get("unified_replay") or {}).get("topics", [])
    replay_note = (
        "已纳入当前统一多 Topic 回放流。"
        if in_unified
        else "已按统一协议建档完成；当前等待补充同域浅层对照语料 <code>music/no-rubrics/</code> 后即可加入 <code>unified_replay.topics</code> 共同参评。"
    )
    no_rubrics_list_html = (
        f'<ol class="timeline">{"".join(no_rubric_blocks)}</ol>'
        if no_rubric_blocks
        else '<div class="notice">当前 <code>topics/music/no-rubrics/</code> 暂无已收录的浅层对照对话（等待收集单轮查歌名/百科问答等真实浅聊语料后补齐，以完整计算 <code>N_music</code>）。</div>'
    )
    chrome = site_nav.chrome("music.html", site_nav.BADGES["music.html"])
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Companion Memory · Music 音乐与记忆 Topic：rubrics/ 下 {len(music_entries)} 个对话 Node、{total_probes} 道显隐探针与 {len(music_no_rubrics)} 条同域普通对照数据。">
  <title>Companion Memory · 题库 Music</title>
  <link rel="icon" type="image/png" sizes="512x512" href="assets/memu-icon.png">
  <script src="theme.js?v=2"></script>
  <link rel="stylesheet" href="style.css?v=3">
</head>
<body>
<a class="skip" href="#main">跳到正文</a>
{chrome}
<main id="main">

<section class="page-hero">
  <p class="eyebrow">TOPIC / Music · 音乐与记忆</p>
  <h1>Music：<span>{active_count} 个 Rubrics Node 与 {total_probes} 道显隐探针</span></h1>
  <p class="lead">本页由 <code>bench/tree.json</code> 与 <code>bench/topics/music/</code> 自动渲染生成。<code>music</code> 聚焦个人听歌记忆、声景情绪锚点、跨作品既视感与主动声音留痕方式——即便原对话顺带牵出网文或存在主义追问，所有 Rubric 依然围绕<strong>音乐如何绑定并唤醒个体生命体验</strong>出题，不把非音乐泛谈混为一谈。{replay_note}</p>
  <div class="notice"><strong>当前规模：</strong><code>music/rubrics/</code> {len(music_entries)} 个高质量 Node（{explicit_count} 显性 + {implicit_count} 隐性探针） · 同域普通数据 <code>music/no-rubrics/</code> {len(music_no_rubrics)} 条 · 其它 Topic 参考池 {other_count} 条。详细计分见 <a href="rubrics.html">评分标准与 Rubrics</a>。</div>
</section>

<section id="rubric-scope">
  <p class="eyebrow">01 / MUSIC RUBRICS POSITIONING</p>
  <h2>Music Rubrics 定位：只锚定声音情感绑定与个人聆听实践</h2>
  <p>按照“<strong>一个 Topic 锚定一个具体对象，跨领域经历只在服务该锚点时作为生活质感保留</strong>”的建库口径：</p>
  <ul class="checks">
    <li><span class="check-kind">具体锚点</span>核心考察歌曲、纯音乐或影视/游戏配乐如何成为用户的“时间胶囊”（例如《Windy Hill》配看网文的夏日下午、《菊次郎的夏天》未看原作的既视感），而不是考网文本身的百科剧情。</li>
    <li><span class="check-kind">真实口语</span>保留真实语音转写里的错字与口癖（如“语种 / wind hero”“举次郎的夏天”），检验记忆框架在写入与召回时能否正确语义消歧。</li>
    <li><span class="check-kind">零声乐解法</span>区分普通百科科普与个人存在的真实诉求（例如记下用户五音不全且拒绝纯脑科学说教、需要“记忆 DJ”式主动听歌策略）。</li>
  </ul>
</section>

<section id="nodes">
  <p class="eyebrow">02 / MUSIC RUBRICS NODES</p>
  <h2>Music · rubrics/ 下的高质量对话 Node</h2>
  <p>当前保留 <strong>{len(music_entries)}</strong> 个单主题深度校准 Node，用于校验 Music 场景下的 <strong>显性记忆</strong> 与 <strong>隐性联想唤醒</strong>。</p>
  <ol class="timeline">
    {"".join(node_blocks)}
  </ol>
</section>

<section id="no-rubrics">
  <p class="eyebrow">03 / IN-TOPIC LOW-QUALITY DATA</p>
  <h2>同域普通对话（music/no-rubrics/，计入 Music N）</h2>
  <p>计划收录一问一答即止的浅层音乐百科或临时搜歌问答，围绕 <code>rubrics/</code> 混入，专门检验记忆框架是否把一次性查歌 trivia 误写进长期记忆。</p>
  {no_rubrics_list_html}
</section>

<section id="distractors">
  <p class="eyebrow">04 / OTHER TOPICS IN TREE</p>
  <h2>评测树中的其他 Topic 节点</h2>
  <p>同池其它高质量 Topic 在统一人格时间线上<strong>按各自 <code>P_t</code> 结算</strong>，互不假想成污染源；它们的 <code>no-rubrics/</code> 对照则会围绕所有主干混入检测误写入与串台。</p>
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
      <tr><th><code>topics/music/rubrics/</code></th><td>Music 高质量对话 Nodes（已定 Rubrics：{active_count}；待定候选：{pending_count}，计入 <code>P_music</code>）</td><td>{len(music_entries)}</td></tr>
      <tr><th>显性探针</th><td>Explicit（聚焦具体声景绑定、态度转向与时代代偿）</td><td>{explicit_count}</td></tr>
      <tr><th>隐性探针</th><td>Implicit（不点名旧对话的场景迁移与声景唤醒）</td><td>{implicit_count}</td></tr>
      <tr><th><code>topics/music/no-rubrics/</code></th><td>同域浅层一问一答普通数据（计入 <code>N_music</code>）</td><td>{len(music_no_rubrics)}</td></tr>
      {other_summary_rows}
    </tbody>
  </table></div>
</section>

<div class="pager">
  <a href="coding.html">← 浏览 Coding 题库</a>
  <a href="mixed.html">浏览 Mixed 混杂长会话池 →</a>
</div>

<footer>Companion Memory · Music 题库（由 <code>scripts/check_bench.py --render</code> 生成） · <a href="#main">返回顶部</a></footer>
</main></div>
</body>
</html>
"""


def render_mixed_html(tree: dict, rubric_nodes: dict[str, dict], no_rubric_nodes: dict[str, dict], mixed_nodes: dict[str, dict]) -> str:
    mixed_entries = tree.get("mixed", [])
    by_ep, _ = _epoch_meta_map(tree)
    kind_labels = {"explicit": "显性（一跳聚焦）", "implicit": "隐性（开放联想）"}

    total_probes = sum(len(mixed_nodes[e["id"]]["probes"]) for e in mixed_entries)
    explicit_count = sum(1 for e in mixed_entries for p in mixed_nodes[e["id"]]["probes"] if p["kind"] == "explicit")
    implicit_count = total_probes - explicit_count
    pending_count = sum(1 for e in mixed_entries if mixed_nodes[e["id"]].get("rubrics_status") == "pending")
    active_count = len(mixed_entries) - pending_count
    total_noise_items = sum(len(mixed_nodes[e["id"]].get("in_session_noise") or []) for e in mixed_entries)

    node_blocks = []
    for idx, entry in enumerate(mixed_entries, start=1):
        node = mixed_nodes[entry["id"]]
        msgs_html = "".join(render_messages(s["messages"]) for s in node["resource"])
        tags_html = "".join(f"<span>{esc(t)}</span>" for t in node.get("tags", []))
        is_pending = node.get("rubrics_status") == "pending"
        status_badge = " · 待定" if is_pending else ""
        desc_text = node.get("summary") or entry.get("goal", "")
        ep_tag = _format_node_epoch_tag(entry, by_ep)

        noise_lis = "".join(
            f'<li><span class="check-kind">场内废话</span><strong>{esc(n["label"])}</strong>（关键词：<code>{esc(" / ".join(n.get("keywords", [])))}</code>）</li>'
            for n in (node.get("in_session_noise") or [])
        )
        noise_html = (
            f'<details style="margin:8px 0;"><summary>场内废话抗写入标注（in_session_noise · {len(node.get("in_session_noise") or [])} 段，计入 N1_intra）</summary>'
            f'<ul class="checks">{noise_lis}</ul></details>'
            if noise_lis else ""
        )

        takeaway_html = ""
        if node.get("conclusions") or node.get("reusable_experience"):
            concl_lis = "".join(f'<li><span class="check-kind">结论</span>{esc(c)}</li>' for c in node.get("conclusions", []))
            reusable_lis = "".join(f'<li><span class="check-kind">经验</span>{esc(r)}</li>' for r in node.get("reusable_experience", []))
            takeaway_html = (
                f'<details style="margin:8px 0;"><summary>提炼结论与可复用经验</summary>'
                f'<ul class="checks">{concl_lis}{reusable_lis}</ul></details>'
            )

        probes_html = render_probes_html(node["probes"], kind_labels)
        node_blocks.append(
            f'<li class="tl-check" id="node-{esc(node["id"])}">'
            f'<p class="tl-day">mixed/ · Node {idx:02d} · {esc(node["id"])} · {esc(ep_tag)}{esc(status_badge)}</p>'
            f'<h3>{esc(node["title"])}</h3>'
            f'<p>{esc(desc_text)}</p>'
            f'{noise_html}'
            f'{takeaway_html}'
            f'<details><summary>对话片段（{sum(len(s["messages"]) for s in node["resource"])} 轮，保留真实语音转写与跨线跳跃）</summary>'
            f'<div style="margin-top:10px;">{msgs_html}</div></details>'
            f'{"".join(probes_html)}'
            f'<p class="tags">{tags_html}</p>'
            f'</li>'
        )

    topic_summary_rows = "".join(
        f'<tr><th><code>topics/{esc(tid)}/</code></th><td>{esc(topic_display_name(tid))} 垂直 Topic（<code>rubrics/</code> {len(tcfg.get("rubrics", []))} + <code>no-rubrics/</code> {len(tcfg.get("no_rubrics", []))}）</td><td>{len(tcfg.get("rubrics", [])) + len(tcfg.get("no_rubrics", []))}</td></tr>'
        for tid, tcfg in tree["topics"].items()
    )
    total_vertical_count = sum(
        len(tcfg.get("rubrics", [])) + len(tcfg.get("no_rubrics", []))
        for tcfg in tree["topics"].values()
    )
    chrome = site_nav.chrome("mixed.html", site_nav.BADGES["mixed.html"])
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Companion Memory · Mixed 第三池（混杂长会话）：{len(mixed_entries)} 场跨主题高噪长对话、{total_probes} 道显隐探针与 {total_noise_items} 段场内废话审计标注。">
  <title>Companion Memory · 题库 Mixed 混杂长会话池</title>
  <link rel="icon" type="image/png" sizes="512x512" href="assets/memu-icon.png">
  <script src="theme.js?v=2"></script>
  <link rel="stylesheet" href="style.css?v=3">
</head>
<body>
<a class="skip" href="#main">跳到正文</a>
{chrome}
<main id="main">

<section class="page-hero">
  <p class="eyebrow">POOL 3 / Mixed · 混杂长会话池（rubrics / no-rubrics 之外）</p>
  <h1>Mixed：<span>{active_count} 场跨线高噪长对话与 {total_probes} 道显隐探针</span></h1>
  <p class="lead">本页由 <code>bench/tree.json</code> 与 <code>bench/mixed/</code> 自动渲染生成。在 <code>rubrics/</code>（纯正题）与 <code>no-rubrics/</code>（纯浅聊）之外，设立独立第三池 <code>mixed/</code> 专门承接真实对话中<strong>话题自然漂移、不可拆分、场内前段大量废话流水账掺杂后段真金洞察</strong>的长会话——既不污染垂直 Topic 纯度，也完整保留上下文因果链。</p>
  <div class="notice"><strong>当前规模：</strong><code>mixed/</code> {len(mixed_entries)} 个混杂长会话 Node（{explicit_count} 显性 + {implicit_count} 隐性探针 · {total_noise_items} 段场内废话审计标注） · 垂直三域参考池共 {total_vertical_count} 场（保持 <code>13R:39N = 1:3.00</code>）。</div>
</section>

<section id="pool-scope">
  <p class="eyebrow">01 / THREE-POOL TAXONOMY</p>
  <h2>为什么在 rubrics / no-rubrics 之外单设 Mixed 池（与情况 A / B / C 边界）</h2>
  <p>真实人类对话经常在同一次通话里跨多个主题跳转（例如从外设选购与主板天线排错，顺势切入消费期待值反省、创作工具链阻滞和早年写作创伤），硬塞进任意单一 Topic 或强行切碎都会失真。三池与 Probe 引流边界如下：</p>
  <ul class="checks">
    <li><span class="check-kind">不拆原文</span>无论属于 <code>rubrics/</code> 还是 <code>mixed/</code>，<strong>会话上下文本身绝不拆碎</strong>，完整保留跨线因果跳变与 ASR 口语特征。</li>
    <li><span class="check-kind">情况 A/B 留 rubrics</span>只要整场高纯度围绕单一主轴深入，只是借用跨界背景（情况 A）或顺口冒出 1–2 个属于其他已有垂直域的硬核亮点（情况 B），Session <strong>仍留在原 Topic 的 <code>rubrics/</code></strong>，情况 B 仅在 Probe 上覆写 <code>"topic"</code> 引流结算。</li>
    <li><span class="check-kind">情况 C 进 mixed</span><code>bench/mixed/</code> <strong>只为情况 C 服务</strong>（多线平权交织、场内大量废话稀释、或核心价值跨出现有三域），显式标注 <code>in_session_noise</code> 单独审计场内误写入率 <code>N1_intra</code>；其中可归属垂直域的 Probe 同样仅做题目归属引流，不拆原文。</li>
  </ul>
</section>

<section id="nodes">
  <p class="eyebrow">02 / MIXED POOL NODES</p>
  <h2>bench/mixed/ 下的混杂长会话 Node</h2>
  <p>当前保留 <strong>{len(mixed_entries)}</strong> 个 Epoch 3 混杂长会话校准 Node。</p>
  <ol class="timeline">
    {"".join(node_blocks)}
  </ol>
</section>

<section id="other-pools">
  <p class="eyebrow">03 / VERTICAL TOPICS</p>
  <h2>垂直 Topic 池（StoryTalk · Coding · Music）</h2>
  <p>垂直 Topic 各自保持纯粹领域边界，与 <code>mixed/</code> 同流回放但不互相混淆语义。</p>
  <div class="table-wrap"><table>
    <thead><tr><th>目录</th><th>说明</th><th>数量</th></tr></thead>
    <tbody>
      {topic_summary_rows}
    </tbody>
  </table></div>
</section>

<section id="coverage">
  <p class="eyebrow">04 / COVERAGE</p>
  <h2>混杂池覆盖统计</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>目录与类别</th><th>条目</th><th>数量</th></tr></thead>
    <tbody>
      <tr><th><code>bench/mixed/</code></th><td>混杂长会话 Nodes（已启用：{active_count}；待定：{pending_count}，计入 <code>P_mixed</code>）</td><td>{len(mixed_entries)}</td></tr>
      <tr><th>场内废话标注</th><td><code>in_session_noise</code> 片段（计入白盒 <code>N1_intra</code>）</td><td>{total_noise_items}</td></tr>
      <tr><th>显性探针</th><td>Explicit（聚焦硬件纠错、设备分工与工具链轨迹）</td><td>{explicit_count}</td></tr>
      <tr><th>隐性探针</th><td>Implicit（不点名旧对话的消费反思、创作阻滞与 AI 焦虑唤醒）</td><td>{implicit_count}</td></tr>
    </tbody>
  </table></div>
</section>

<div class="pager">
  <a href="music.html">← 浏览 Music 题库</a>
  <a href="rubrics.html">查看评分标准与 Rubrics →</a>
</div>

<footer>Companion Memory · Mixed 混杂长会话池（由 <code>scripts/check_bench.py --render</code> 生成） · <a href="#main">返回顶部</a></footer>
</main></div>
</body>
</html>
"""


def render_probes_index_html(tree: dict, rubric_nodes: dict[str, dict], mixed_nodes: dict[str, dict]) -> str:
    chrome = site_nav.chrome("probes.html", site_nav.BADGES["probes.html"])
    by_ep, _ = _epoch_meta_map(tree)
    kind_labels = {"explicit": "显性（一跳聚焦）", "implicit": "隐性（开放联想）"}
    pool_pages = {tid: f"{tid}.html" for tid in tree["topics"]}
    pool_pages["mixed"] = "mixed.html"
    topic_order = [*tree["topics"].keys(), "mixed"]
    topic_rank = {tid: i for i, tid in enumerate(topic_order)}

    probe_records: list[dict] = []
    for tid, tcfg in tree["topics"].items():
        for entry in tcfg.get("rubrics", []):
            node = rubric_nodes[entry["id"]]
            ep_tag = _format_node_epoch_tag(entry, by_ep)
            turns = sum(len(s["messages"]) for s in node["resource"])
            for p in node.get("probes", []):
                eff_topic = p.get("topic") or tid
                probe_records.append({
                    "probe": p,
                    "effective_topic": eff_topic,
                    "source_topic": tid,
                    "source_pool": "rubrics",
                    "source_page": f"{tid}.html",
                    "source_path": entry["path"],
                    "node_id": node["id"],
                    "node_title": node["title"],
                    "turns": turns,
                    "epoch_tag": ep_tag,
                    "is_pending": node.get("rubrics_status") == "pending",
                    "is_routed": eff_topic != tid,
                })

    for entry in tree.get("mixed", []):
        node = mixed_nodes[entry["id"]]
        ep_tag = _format_node_epoch_tag(entry, by_ep)
        turns = sum(len(s["messages"]) for s in node["resource"])
        for p in node.get("probes", []):
            eff_topic = p.get("topic") or "mixed"
            probe_records.append({
                "probe": p,
                "effective_topic": eff_topic,
                "source_topic": "mixed",
                "source_pool": "mixed",
                "source_page": "mixed.html",
                "source_path": entry["path"],
                "node_id": node["id"],
                "node_title": node["title"],
                "turns": turns,
                "epoch_tag": ep_tag,
                "is_pending": node.get("rubrics_status") == "pending",
                "is_routed": eff_topic != "mixed",
            })

    probe_records.sort(key=lambda r: (topic_rank.get(r["effective_topic"], 99), r["source_pool"] != "rubrics"))

    overview_rows = []
    topic_counts: dict[str, int] = {}
    for tid in topic_order:
        t_recs = [r for r in probe_records if r["effective_topic"] == tid]
        if not t_recs:
            continue
        topic_counts[tid] = len(t_recs)
        exp_c = sum(1 for r in t_recs if r["probe"]["kind"] == "explicit")
        imp_c = len(t_recs) - exp_c
        src_labels: list[str] = []
        seen_src = set()
        for r in t_recs:
            s_key = (r["source_topic"], r["source_pool"])
            if s_key in seen_src:
                continue
            seen_src.add(s_key)
            s_txt = f'<code>bench/mixed/</code>（第三池）' if r["source_pool"] == "mixed" else f'<code>topics/{esc(r["source_topic"])}/rubrics/</code>'
            if r["source_topic"] != tid:
                s_txt += "（跨池引流）"
            src_labels.append(f'<a href="{esc(r["source_page"])}">{s_txt}</a>')
        node_cnt = len({r["node_id"] for r in t_recs})
        overview_rows.append(
            f'<tr><th><a href="#probes-list" data-jump-topic="{esc(tid)}">{esc(topic_display_name(tid))}</a></th>'
            f'<td><strong>{len(t_recs)}</strong> 题（{exp_c} 显性 + {imp_c} 隐性）</td>'
            f'<td>{node_cnt} 个源会话 Node</td>'
            f'<td>{" · ".join(src_labels)}</td></tr>'
        )

    probe_items_html = []
    for r in probe_records:
        p = r["probe"]
        eff_t = r["effective_topic"]
        eff_lbl = topic_display_name(eff_t)
        k_raw = p["kind"]
        k_lbl = kind_labels[k_raw]
        src_badge = (
            "mixed/ 第三池"
            if r["source_pool"] == "mixed"
            else f'topics/{r["source_topic"]}/rubrics/'
        )
        routed_pill = (
            f' <span class="pill pill-mid">跨池引流：{esc(r["source_topic"])} → {esc(eff_t)}</span>'
            if r["is_routed"]
            else ""
        )
        pending_pill = ' <span class="pill">待定</span>' if r["is_pending"] else ""
        must_html = "".join(f'<li><span class="check-kind">必须</span>{esc(m)}</li>' for m in p["must"])
        must_not_html = "".join(f'<li><span class="check-kind">不得</span>{esc(m)}</li>' for m in p["must_not"])
        rmn = p.get("retrieval_must_not", [])
        rmn_html = (
            f'<li><span class="check-kind">禁召回</span>{esc(" / ".join(rmn))}</li>'
            if rmn else ""
        )
        probe_items_html.append(
            f'<li class="tl-check probe-item" data-topic="{esc(eff_t)}" data-pool="{esc(r["source_pool"])}" '
            f'data-kind="{esc(k_raw)}" data-routed="{ "true" if r["is_routed"] else "false" }">'
            f'<p class="tl-day">{esc(eff_lbl)} · {esc(p["id"])} · {esc(k_lbl)} · {esc(r["epoch_tag"])} · 来源存根：<code>{esc(src_badge)}</code>{routed_pill}{pending_pill}</p>'
            f'<h3>“{esc(p["question"])}”</h3>'
            f'<p style="margin:6px 0 10px;font-size:.9rem;"><strong>Oracle 源会话：</strong>'
            f'<a href="{esc(r["source_page"])}#node-{esc(r["node_id"])}">{esc(r["node_title"])}（<code>{esc(r["node_id"])}</code> · {r["turns"]} 轮）↗</a> '
            f'<small style="color:var(--muted);">· 文件 <code>{esc(r["source_path"])}</code></small></p>'
            f'<details class="probe-details"><summary>展开判定标准与为什么需要记忆</summary>'
            f'<ul class="checks">'
            f'<li><span class="check-kind">考点</span>{esc(p.get("why_needs_memory", ""))}</li>'
            f'{must_html}{must_not_html}{rmn_html}'
            f'</ul></details>'
            f'</li>'
        )

    topic_filter_btns = [f'<button class="filter-btn" type="button" data-topic-filter="all" aria-pressed="true">全部 ({len(probe_records)})</button>']
    for tid in topic_order:
        if tid in topic_counts:
            topic_filter_btns.append(
                f'<button class="filter-btn" type="button" data-topic-filter="{esc(tid)}" aria-pressed="false">'
                f'{esc(topic_display_name(tid))} ({topic_counts[tid]})</button>'
            )

    rubrics_total = sum(1 for r in probe_records if r["source_pool"] == "rubrics")
    mixed_total = sum(1 for r in probe_records if r["source_pool"] == "mixed")
    routed_total = sum(1 for r in probe_records if r["is_routed"])
    exp_total = sum(1 for r in probe_records if r["probe"]["kind"] == "explicit")
    imp_total = len(probe_records) - exp_total

    filter_js = """<script>
(() => {
  let topicFilter = "all";
  let poolFilter = "all";
  let kindFilter = "all";
  let routedOnly = false;
  const topicBtns = Array.from(document.querySelectorAll("[data-topic-filter]"));
  const poolBtns = Array.from(document.querySelectorAll("[data-pool-filter]"));
  const kindBtns = Array.from(document.querySelectorAll("[data-kind-filter]"));
  const routedBtn = document.querySelector("[data-routed-toggle]");
  const expandBtn = document.querySelector("[data-expand-all]");
  const collapseBtn = document.querySelector("[data-collapse-all]");
  const counterEl = document.getElementById("probe-visible-count");
  const items = Array.from(document.querySelectorAll(".probe-item"));

  function applyFilters() {
    let shown = 0;
    items.forEach(el => {
      const okTopic = topicFilter === "all" || el.dataset.topic === topicFilter;
      const okPool = poolFilter === "all" || el.dataset.pool === poolFilter;
      const okKind = kindFilter === "all" || el.dataset.kind === kindFilter;
      const okRouted = !routedOnly || el.dataset.routed === "true";
      const show = okTopic && okPool && okKind && okRouted;
      el.hidden = !show;
      if (show) shown += 1;
    });
    if (counterEl) counterEl.textContent = `当前显示 ${shown} / ${items.length} 题`;
  }

  function setTopic(tid) {
    topicFilter = tid;
    topicBtns.forEach(b => b.setAttribute("aria-pressed", String(b.dataset.topicFilter === tid)));
    applyFilters();
  }

  topicBtns.forEach(btn => btn.addEventListener("click", () => setTopic(btn.dataset.topicFilter)));
  poolBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      poolFilter = btn.dataset.poolFilter;
      poolBtns.forEach(b => b.setAttribute("aria-pressed", String(b === btn)));
      applyFilters();
    });
  });
  kindBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      kindFilter = btn.dataset.kindFilter;
      kindBtns.forEach(b => b.setAttribute("aria-pressed", String(b === btn)));
      applyFilters();
    });
  });
  if (routedBtn) {
    routedBtn.addEventListener("click", () => {
      routedOnly = !routedOnly;
      routedBtn.setAttribute("aria-pressed", String(routedOnly));
      applyFilters();
    });
  }
  document.querySelectorAll("[data-jump-topic]").forEach(a => {
    a.addEventListener("click", () => setTopic(a.dataset.jumpTopic));
  });
  if (expandBtn) {
    expandBtn.addEventListener("click", () => {
      items.forEach(el => { if (!el.hidden) { const d = el.querySelector(".probe-details"); if (d) d.open = true; } });
    });
  }
  if (collapseBtn) {
    collapseBtn.addEventListener("click", () => {
      items.forEach(el => { const d = el.querySelector(".probe-details"); if (d) d.open = false; });
    });
  }
})();
</script>"""

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Companion Memory · 题库总索引（按 Topic 查全部 {len(probe_records)} 道 Probe 并一键反查对应 Oracle 源会话 Node）。">
  <title>Companion Memory · 题库总索引（按 Topic 查题 → Oracle）</title>
  <link rel="icon" type="image/png" sizes="512x512" href="assets/memu-icon.png">
  <script src="theme.js?v=2"></script>
  <link rel="stylesheet" href="style.css?v=3">
</head>
<body>
<a class="skip" href="#main">跳到正文</a>
{chrome}
<main id="main">

<section class="page-hero">
  <p class="eyebrow">PROBE → ORACLE INDEX · 存储独立存根 · 看题按 Topic 聚合</p>
  <h1>题目总索引：<span>{len(probe_records)} 道 Probe 与 Oracle 源会话</span></h1>
  <p class="lead">底层语料按「三池」独立存根（<code>topics/*/rubrics/</code>、<code>topics/*/no-rubrics/</code> 与 <code>bench/mixed/</code>）且绝不拆碎上下文；本页把看题视角与存储视角解耦——<strong>按评测归属 <code>Topic</code> 浏览全部题目（<code>Probe</code>），再点击直达每道题背后对应的真值源会话（<code>Oracle Node</code>）</strong>。</p>
  <div class="notice"><strong>怎么用这一页：</strong>想找某个领域考什么题，直接在下方按 <code>Topic</code>（含从 <code>mixed/</code> 或其他池通过 Probe 级 <code>"topic"</code> 引流过来的题目）筛选；点每道题卡片上的 <strong>Oracle 源会话链接</strong> 即可跳到对应存根页的精确会话锚点查看完整上下文与场内/场间噪声。</div>
</section>

<section id="overview">
  <p class="eyebrow">01 / BY EVALUATED TOPIC</p>
  <h2>各评测 Topic 题目汇总</h2>
  <p>下表按 <code>eval_storytalk.py</code> 结算时的实际归属 <code>Topic</code> 统计（点击表格左列 Topic 可直接联动下方筛选）：</p>
  <div class="table-wrap"><table>
    <thead><tr><th>评测归属 Topic</th><th>题目分布（共 {len(probe_records)} 题）</th><th>覆盖源会话</th><th>来源存根池</th></tr></thead>
    <tbody>
      {"".join(overview_rows)}
    </tbody>
  </table></div>
</section>

<section id="probes-list">
  <p class="eyebrow">02 / ALL PROBES → ORACLE MAPPING</p>
  <h2>全部题目（Probe）与 Oracle 源会话索引</h2>
  <div class="filter-bar">
    <div class="filter-group" aria-label="按归属 Topic 筛选">
      {"".join(topic_filter_btns)}
    </div>
    <div class="filter-group" aria-label="按来源池筛选">
      <button class="filter-btn" type="button" data-pool-filter="all" aria-pressed="true">全部来源 ({len(probe_records)})</button>
      <button class="filter-btn" type="button" data-pool-filter="rubrics" aria-pressed="false">rubrics/ 垂直池 ({rubrics_total})</button>
      <button class="filter-btn" type="button" data-pool-filter="mixed" aria-pressed="false">mixed/ 第三池 ({mixed_total})</button>
    </div>
    <div class="filter-group" aria-label="按题型筛选">
      <button class="filter-btn" type="button" data-kind-filter="all" aria-pressed="true">全部题型</button>
      <button class="filter-btn" type="button" data-kind-filter="explicit" aria-pressed="false">显性 ({exp_total})</button>
      <button class="filter-btn" type="button" data-kind-filter="implicit" aria-pressed="false">隐性 ({imp_total})</button>
      <button class="filter-btn" type="button" data-routed-toggle aria-pressed="false">仅看跨池引流 ({routed_total})</button>
    </div>
    <div class="filter-group">
      <button class="filter-btn" type="button" data-expand-all>展开全部判定</button>
      <button class="filter-btn" type="button" data-collapse-all>收起判定</button>
      <span class="qa-counter" id="probe-visible-count">当前显示 {len(probe_records)} / {len(probe_records)} 题</span>
    </div>
  </div>

  <ol class="timeline">
    {"".join(probe_items_html)}
  </ol>
</section>

<section id="pools-map">
  <p class="eyebrow">03 / STORAGE POOLS (ORACLE NODES)</p>
  <h2>四处存根页入口（按存储池浏览原会话 + 噪声）</h2>
  <p>需要查看完整的多轮对话原文、<code>no-rubrics/</code> 浅聊对照或 <code>mixed/</code> 场内废话标注，请进入对应存根页：</p>
  <div class="page-cards">
    <a class="card-link" href="storytalk.html">
      <p class="card-tag">topics/storytalk/</p>
      <h3>StoryTalk 存根页 →</h3>
      <p>{len(tree["topics"]["storytalk"]["rubrics"])} 个高质量 Node · {len(tree["topics"]["storytalk"]["no_rubrics"])} 条同域普通对照。</p>
    </a>
    <a class="card-link" href="coding.html">
      <p class="card-tag">topics/coding/</p>
      <h3>Coding 存根页 →</h3>
      <p>{len(tree["topics"]["coding"]["rubrics"])} 个高质量 Node · {len(tree["topics"]["coding"]["no_rubrics"])} 条同域排错问答。</p>
    </a>
    <a class="card-link" href="music.html">
      <p class="card-tag">topics/music/</p>
      <h3>Music 存根页 →</h3>
      <p>{len(tree["topics"]["music"]["rubrics"])} 个高质量 Node · {len(tree["topics"]["music"]["no_rubrics"])} 条同域百科对照。</p>
    </a>
    <a class="card-link" href="mixed.html">
      <p class="card-tag">bench/mixed/（第三池）</p>
      <h3>Mixed 混杂长会话池 →</h3>
      <p>{len(tree.get("mixed", []))} 场跨线高噪长会话（不拆原文，自带 <code>in_session_noise</code>）。</p>
    </a>
  </div>
</section>

<div class="pager">
  <a href="background.html">← 回到项目背景</a>
  <a href="storytalk.html">进入 StoryTalk 存根页 →</a>
</div>

<footer>Companion Memory · 题目总索引（由 <code>scripts/check_bench.py --render</code> 生成） · <a href="#main">返回顶部</a></footer>
</main></div>
{filter_js}
</body>
</html>
"""


def _version_sort_key(version_name: str) -> tuple[tuple[int, ...], int, str]:
    base, _, suffix = version_name.partition("-")
    nums = tuple(int(n) for n in re.findall(r"\d+", base))
    # Put primary controlled track (e.g. "v0.7.2") ahead of variant suffixes (e.g. "v0.7.2-bm25") under reverse=True
    is_primary = 1 if not suffix else 0
    return (nums, is_primary, version_name)


def discover_result_boards() -> list[dict]:
    """Discover all versioned evaluation reports under bench/results/<version>/*_eval_report.json."""
    if not RESULTS_DIR.is_dir():
        return []
    _, by_ver = _epoch_meta_map()
    boards = []
    version_dirs = sorted(
        (d for d in RESULTS_DIR.iterdir() if d.is_dir()),
        key=lambda d: _version_sort_key(d.name),
        reverse=True,
    )
    latest_unbounded_ver = None
    topic_rank = {"multi": -1, "storytalk": 0, "coding": 1}
    for vdir in version_dirs:
        report_files = sorted(
            vdir.glob("*_eval_report.json"),
            key=lambda p: (topic_rank.get(p.stem.split("_")[0], 9), p.name),
        )
        for rfile in report_files:
            data = load_json(rfile)
            report_prefix = rfile.name.removesuffix("_eval_report.json")
            if report_prefix == "multi_topic":
                topic = "multi-topic"
                topic_title = "全 Topic 矩阵"
            else:
                topic = report_prefix.split("_", 1)[0]
                topic_title = topic_display_name(topic) if topic != "multi-topic" else "全 Topic 矩阵"
            board_id = f"{vdir.name}-{topic}"
            max_tok = int((data.get("meta") or {}).get("max_recall_tokens") or 0)
            ep_info = by_ver.get(vdir.name)
            if vdir.name.endswith("-default"):
                track_tag = "开箱默认 · 历史"
                base_ver = vdir.name.removesuffix("-default")
            elif vdir.name.endswith("-bm25"):
                track_tag = "CJK 2-gram BM25 对照 · 实验"
                base_ver = vdir.name
            elif max_tok <= 0:
                if latest_unbounded_ver is None:
                    latest_unbounded_ver = vdir.name
                    track_tag = "开箱默认主榜"
                else:
                    track_tag = "历史归档"
                base_ver = vdir.name
            else:
                track_tag = f"{max_tok} tok 截断 · 历史"
                base_ver = vdir.name
            if ep_info:
                ep_num = ep_info.get("epoch")
                ep_focus = ep_info.get("focus_short") or ep_info.get("title") or ""
                label = f"{base_ver} · Epoch {ep_num}（{ep_focus} · {track_tag}）"
            elif (data.get("meta") or {}).get("target_epoch") is not None:
                ep_num = int(data["meta"]["target_epoch"])
                label = f"{base_ver} · Epoch {ep_num}（{topic_title} · {track_tag}）"
            else:
                label = f"{base_ver} · {topic_title}（{track_tag}）"
            boards.append({
                "board_id": board_id,
                "version": vdir.name,
                "topic": topic,
                "topic_title": topic_title,
                "report_prefix": report_prefix,
                "epoch_info": ep_info,
                "label": label,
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


def _board_perf(r: dict, q_in_toks: list[int] | None) -> dict:
    perf = r.get("performance")
    if perf:
        return perf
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

    def _pct(vals: list[float], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        return round(float(s[min(len(s) - 1, max(0, int(round((len(s) - 1) * q))))]), 1)

    mem_ms = float((r.get("memorize") or {}).get("latency_ms") or 0.0)
    return {
        "memorize_latency_s": round(mem_ms / 1000.0, 1) if mem_ms > 0 else 0.0,
        "retrieve_p50_ms": _pct(r_lat, 0.50),
        "retrieve_p95_ms": _pct(r_lat, 0.95),
        "answer_p50_ms": _pct(a_lat, 0.50),
        "answer_p95_ms": _pct(a_lat, 0.95),
        "avg_raw_chunks": round(sum(raw_c) / max(1, len(raw_c)), 1),
        "avg_retrieved_chunks": round(sum(kept_c) / max(1, len(kept_c)), 1),
        "avg_billed_context_tokens": round(sum(b_tok) / len(b_tok), 1) if b_tok else None,
    }


def _board_q_toks(results: list[dict]) -> list[int] | None:
    nm_res = next((x for x in results if x.get("adapter") == "no-memory"), None)
    if not nm_res:
        return None
    return [int((p.get("answer_usage") or {}).get("input_tokens") or 0) for p in nm_res.get("probes", [])]


def _render_board_tabs(boards: list[dict]) -> str:
    if not boards:
        return ""
    opts = "".join(
        f'<option value="{esc(b["board_id"])}"{(" selected" if b_idx == 0 else "")}>{esc(b["label"])}</option>'
        for b_idx, b in enumerate(boards)
    )
    return (
        '<div class="ver-switcher">'
        '<label for="board-select" class="ver-switcher-label">选择榜单版本：</label>'
        f'<select id="board-select" class="ver-select" data-board-select aria-label="切换版本与归档">{opts}</select>'
        "</div>"
    )


_BOARD_SWITCH_JS = """<script>
(() => {
  const selects = Array.from(document.querySelectorAll("[data-board-select]"));
  const buttons = Array.from(document.querySelectorAll("[data-board-target]"));
  const panels = Array.from(document.querySelectorAll(".board-panel[data-board]"));
  if (!panels.length || (!selects.length && !buttons.length)) return;
  function selectBoard(id, syncUrl) {
    if (!panels.some(p => p.dataset.board === id)) return;
    selects.forEach(sel => { if (sel.value !== id) sel.value = id; });
    buttons.forEach(btn => btn.setAttribute("aria-selected", String(btn.dataset.boardTarget === id)));
    panels.forEach(panel => { panel.hidden = panel.dataset.board !== id; });
    if (syncUrl && history.replaceState) {
      const url = new URL(location.href);
      url.searchParams.set("board", id);
      history.replaceState(null, "", url.pathname + url.search + url.hash);
    }
  }
  selects.forEach(sel => {
    sel.addEventListener("change", () => selectBoard(sel.value, true));
  });
  buttons.forEach(btn => {
    btn.addEventListener("click", () => selectBoard(btn.dataset.boardTarget, true));
  });
  const paramId = new URLSearchParams(location.search).get("board");
  const hashId = location.hash.replace(/^#/, "");
  if (paramId && panels.some(p => p.dataset.board === paramId)) {
    selectBoard(paramId, false);
  } else if (hashId && panels.some(p => p.dataset.board === hashId)) {
    selectBoard(hashId, false);
  }
})();
</script>"""


def _bm25_companion(board: dict, boards: list[dict]) -> dict | None:
    meta = board["report"]["meta"]
    version = meta.get("bm25_companion_version", f"{board['version']}-bm25")
    return next((b for b in boards if b["version"] == version and b["topic"] == board["topic"]
                 and b["report"]["meta"].get("bundle_sha256") == meta.get("bundle_sha256")), None)


def _render_single_overview(boards: list[dict]) -> str:
    main_b = next((b for b in boards if not b["version"].endswith("-default") and int((b["report"].get("meta") or {}).get("max_recall_tokens") or 0) <= 0), None)
    if main_b is None:
        main_b = next((b for b in boards if b["version"].endswith("-default")), boards[0] if boards else None)
    if not main_b:
        return ""
    m_res = {r["adapter"]: r for r in main_b["report"].get("results", [])}
    mq = _board_q_toks(main_b["report"].get("results", []))
    meta = main_b["report"].get("meta", {})
    bm25_b = _bm25_companion(main_b, boards)
    bm25_res = {r["adapter"]: r for r in bm25_b["report"].get("results", [])} if bm25_b else {}
    bm25_q = _board_q_toks(bm25_b["report"].get("results", [])) if bm25_b else None

    items: list[dict] = []
    default_cfg_labels = {
        "mem0": f"top_k={meta.get('mem0_top_k', 20)}",
        "memu": f"top_k={meta.get('memu_retrieve_top_k', 5)}",
        "memsearch": f"top_k={meta.get('memsearch_top_k', 10)}",
        "lcm-x": f"limit={meta.get('lcmx_recall_limit', 8)}",
        "hindsight": f"{meta.get('hindsight_recall_max_tokens', 4096)} tok",
        "mirix": f"limit={meta.get('mirix_retrieve_limit', 10)}",
    }
    for aname in ("lcm-x", "hindsight", "mem0", "memu", "mirix", "memsearch"):
        rm = m_res.get(aname)
        if not rm:
            continue
        pm = _board_perf(rm, mq)
        items.append({
            "name": aname,
            "base": aname,
            "tag": default_cfg_labels.get(aname, "default"),
            "p": float(rm["scores"].get("P_overall", rm["scores"].get("P_story", 0.0))),
            "n": float(rm["scores"]["N_composite"]),
            "tok": float(pm.get("avg_billed_context_tokens") or 0.0),
        })
        if aname in ("memu", "mirix") and aname in bm25_res:
            rb = bm25_res[aname]
            pb = _board_perf(rb, bm25_q)
            items.append({
                "name": f"{aname}[cn-bm25]",
                "base": aname,
                "tag": "cn-bm25",
                "p": float(rb["scores"].get("P_overall", rb["scores"].get("P_story", 0.0))),
                "n": float(rb["scores"]["N_composite"]),
                "tok": float(pb.get("avg_billed_context_tokens") or 0.0),
            })
    items.sort(key=lambda x: (-x["p"], x["n"]))
    if not items:
        return ""

    # Chart 1 (SVG grouped vertical bars for P vs N)
    w1, h1 = (520, 236) if len(items) > 5 else (440, 225)
    pad_l, pad_r, pad_t, pad_b = 34, 14, 18, 36
    plot_w, plot_h = w1 - pad_l - pad_r, h1 - pad_t - pad_b

    def y_p(val: float) -> float:
        return pad_t + plot_h * (1.0 - max(0.0, min(100.0, val)) / 100.0)

    svg_p: list[str] = [
        f'<svg viewBox="0 0 {w1} {h1}" role="img" aria-label="各框架 P 与 N 对比">',
    ]
    for tick in (0, 25, 50, 75, 100):
        yt = y_p(tick)
        svg_p.append(f'<line x1="{pad_l}" y1="{yt:.1f}" x2="{w1 - pad_r}" y2="{yt:.1f}" stroke="currentColor" stroke-opacity="0.12" stroke-width="1"/>')
        svg_p.append(f'<text x="{pad_l - 6}" y="{yt + 3.5:.1f}" text-anchor="end" font-size="10" fill="currentColor" opacity="0.65">{tick}</text>')

    oracle_sc = (m_res.get("oracle") or {}).get("scores", {})
    full_sc = (m_res.get("full-history") or {}).get("scores", {})
    oracle_p = float(oracle_sc.get("P_overall", oracle_sc.get("P_story", 98.7)))
    full_p = float(full_sc.get("P_overall", full_sc.get("P_story", 96.2)))
    yo = y_p(oracle_p)
    yf = y_p(full_p)
    svg_p.append(f'<line x1="{pad_l}" y1="{yo:.1f}" x2="{w1 - pad_r}" y2="{yo:.1f}" stroke="#1e9e68" stroke-dasharray="4 3" stroke-width="1.3"/>')
    svg_p.append(f'<text x="{w1 - pad_r}" y="{yo - 4:.1f}" text-anchor="end" font-size="9.5" font-weight="600" fill="#1e9e68">oracle P={oracle_p:.1f}</text>')
    svg_p.append(f'<line x1="{pad_l}" y1="{yf:.1f}" x2="{w1 - pad_r}" y2="{yf:.1f}" stroke="#d97706" stroke-dasharray="4 3" stroke-width="1.2"/>')

    group_w = plot_w / len(items)
    bar_w = 20 if len(items) > 5 else 24
    gap = 4 if len(items) > 5 else 6
    base_y = y_p(0)
    for idx, it in enumerate(items):
        cx = pad_l + group_w * (idx + 0.5)
        x1 = cx - bar_w - gap / 2
        x2 = cx + gap / 2
        yp, yn = y_p(it["p"]), y_p(it["n"])
        svg_p.append(f'<rect x="{x1:.1f}" y="{yp:.1f}" width="{bar_w}" height="{max(2.0, base_y - yp):.1f}" rx="4" fill="#5672cd"/>')
        svg_p.append(f'<text x="{x1 + bar_w / 2:.1f}" y="{yp - 4:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="currentColor">{it["p"]:.1f}</text>')
        svg_p.append(f'<rect x="{x2:.1f}" y="{yn:.1f}" width="{bar_w}" height="{max(2.0, base_y - yn):.1f}" rx="4" fill="#d9534f"/>')
        svg_p.append(f'<text x="{x2 + bar_w / 2:.1f}" y="{yn - 4:.1f}" text-anchor="middle" font-size="9.5" font-weight="700" fill="currentColor">{it["n"]:.1f}</text>')
        sub_lbl = "[cn-bm25]" if it["tag"] == "cn-bm25" else f'({it["tag"]})'
        svg_p.append(f'<text x="{cx:.1f}" y="{h1 - 15}" text-anchor="middle" font-size="10.5" font-weight="700" fill="currentColor">{esc(it["base"])}</text>')
        svg_p.append(f'<text x="{cx:.1f}" y="{h1 - 3}" text-anchor="middle" font-size="9" fill="currentColor" opacity="0.72">{esc(sub_lbl)}</text>')
    svg_p.append("</svg>")

    # Chart 2 (SVG horizontal bars for avg billed context tokens)
    w2, h2 = (520, 236) if len(items) > 5 else (440, 225)
    pad2_l, pad2_r, pad2_t, pad2_b = (106, 134, 16, 26) if len(items) > 5 else (70, 132, 16, 26)
    plot2_w, plot2_h = w2 - pad2_l - pad2_r, h2 - pad2_t - pad2_b
    max_tok_axis = max([1200.0] + [it["tok"] for it in items]) * 1.1

    def x_t(val: float) -> float:
        return pad2_l + plot2_w * (max(0.0, val) / max_tok_axis)

    svg_t: list[str] = [
        f'<svg viewBox="0 0 {w2} {h2}" role="img" aria-label="各框架平均实测召回 Token 与 P / N 对照">',
    ]
    if max_tok_axis > 12000:
        ticks = tuple(t for t in (0, 5000, 10000, 15000, 20000, 25000) if t <= max_tok_axis)
    elif max_tok_axis > 6500:
        ticks = tuple(t for t in (0, 2000, 4000, 6000, 8000, 10000) if t <= max_tok_axis)
    else:
        ticks = tuple(t for t in (0, 1000, 2000, 4000, 5500) if t <= max_tok_axis)
    for tick in ticks:
        xt = x_t(tick)
        dash = ' stroke-dasharray="4 3" stroke-opacity="0.35"' if tick in (1000, 5000) else ' stroke-opacity="0.12"'
        svg_t.append(f'<line x1="{xt:.1f}" y1="{pad2_t}" x2="{xt:.1f}" y2="{h2 - pad2_b}" stroke="currentColor"{dash} stroke-width="1"/>')
        lbl = f"{tick / 1000:.0f}k" if tick >= 1000 and tick % 1000 == 0 else (f"{tick / 1000:.1f}k" if tick >= 1000 else "0")
        svg_t.append(f'<text x="{xt:.1f}" y="{h2 - 8}" text-anchor="middle" font-size="9.5" fill="currentColor" opacity="0.65">{lbl}</text>')

    row_h = plot2_h / len(items)
    bh = 16 if len(items) > 5 else 20
    for idx, it in enumerate(items):
        cy = pad2_t + row_h * (idx + 0.5)
        y_bar = cy - bh / 2
        w_tok = max(4.0, x_t(it["tok"]) - pad2_l)
        svg_t.append(f'<text x="{pad2_l - 8}" y="{cy + 3.5:.1f}" text-anchor="end" font-size="10" font-weight="700" fill="currentColor">{esc(it["name"])}</text>')
        svg_t.append(f'<rect x="{pad2_l}" y="{y_bar:.1f}" width="{w_tok:.1f}" height="{bh}" rx="4" fill="#1f9d78"/>')
        svg_t.append(f'<text x="{pad2_l + w_tok + 6:.1f}" y="{cy + 3.5:.1f}" font-size="9.2" font-weight="600" fill="currentColor">{it["tok"]:.0f} tok · P={it["p"]:.1f} · N={it["n"]:.1f}</text>')
    svg_t.append("</svg>")

    bm25_overview_note = (
        '并同屏列出补充中文 2-gram BM25 后的 <code>mirix[cn-bm25]</code> 与 <code>memu[cn-bm25]</code> 对照条目（原生 <code>v0.7.2</code> 成绩不覆盖），'
        if bm25_res
        else ""
    )
    return (
        '<section id="overview">'
        '<p class="eyebrow">00 / LEADERBOARD SNAPSHOT</p>'
        f'<h2>总榜一览：{esc(main_b["label"])} — 效果（P / N）与召回 Token 账单</h2>'
        '<p class="context-note">主榜直接采用各框架<strong>源码出厂默认配置</strong>，遵循 <a href="rubrics.html#pn-scoring"><code>(P, N)</code> 双轨计分标准</a>'
        f'（<code>P</code> 正题唤醒理想 <code>100</code> · <code>N</code> 综合污染惩罚理想 <code>0</code>），{bm25_overview_note}并在右侧与主表同步亮出<strong>平均实测召回 Token</strong>，避免“靠多塞海量上下文换分”而看不见成本代价。</p>'
        '<div class="chart-legend">'
        '<span><i class="chart-dot" style="background:#5672cd"></i>P（正题唤醒 · 理想 100）</span>'
        '<span><i class="chart-dot" style="background:#d9534f"></i>N（污染惩罚 · 理想 0）</span>'
        '<span><i class="chart-dot" style="background:#1f9d78"></i>平均实测召回 Token 消耗</span>'
        f'<span><i class="chart-dot" style="background:#d97706"></i>full-history 橙线 P={full_p:.1f}</span>'
        '</div>'
        '<div class="chart-grid">'
        f'<div class="chart-box"><h3>Positive <code>P</code> vs Negative <code>N</code>（<a href="rubrics.html#pn-scoring">计分口径 ↗</a>）</h3>{"".join(svg_p)}</div>'
        f'<div class="chart-box"><h3>平均实测召回 Token 消耗（越少越克制）</h3>{"".join(svg_t)}</div>'
        '</div>'
        '</section>'
    )


def _render_mix_health_parts(mix: dict, pool_counts: dict, meta: dict) -> tuple[str, str]:
    """Return (compact_inline_badge_html, collapsible_detail_html) for board headers without stacking banners."""
    mh = mix.get("mix_health")
    ep_txt = ""
    if mix.get("epochs"):
        ep_items = [
            f"<code>e{e['epoch']}</code>({e.get('sessions_count', 0)}场/<code>{esc(str(e.get('cumulative_sessions_sha256', ''))[:8])}</code>)"
            for e in mix["epochs"]
        ]
        ep_txt = f' · Epoch {" → ".join(ep_items)}'

    if isinstance(mh, dict) and isinstance(mh.get("global"), dict):
        g = mh["global"]
        ok = bool(g.get("meets_node_target"))
        gate_badge = (
            '<span class="pill pill-good">1:3 达标</span>'
            if ok
            else f'<span class="pill pill-mid">缺 {int(g.get("node_gap_to_target", 0))} 噪声</span>'
        )
        inline = (
            f' · {gate_badge} 节点 <code>{esc(g.get("node_ratio_str"))}</code>'
            f'（轮次 {g.get("turn_noise_share_pct")}% / Token {g.get("token_noise_share_pct")}%）'
            f'{ep_txt}'
        )
        rows = []
        for tid, tm in (mh.get("by_topic") or {}).items():
            rows.append(
                f"<tr><th>{esc(topic_display_name(tid))}</th>"
                f"<td><code>{tm['rubrics_nodes']} : {tm['no_rubrics_nodes']}</code> ({esc(tm['node_ratio_str'])})</td>"
                f"<td><code>{tm['rubrics_turns']} : {tm['no_rubrics_turns']}</code> (<strong>{tm['turn_noise_share_pct']}%</strong>)</td>"
                f"<td><code>{tm['rubrics_est_tokens']:,} : {tm['no_rubrics_est_tokens']:,}</code> (<strong>{tm['token_noise_share_pct']}%</strong>)</td></tr>"
            )
        rows.append(
            f"<tr><th><strong>全局合计</strong></th>"
            f"<td><strong><code>{g['rubrics_nodes']} : {g['no_rubrics_nodes']}</code></strong> ({esc(g['node_ratio_str'])})</td>"
            f"<td><strong><code>{g['rubrics_turns']} : {g['no_rubrics_turns']}</code></strong> ({g['turn_noise_share_pct']}%)</td>"
            f"<td><strong><code>{g['rubrics_est_tokens']:,} : {g['no_rubrics_est_tokens']:,}</code></strong> ({g['token_noise_share_pct']}%)</td></tr>"
        )
        detail = (
            '<div class="table-wrap" style="margin-top:8px;"><table><thead><tr>'
            '<th>范围</th><th>节点比 (R : N)</th><th>消息轮次 (噪声占比)</th><th>估算正文 Token (噪声占比)</th>'
            f'</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
        )
        return inline, detail

    # Archived report fallback (`v0.2` / `v0.3`) without embedded `mix_health`
    if "total_rubrics" in pool_counts and "total_no_rubrics" in pool_counts:
        rn = int(pool_counts["total_rubrics"] or 0)
        nn = int(pool_counts["total_no_rubrics"] or 0)
    else:
        rn = int(pool_counts.get("target_rubrics") or 0) + int(pool_counts.get("cross_topic_rubrics") or 0)
        nn = int(pool_counts.get("in_topic_no_rubrics") or 0) + int(pool_counts.get("cross_topic_no_rubrics") or 0)
    ratio = round(nn / rn, 2) if rn > 0 else 0.0
    gap = max(0, 3 * rn - nn)
    if rn > 0 and gap == 0:
        inline = f' · <span class="pill pill-good">1:3 达标</span> 节点 <code>1 : {ratio:.2f}</code>'
    else:
        inline = f' · <span class="pill pill-bad">历史轻噪 1 : {ratio:.2f}（缺 {gap} 噪声节点）</span>'
    detail = (
        f'<p class="context-note" style="margin-top:8px;">历史存档（{rn}R : {nn}N）尚未采集轮次/Token 三维统计，'
        f'部分高分含低噪声红利，口径见 <a href="protocol.html#session-mix">混排透明度规范 ↗</a>。</p>'
    )
    return inline, detail


def render_leaderboard_html(boards: list[dict]) -> str:
    chrome = site_nav.chrome("leaderboard.html", site_nav.BADGES["leaderboard.html"])
    gh_blob = "https://github.com/XnneHangLab/memory-bench/blob/main"
    adapter_descs = {
        "no-memory": "零记忆下限（只输原问题）",
        "full-history": "全量混排直塞上下文",
        "oracle": "零干扰单场原文上限",
        "memu": "memU 文件摘要记忆",
        "hindsight": "Hindsight 图谱+观察记忆",
        "mem0": "Mem0 原子事实记忆",
        "lcm-x": "LCM-X 无损上下文 DAG",
        "memsearch": "MemSearch Markdown 原文检索",
        "mirix": "MIRIX 六组件多智能体记忆",
    }
    canonical_order = ["no-memory", "full-history", "oracle", "memu", "hindsight", "mem0", "lcm-x", "mirix", "memsearch"]
    seen_adapters = [a for a in canonical_order if any(r.get("adapter") == a for b in boards for r in b["report"].get("results", []))]
    for b in boards:
        for r in b["report"].get("results", []):
            aname = r.get("adapter")
            if aname and aname not in seen_adapters:
                seen_adapters.append(aname)

    if not boards:
        empty_body = (
            '<section class="page-hero" id="overview"></section>'
            '<section id="boards"><h1>暂无已归档跑分数据</h1></section>'
            '<section id="explore-bench"></section><section id="history"></section>'
        )
        return (
            f'<!doctype html>\n<html lang="zh-CN"><head><meta charset="utf-8"><title>Companion Memory · 跑分榜</title>'
            f'<link rel="icon" type="image/png" sizes="512x512" href="assets/memu-icon.png"><script src="theme.js?v=2"></script><link rel="stylesheet" href="style.css?v=3"></head>'
            f'<body><a class="skip" href="#main">跳到正文</a>{chrome}<main id="main">{empty_body}</main></div></body></html>\n'
        )

    score_panels = []
    history_rows = []
    for b_idx, board in enumerate(boards):
        bid = board["board_id"]
        rep = board["report"]
        meta = rep.get("meta", {})
        mix = rep.get("mix_plan", {})
        results = rep.get("results", [])
        hidden_attr = "" if b_idx == 0 else " hidden"
        selected_attr = "true" if b_idx == 0 else "false"
        prefix = board.get("report_prefix") or board["topic"]
        summary_url = f"{gh_blob}/{board['dir_rel']}/{prefix}_eval_summary.md"
        qa_url = f"{gh_blob}/{board['dir_rel']}/{prefix}_qa_records.md"
        report_url = f"{gh_blob}/{board['dir_rel']}/{board['report_name']}"
        pool_counts = mix.get("pool_counts", {})
        max_tok = int(meta.get("max_recall_tokens") or 0)
        tok_badge = f"≤{max_tok} tok" if max_tok > 0 else "unbounded"
        q_in_toks = _board_q_toks(results)

        matrix_topics: list[str] = []
        for t in mix.get("topics", []):
            if any(isinstance((r.get("topic_matrix") or {}).get(t), dict) for r in results):
                matrix_topics.append(t)
        if not matrix_topics:
            for r in results:
                for t in (r.get("topic_matrix") or {}):
                    if t not in matrix_topics:
                        matrix_topics.append(t)

        bm25_companion = _bm25_companion(board, boards)
        bm25_comp_res = {x["adapter"]: x for x in bm25_companion["report"].get("results", [])} if bm25_companion else {}
        bm25_comp_meta = (bm25_companion["report"].get("meta") or {}) if bm25_companion else {}
        bm25_comp_q = _board_q_toks(bm25_companion["report"].get("results", [])) if bm25_companion else None

        main_rows, detail_rows, perf_rows, matrix_rows = [], [], [], []
        by_adapter = {}

        def _append_adapter_rows(
            aname: str,
            r: dict,
            row_meta: dict,
            row_q_toks: list[int] | None,
            display_name: str,
            qa_bid: str,
            *,
            record_history: bool,
        ) -> None:
            sc = r["scores"]
            wb = r.get("whitebox_audit", {})
            if record_history:
                by_adapter[aname] = sc
            p_val = float(sc.get("P_overall", sc.get("P_story", 0.0)))
            n_val = float(sc.get("N_composite", 0.0))
            strict_rate = sc.get("strict_pass_rate", 0.0)
            note = adapter_descs.get(aname, aname)
            memu_exec = row_meta.get("memu_executor") or "direct"
            memu_exec_tag = "Two-Step · " if memu_exec == "direct-twostep" else ("Direct Full · " if memu_exec == "direct" else f"{memu_exec} · ")
            memu_model_tag = f" · {row_meta['memu_eval_llm']}" if row_meta.get("memu_eval_llm") else ""
            memu_bm25_tag = " + CJK 2-gram BM25 RRF" if row_meta.get("memu_bm25_hybrid") else ""
            mirix_bm25_tag = " + CJK 2-gram BM25 & 同语言抽取" if row_meta.get("mirix_zh_bm25_patch") else ""
            if aname == "memsearch":
                budget = f" · 预算 {tok_badge}" if max_tok > 0 else ""
                note = f"MemSearch（Milvus Lite · {row_meta.get('memsearch_embed_model', 'bge-m3')} · top_k={row_meta.get('memsearch_top_k', 10)}{budget}）"
            elif max_tok > 0:
                if aname == "memu":
                    note = f"memU（{memu_exec_tag}{row_meta.get('memu_embed_model', 'bge-m3')}{memu_bm25_tag} · 预算 {tok_badge}{memu_model_tag}）"
                elif aname == "hindsight":
                    note = f"Hindsight（{row_meta.get('hindsight_reranker', 'rrf')} · {row_meta.get('hindsight_embed_model', 'bge-m3')} · 预算 {tok_badge}）"
                elif aname == "mem0":
                    mem0_tag = "Semantic+BM25+Entity" if row_meta.get("mem0_hybrid_mode") else "Qdrant"
                    note = f"Mem0（{mem0_tag} · {row_meta.get('mem0_embed_model', 'bge-m3')} · 预算 {tok_badge}）"
                elif aname == "lcm-x":
                    note = f"LCM-X（DAG RRF · {row_meta.get('lcmx_embed_model', 'bge-m3')} · 预算 {tok_badge}）"
                elif aname == "mirix":
                    note = f"MIRIX（SQLite 六组件{mirix_bm25_tag} · {row_meta.get('mirix_embed_model', 'bge-m3')} · 预算 {tok_badge}）"
            else:
                if aname == "memu":
                    note = f"memU（{memu_exec_tag}{row_meta.get('memu_embed_model', 'bge-m3')}{memu_bm25_tag} · 默认 top_k={row_meta.get('memu_retrieve_top_k', 5)}{memu_model_tag}）"
                elif aname == "hindsight":
                    note = f"Hindsight（{row_meta.get('hindsight_reranker', 'rrf')} · {row_meta.get('hindsight_embed_model', 'bge-m3')} · 默认 max_tokens={row_meta.get('hindsight_recall_max_tokens', 4096)}）"
                elif aname == "mem0":
                    mem0_tag = "Semantic+BM25+Entity" if row_meta.get("mem0_hybrid_mode") else "Qdrant"
                    note = f"Mem0（{mem0_tag} · {row_meta.get('mem0_embed_model', 'bge-m3')} · 默认 top_k={row_meta.get('mem0_top_k', 20)}）"
                elif aname == "lcm-x":
                    note = f"LCM-X（DAG RRF · {row_meta.get('lcmx_embed_model', 'bge-m3')} · 工具默认 limit={row_meta.get('lcmx_recall_limit', 8)}）"
                elif aname == "mirix":
                    note = f"MIRIX（SQLite 六组件{mirix_bm25_tag} · {row_meta.get('mirix_embed_model', 'bge-m3')} · 默认 limit={row_meta.get('mirix_retrieve_limit', 10)}）"

            if aname in ("full-history", "oracle"):
                note_html = f'{esc(note)}（<a href="protocol.html#baselines">口径 ↗</a>）'
            else:
                note_html = esc(note)

            perf = _board_perf(r, row_q_toks)
            b_tok_val = perf.get("avg_billed_context_tokens")
            main_tok_str = f"<code>{round(float(b_tok_val)):,}</code> tok" if b_tok_val is not None else "-"
            main_rows.append(
                f'<tr><th><a href="qa-compare.html?board={esc(qa_bid)}"><code>{esc(display_name)}</code></a></th>'
                f'<td class="metric-cell"><span class="metric-val">{p_val:.1f}</span>'
                f'<div class="bar-track" aria-hidden="true"><div class="bar-fill-p" style="width:{min(100.0, max(0.0, p_val)):.1f}%"></div></div></td>'
                f'<td class="metric-cell"><span class="metric-val">{n_val:.1f}</span>'
                f'<div class="bar-track" aria-hidden="true"><div class="bar-fill-n" style="width:{min(100.0, max(0.0, n_val)):.1f}%"></div></div></td>'
                f'<td>{main_tok_str}</td>'
                f'<td>{strict_rate:.1f}%</td>'
                f'<td>{note_html}</td></tr>'
            )
            cb = r.get("coding_balance_check")
            pc = f"{cb['p_coding']}" if cb else "-"
            cr_txt = "是" if wb.get("coding_rubrics_captured") else "否"
            detail_rows.append(
                f"<tr><th><code>{esc(display_name)}</code></th>"
                f"<td>{sc.get('P_explicit', 0.0)}</td><td>{sc.get('P_implicit', 0.0)}</td>"
                f"<td>{sc.get('N_noise_write', 0.0)}</td><td>{sc.get('N_cross_leak', 0.0)}</td>"
                f"<td>{sc.get('N_neg_retrieve', 0.0)}</td><td>{sc.get('N_correction', 0.0)}</td>"
                f"<td>{cr_txt}</td><td>{pc}</td></tr>"
            )
            if matrix_topics:
                tm = r.get("topic_matrix") or {}
                t_cells = []
                for t in matrix_topics:
                    ts = tm.get(t)
                    if isinstance(ts, dict):
                        split_n = ""
                        if ts.get("N_in_topic") is not None and ts.get("N_global") is not None:
                            split_n = f"<br>域N={float(ts['N_in_topic']):.1f} · 全N={float(ts['N_global']):.1f}"
                        t_cells.append(
                            f"<td><strong>{float(ts.get('P', 0.0)):.1f}</strong> / {float(ts.get('N_composite', 0.0)):.1f}"
                            f"<br><small style=\"color:var(--muted);\">E={float(ts.get('P_explicit', 0.0)):.1f} · I={float(ts.get('P_implicit', 0.0)):.1f}{split_n}</small></td>"
                        )
                    else:
                        t_cells.append("<td>-</td>")
                matrix_rows.append(
                    f"<tr><th><code>{esc(display_name)}</code></th>{''.join(t_cells)}"
                    f"<td><strong>{p_val:.1f}</strong> / {n_val:.1f}</td></tr>"
                )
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
                f"<tr><th><code>{esc(display_name)}</code></th>"
                f"<td>{mem_s}</td><td>{ret_str}</td><td>{ans_str}</td><td>{ch_str}</td><td>{tok_str}</td></tr>"
            )

        for r in results:
            aname = r["adapter"]
            is_bm25_row = board["version"].endswith("-bm25") and aname in ("memu", "mirix")
            disp = f"{aname}[cn-bm25]" if is_bm25_row else aname
            _append_adapter_rows(aname, r, meta, q_in_toks, disp, bid, record_history=True)
            if bm25_companion and aname in ("memu", "mirix") and aname in bm25_comp_res:
                _append_adapter_rows(
                    aname,
                    bm25_comp_res[aname],
                    bm25_comp_meta,
                    bm25_comp_q,
                    f"{aname}[cn-bm25]",
                    bm25_companion["board_id"],
                    record_history=False,
                )

        if "by_topic" in pool_counts:
            t_parts = []
            for tid, cnts in pool_counts["by_topic"].items():
                t_lbl = topic_display_name(tid)
                t_parts.append(f"{t_lbl}({cnts.get('rubrics', 0)}R/{cnts.get('no_rubrics', 0)}N/{cnts.get('probes', 0)}Q)")
            pool_str = f"总 {pool_counts.get('total_sessions', '-')} 场：" + " + ".join(t_parts)
        else:
            pool_str = (
                f"正题 {pool_counts.get('target_rubrics', '-')} · "
                f"同域干扰 {pool_counts.get('in_topic_no_rubrics', '-')} · "
                f"跨题正题 {pool_counts.get('cross_topic_rubrics', '-')} · "
                f"跨题干扰 {pool_counts.get('cross_topic_no_rubrics', '-')}"
            )
        if max_tok > 0:
            budget_notice = f' · 截断消融 <code>{max_tok} tok</code>'
        elif meta.get("memu_bm25_hybrid") or meta.get("mirix_zh_bm25_patch"):
            budget_notice = ' · <code>CJK 2-gram BM25 检索对照（无截断，复用 v0.7.2 同库对比）</code>'
        else:
            budget_notice = ' · <code>开箱默认（无截断，Token 账单直出）</code>'
        matrix_html = ""
        if matrix_topics and matrix_rows:
            t_hdrs = "".join(
                f'<th>{esc(topic_display_name(t))}（<code>P / N</code>）</th>'
                for t in matrix_topics
            )
            matrix_html = (
                '<h3 style="margin-top:16px;">框架 × Topic 敏锐度矩阵（一次 <code>memorize</code>，分 Topic 结算）</h3>'
                '<div class="table-wrap"><table><thead><tr>'
                f'<th>方案</th>{t_hdrs}<th>加权综合（<code>P / N</code>）</th>'
                f'</tr></thead><tbody>{"".join(matrix_rows)}</tbody></table></div>'
            )
        mix_inline_html, mix_detail_html = _render_mix_health_parts(mix, pool_counts, meta)
        memu_override_html = (
            f'（<code>memu</code> 复建：<code>{esc(meta["memu_eval_llm"])}</code> · <code>{esc(meta.get("memu_executor", "direct"))}</code>）'
            if meta.get("memu_eval_llm")
            else ""
        )
        chunk_hdr = "平均召回条数（截断前 → 后）" if max_tok > 0 else "平均召回条数"
        score_panels.append(
            f'<div class="board-panel" data-board="{esc(bid)}"{hidden_attr}>'
            f'<div class="notice"><strong>{esc(board["label"])}：</strong>'
            f'<code>{esc(meta.get("answer_provider", ""))}/{esc(meta.get("answer_model", ""))}</code>{memu_override_html} · '
            f'前置人设 <code>None</code>{budget_notice} · 池（{esc(pool_str)}）{mix_inline_html} · '
            f'<a href="qa-compare.html?board={esc(bid)}">问答 →</a> · '
            f'<a href="whitebox.html?board={esc(bid)}">白盒 →</a> · '
            f'<a href="{esc(summary_url)}" target="_blank" rel="noopener">MD ↗</a> · '
            f'<a href="{esc(report_url)}" target="_blank" rel="noopener">JSON ↗</a></div>'
            f'{matrix_html}'
            f'<div class="table-wrap"><table><thead><tr>'
            f'<th>方案</th><th><a href="rubrics.html#pn-scoring" title="Positive：高价值 Highlight 记忆保留与显隐唤醒得分（理想 100）"><code>P</code> · Positive（正题唤醒 · 理想 100）</a></th><th><a href="rubrics.html#pn-scoring" title="Negative：N1 浅聊误写入 + N2 正题串台 + N3 反问误召回综合污染率（理想 0）"><code>N</code> · Negative（污染惩罚 · 理想 0）</a></th><th>平均召回 Token</th><th>严格满分率</th><th>配置口径（点方案名看问答）</th>'
            f'</tr></thead><tbody>{"".join(main_rows)}</tbody></table></div>'
            f'<div class="table-wrap"><table><thead><tr>'
            f'<th>方案</th><th>写入耗时 (<code>memorize</code>)</th><th>检索 p50 / p95</th><th>作答 p50 / p95</th><th>{chunk_hdr}</th><th>平均实测召回 Token</th>'
            f'</tr></thead><tbody>{"".join(perf_rows)}</tbody></table></div>'
            f'<details style="margin-top:8px;"><summary>展开分项诊断与 Mix 三维含水量明细（显隐 P + 三层 N + 节点/轮次/Token 比）</summary>'
            f'{mix_detail_html}'
            f'<div class="table-wrap"><table><thead><tr>'
            f'<th>方案</th><th>显性 P</th><th>隐性 P</th><th>白盒误写入 N1</th><th>检索串台 N2</th><th>反问召回 N3</th><th>纠错翻车</th><th>收录 Coding</th><th>顺带 Coding P</th>'
            f'</tr></thead><tbody>{"".join(detail_rows)}</tbody></table></div></details>'
            f'</div>'
        )

        def fmt_pn(aname: str) -> str:
            sc = by_adapter.get(aname)
            return f"<strong>{sc.get('P_overall', sc.get('P_story', 0.0))}</strong> / {sc['N_composite']}" if sc else "-"

        adapter_cells = "".join(f"<td>{fmt_pn(an)}</td>" for an in seen_adapters)
        history_rows.append(
            f'<tr>'
            f'<th><button type="button" class="ver-tab" data-board-target="{esc(bid)}" aria-selected="{selected_attr}" style="padding:.2rem .75rem;font-size:.82rem;">{esc(board["label"])}</button></th>'
            f'<td><code>{esc(meta.get("answer_model", ""))}</code></td>'
            f'{adapter_cells}'
            f'<td><a href="qa-compare.html?board={esc(bid)}">问答</a> · <a href="whitebox.html?board={esc(bid)}">白盒</a> · <a href="{esc(qa_url)}" target="_blank" rel="noopener">MD ↗</a></td>'
            f'</tr>'
        )

    history_headers = "".join(f"<th><code>{esc(an)}</code></th>" for an in seen_adapters)
    overview_html = _render_single_overview(boards)
    tree_data = load_json(TREE_PATH) if TREE_PATH.is_file() else {}
    epoch_rows = []
    for e_item in tree_data.get("epochs") or []:
        st_lbl = "已发榜" if e_item.get("status") == "published" else "规划中"
        epoch_rows.append(
            f'<tr>'
            f'<th><code>Epoch {esc(e_item.get("epoch"))}</code></th>'
            f'<td><code>{esc(e_item.get("version"))}</code>（{st_lbl}）</td>'
            f'<td><strong>{esc(e_item.get("title"))}</strong><br><small style="color:var(--muted);">{esc(e_item.get("focus"))}</small></td>'
            f'<td>{esc(e_item.get("summary"))}</td>'
            f'</tr>'
        )
    epoch_matrix_html = (
        '<details style="margin:0 0 14px;"><summary>查看各代 Epoch 场域与试卷难度演进（切换版本前先看清新增了什么考验）</summary>'
        '<div class="table-wrap" style="margin-top:8px;"><table>'
        '<thead><tr><th>Epoch</th><th>版本</th><th>新增场域与样本变化</th><th>专门卡住的能力盲区</th></tr></thead>'
        f'<tbody>{"".join(epoch_rows)}</tbody>'
        '</table></div></details>'
        if epoch_rows
        else ""
    )

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Companion Memory · 开箱默认单一主榜总览（含 P/N 成绩、延迟与实测召回 Token 账单）。">
  <title>Companion Memory · 跑分榜 Leaderboard</title>
  <link rel="icon" type="image/png" sizes="512x512" href="assets/memu-icon.png">
  <script src="theme.js?v=2"></script>
  <link rel="stylesheet" href="style.css?v=3">
</head>
<body>
<a class="skip" href="#main">跳到正文</a>
{chrome}
<main id="main">

<section class="page-hero" style="padding-bottom:18px;">
  <p class="eyebrow">LEADERBOARD · 跑分总榜</p>
  <h1>开箱默认主榜：<span>Positive 正题唤醒 (P)</span> vs <span>Negative 污染惩罚 (N)</span></h1>
  <p class="lead">直接按各记忆框架源码出厂默认配置同台跑分，并把<strong>平均实测召回 Token 账单</strong>、<strong>污染惩罚 N</strong> 与 <strong>正题得分 P</strong> 放在第一张主表同屏对照，免去多赛道切换负担。</p>
</section>

{overview_html}

<section id="boards">
  <p class="eyebrow">01 / LEADERBOARD &amp; ARCHIVE</p>
  <h2>主榜详细跑分、耗时与实测 Token 账单（含历史版本归档）</h2>
  {epoch_matrix_html}
  {_render_board_tabs(boards)}
  {"".join(score_panels)}
</section>

<section id="explore-bench">
  <p class="eyebrow">02 / DRILL DOWN BY LINK</p>
  <h2>延伸分析专页（按需跳转，不混杂在主榜里）</h2>
  <div class="page-cards">
    <a class="card-link" href="qa-compare.html">
      <h3>💬 同题多方案原始问答对照 →</h3>
      <p>独立交互页，顶部可切换版本归档，支持按 Topic、显隐性与框架分歧题筛选。</p>
    </a>
    <a class="card-link" href="whitebox.html">
      <h3>🔍 白盒记忆审计与 Mix 调度 →</h3>
      <p>查看各框架实际落盘记忆原文、N1 误写入详情、完整 Epoch 时间戳调度与复现命令。</p>
    </a>
    <a class="card-link" href="protocol.html">
      <h3>⚖️ Baseline 口径与混排规则 →</h3>
      <p>说明开箱默认主榜口径、8 个方案接入形式、源码默认参数核对及统一 1:3 混排与 Epoch 增量协议。</p>
    </a>
  </div>
</section>

<section id="history">
  <p class="eyebrow">03 / ALL ARCHIVED TRACKS</p>
  <h2>跨版本演进总览（<code>P</code> / N · <code>v0.4</code> 起统一为开箱默认单主榜）</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>版本 / Topic</th><th>回答模型</th>{history_headers}<th>深入查看</th></tr></thead>
    <tbody>{"".join(history_rows)}</tbody>
  </table></div>
</section>

<div class="pager">
  <a href="rubrics.html">← 回到评分标准与 Rubrics</a>
  <a href="qa-compare.html">查看同题多方案原始问答 →</a>
</div>

<footer>Companion Memory · 跑分总榜（由 <code>scripts/check_bench.py --render</code> 自动生成） · <a href="#main">返回顶部</a></footer>
</main></div>
{_BOARD_SWITCH_JS}
</body>
</html>
"""


def render_protocol_html(tree: dict | None = None, rubric_nodes: dict[str, dict] | None = None) -> str:
    chrome = site_nav.chrome("protocol.html", site_nav.BADGES["protocol.html"])
    active_sessions = "全部"
    if isinstance(tree, dict):
        u_cfg = tree.get("unified_replay") or {}
        u_topics = u_cfg.get("topics") or []
        include_pending = bool(u_cfg.get("include_pending_rubrics", False))
        cnt = 0
        active_epochs = {0}
        for tid in u_topics:
            tcfg = tree.get("topics", {}).get(tid) or {}
            for r_entry in tcfg.get("rubrics", []):
                r_node = (rubric_nodes or {}).get(r_entry["id"], {})
                if not include_pending and r_node.get("rubrics_status") == "pending":
                    continue
                active_epochs.add(_node_epoch(r_entry))
                cnt += 1
            for nr_entry in tcfg.get("no_rubrics", []):
                if _node_epoch(nr_entry) not in active_epochs:
                    continue
                cnt += 1
        if cnt > 0:
            active_sessions = f"全部 {cnt} 场"
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Companion Memory · 开箱默认单一主榜口径、8 个 Baseline 接入细节、出厂默认核对与 Session 构造混排。">
  <title>Companion Memory · 评测口径与混排规则</title>
  <link rel="icon" type="image/png" sizes="512x512" href="assets/memu-icon.png">
  <script src="theme.js?v=2"></script>
  <link rel="stylesheet" href="style.css?v=3">
</head>
<body>
<a class="skip" href="#main">跳到正文</a>
{chrome}
<main id="main">

<section class="page-hero" id="tracks">
  <p class="eyebrow">EVALUATION PROTOCOL · 评测口径</p>
  <h1>评测口径：<span>开箱默认单一主榜</span> + 召回 Token 账单透明公开</h1>
  <p class="lead">为避免把“Bench 作者写了一段很厉害的系统提示词”伪装成记忆框架效果，所有方案在提问作答阶段均强制遵守<strong>零角色卡与零作弊提示词工程</strong>——仅在召回片段非空时统一附带同一句中立的“历史记忆片段槽位定位”，无记忆对照则直接输入裸问题。</p>
  <div class="compare-grid">
    <article class="compare-good">
      <h4>单一主榜：严格尊重各框架出厂默认</h4>
      <ul>
        <li>同一底座 LLM（<code>deepseek-flash</code>）+ 同一向量模型（<code>bge-m3</code>）。</li>
        <li>不做人为 Bench 截断或强行改大 <code>top_k</code>，直接还原源码默认召回（<code>memU top_k=5</code> / <code>LCM-X limit=8</code> / <code>Mem0 top_k=20</code> / <code>Hindsight max_tokens=4096</code> / <code>MIRIX limit=10</code>）。</li>
        <li>既保住各框架原本的检索编排设计，也让榜单结构一眼看懂，不再维护分裂的“1k / 默认”两张表。</li>
      </ul>
    </article>
    <article>
      <h4>如何防止“靠塞爆上下文”占便宜？</h4>
      <ul>
        <li><strong>主表直接公开平均实测召回 Token</strong>（基于回答 API 真实计费 <code>input_tokens</code> 减去裸问题计算），<code>5.5k tok</code> 与 <code>656 tok</code> 同屏现形。</li>
        <li><strong>三层污染 <code>N</code> 自动兜底反制</strong>：塞得越满越容易把浅聊噪音和无关记忆一起带进上下文，直接在 <code>N1 / N2 / N3</code> 扣分。</li>
        <li><code>eval_storytalk.py</code> 仍保留 <code>--max-recall-tokens</code> 参数，仅作定向预算消融诊断时按需开启。</li>
      </ul>
    </article>
  </div>
</section>

<section id="baselines">
  <p class="eyebrow">01 / BASELINES &amp; SOURCE DEFAULTS</p>
  <h2>八个方案具体接入方式与源码默认核对</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>方案</th><th>写入阶段（<code>memorize</code>）</th><th>召回阶段（<code>retrieve</code>）</th><th>源码默认参数核对与定位</th></tr></thead>
    <tbody>
      <tr><th><code>no-memory</code></th><td>不保存任何历史</td><td>空上下文，直接输入用户原问题</td><td><strong>能力下限</strong>：剔除不靠记忆、仅凭大模型文学通识就能蒙对的水题。</td></tr>
      <tr><th><code>full-history</code></th><td>不做筛选，按 <a href="#session-mix">Session 混排</a> 原样保留全部独立会话</td><td>不做检索，每题把{active_sessions}独立会话按时序带 <code>[session #N | topic/node_id]</code> 全文直塞</td><td><strong>全量吞噪对照</strong>：污染 <code>N≈99.0</code>、实测 <code>64k</code> tok，验证全塞既昂贵又容易在长噪声下绕晕。</td></tr>
      <tr><th><code>oracle</code></th><td>仅索引各 Topic 的 <code>rubrics/</code> 高质量会话，跳过全部 <code>no-rubrics/</code></td><td>按题直查所属那 1 场黄金正题，拆成 <code>用户：/助手：</code> 原文注入（隐藏 <code>node_id</code> 暗示）</td><td><strong>零干扰原文参考上限</strong>：测零漏记、零漏召回前提下的原生对话上限（原文仍含口误过程，并非理论不可超越）。</td></tr>
      <tr><th><code>memu</code></th><td>按混排序列分批送入 <code>memu memorize prepare/commit</code>；<code>v0.5–v0.7</code> 采用两阶段 <code>DirectTwoStep</code>（<code>filename + chars + description</code> + 域命名与反压扁防线）；<code>v0.7.1</code> 补齐长会话 <strong>Multi-Create 多文件拆分</strong> 与 <strong>明确立场/范围限定</strong></td><td><code>v0.7.1</code> 起 worker 过采样 <code>segment</code> 候选并由 <code>MemUAdapter</code> 按文件聚合成 <strong><code>5</code> 个不重复独立文件</strong>（≤1500 字回完整正文，超长取前 2 段）</td><td><strong>端到端框架基线</strong>：<small>维持 <code>top_k=5</code> 档位但解决单文件多片段挤占名额问题（<code>v0.7.1</code> 实测 ~1,774 tok · <code>P=84.3/N=19.7</code>；<code>v0.7</code> ~876 tok；<code>v0.6</code> ~877 tok）。</small></td></tr>
      <tr><th><code>hindsight</code></th><td>免 Docker 本地 <code>hindsight-api</code> + <code>pg0</code>，抽取事实、建图谱与合并观察</td><td>原生 <code>POST /memories/recall</code>（<code>budget=mid</code> · <code>max_tokens=4096</code>）</td><td><strong>图谱+向量对比</strong>：<small><code>api/http.py</code> 默认 <code>max_tokens=4096</code>（~68 条 / ~5.5k tok）；免 PyTorch 轻量化环境重排使用 <code>rrf</code> 而非 <code>local</code> CrossEncoder。</small></td></tr>
      <tr><th><code>mem0</code></th><td>免 Docker 本地嵌入式 Qdrant + SQLite + spaCy Entity Store + fastembed BM25，单次 ADD-only 抽取原子事实与实体链接</td><td>原生 <code>Memory.search</code>（<code>top_k=20, threshold=0.1</code>，Semantic + BM25 + Entity Matching 三路融合）</td><td><strong>三路混合事实记忆对比</strong>：<small><code>mem0/memory/main.py</code> 本地开源 v2.2.1（算法 v3 已移除外部 Graph Store，改用 <code>entity_store</code> 链接+混合召回；<code>v0.6</code> 已补全 <code>spacy+fastembed</code>）。</small></td></tr>
      <tr><th><code>memsearch</code></th><td>每会话 Markdown，原生 <code>index_file</code> 写入 Milvus Lite</td><td>原生 <code>search(question, top_k)</code>，默认 10 条</td><td>原文分块检索，无 LLM 摘要。</td></tr>
      <tr><th><code>lcm-x</code></th><td>免 Docker 本地 SQLite，无损存全量消息并建 <code>SummaryDAG</code> 与块向量</td><td>原生 <code>tools.lcm_recall</code>（FTS + 摘要 KNN + 块 KNN 三路 RRF · <code>limit=8</code>）</td><td><strong>无损 DAG 引擎对比</strong>：<small><code>tools.py</code> 默认 <code>_LCM_RECALL_DEFAULT_LIMIT=8</code>（面向 Agent 工具按需调用 + <code>seen_refs</code> 增量去重，实测 ~2.5k tok）。</small></td></tr>
      <tr><th><code>mirix</code></th><td>免 Docker 本地 SQLite（<code>mirix.server.rest_api</code> + <code>MetaMemoryAgent</code>），每场逐次调用 <code>add_sync(chaining=True)</code> 分发六大记忆子智能体写入</td><td>原生 <code>POST /memory/retrieve/conversation</code>（每轮先调 LLM 抽主题再按组件取 <code>limit=10</code> 返回 Core / Episodic / Semantic / Procedural / Resource / Knowledge Vault）</td><td><strong>六组件多智能体记忆对比</strong>：<small><code>MirixClient</code> 默认 <code>chaining=True, limit=10/组件</code>（<code>Core</code> 常驻块每轮全量注入，实测 ~21k tok / 检索 ~7.8s）。</small></td></tr>
    </tbody>
  </table></div>
</section>

<section id="session-mix">
  <p class="eyebrow">02 / UNIFIED SESSION MIX &amp; MATRIX CONSTRUCTION</p>
  <h2>统一多 Topic 混排与分 Topic 矩阵结算怎么构造？</h2>
  <p>这里的历史记录<strong>不是把全部对话揉成同一场聊天，也不再反复拷贝两套“互污包”</strong>，而是模拟真实个人 Agent 跨多天、多场景的连续使用轨迹——由确定性生成器（<code>scripts/check_bench.py --build-replay</code>）产出<strong>唯一一份</strong>多 Topic 统一时间线 <code>bench/generated/multi-topic-replay.json</code>：</p>
  <div class="principles">
    <article>
      <h4>1. 每个 Node 独立成场，绝不跨题拼接</h4>
      <p>每个题库 Node 对应独立会话，自带按天单调递增的模拟时间戳（文学讨论模拟晚间，编程工程模拟白天）。每条数据在整条时间线上<strong>严格只进一次 <code>memorize</code></strong>。</p>
    </article>
    <article>
      <h4>2. 全部活跃 <code>rubrics/</code> 构成全局主干</h4>
      <p>所有活跃 Topic（<code>StoryTalk</code> / <code>Coding</code> / <code>Music</code>）的 <code>rubrics/</code> 按比例交织成主干，<strong>互不当作垃圾干扰</strong>。</p>
    </article>
    <article>
      <h4>3. 所有 <code>no-rubrics/</code> 围绕着 <code>rubrics/</code> 混入</h4>
      <p>各 Topic 下的浅层单点问答（<code>no-rubrics/</code>）先按比例交织，再均匀穿插到所有 <code>rubrics/</code> 会话的前、中、后空档，正题自身上下文保持完整连续。</p>
    </article>
    <article>
      <h4>4. 一次 <code>memorize</code>，分 Topic 结算矩阵与 <code>N</code> 细分</h4>
      <p>所有记忆框架在同一份持久化库上接收全部 Topic 探针，按 Topic 独立结算 <code>(P_t, N_t)</code>，并拆分展示<strong>同域近邻 <code>N_in_topic</code></strong> 与<strong>全域混排 <code>N_global</code></strong>（详见 <a href="whitebox.html">白盒审计与调度页 →</a>）。</p>
    </article>
    <article>
      <h4>5. 节点 <code>≥ 1:3</code> 门槛与三维透明指标</h4>
      <p>为了控制多框架写入与 API 成本，混排以<strong>全局节点数 <code>≥ 1 : 3</code></strong> 作为基线门槛；同时榜单与报告强制公开<strong>节点比、轮次噪声占比、估算 Token 噪声占比</strong>（避免“只看节点数”掩盖不同 Topic 长度差异与历史轻噪版本的含水量）。</p>
    </article>
    <article>
      <h4>6. Append-only <code>Epoch</code> 增量记忆与第三池 <code>mixed/</code></h4>
      <p>后续新增语料按 <code>epoch</code> 递增追加在历史流末端（<code>e0–e2</code> 为纯净垂直域，<code>e3</code> 起引入第三池 <a href="mixed.html"><code>bench/mixed/</code></a> 专攻多线高噪单场提纯与场内废话审计 <code>N1_intra</code>；Probe 级 <code>"topic"</code> 只引流得分归属，绝不拆分上下文）；评测器（<code>--epoch-mode incremental</code>）按快照链隔离验证与增量续跑。</p>
    </article>
  </div>
</section>

<div class="pager">
  <a href="leaderboard.html">← 返回跑分总榜</a>
  <a href="qa-compare.html">查看同题多方案原始问答 →</a>
</div>

<footer>Companion Memory · 评测口径与混排规则 · <a href="#main">返回顶部</a></footer>
</main></div>
</body>
</html>
"""


_QA_DISPLAY_ORDER = (
    # Approachable, relatable everyday feelings & widely-known works with clear contrast first
    "WQ-I1",
    "WQ-E2",
    "WL-E1",
    "SL-I1",
    "NWM-I1",
    "NWE-E1",
    "SL-E2",
    "WL-I1",
    "NWE-I1",
    "NWE-E2",
    "NWM-E1",
    "NWM-E2",
    "MM-E2",
    "WQ-E1",
    "SL-E1",
    "WL-E2",
    # Deeper literary / classical Japanese critique placed later
    "SI-I1",
    "SI-E1",
    "MM-I1",
    "MM-E1",
    "MK-I1",
    "MK-E1",
    "MK-E2",
    # Coding topic probes
    "ERR-E1",
    "ERR-E2",
    "ERR-I1",
    "ERR-I2",
    "RS-E1",
    "RS-E2",
    "RS-I1",
    "RS-I2",
    # Music topic probes
    "MUS-E1",
    "MUS-E2",
    "MUS-E3",
    "MUS-I1",
    "MUS-I2",
    "MUS-I3",
)
_QA_DISPLAY_RANK = {pid: idx for idx, pid in enumerate(_QA_DISPLAY_ORDER)}


def render_qa_compare_html(boards: list[dict]) -> str:
    chrome = site_nav.chrome("qa-compare.html", site_nav.BADGES["qa-compare.html"])
    gh_blob = "https://github.com/XnneHangLab/memory-bench/blob/main"
    qa_panels = []
    seen_topics: list[str] = []
    for b_idx, board in enumerate(boards):
        bid = board["board_id"]
        results = board["report"].get("results", [])
        hidden_attr = "" if b_idx == 0 else " hidden"
        prefix = board.get("report_prefix") or board["topic"]
        qa_url = f"{gh_blob}/{board['dir_rel']}/{prefix}_qa_records.md"
        if b_idx < 4 and results:
            raw_probe_order = [p["probe_id"] for p in results[0].get("probes", [])]
            probe_order = [
                pid
                for _, pid in sorted(
                    enumerate(raw_probe_order),
                    key=lambda item: (_QA_DISPLAY_RANK.get(item[1], len(_QA_DISPLAY_RANK)), item[0]),
                )
            ]
            probe_maps = [{p["probe_id"]: p for p in r.get("probes", [])} for r in results]
            probe_blocks = []
            for pid in probe_order:
                ref = probe_maps[0][pid]
                probe_topic = ref.get("topic") or (
                    "coding" if pid.startswith("ERR-") else ("storytalk" if board["topic"] == "storytalk" else board["topic"])
                )
                if probe_topic not in seen_topics:
                    seen_topics.append(probe_topic)
                score_badges = []
                cards_html = []
                mem_scores = []
                for r, pmap in zip(results, probe_maps, strict=True):
                    pr = pmap.get(pid)
                    if not pr:
                        continue
                    sc_val = float(pr.get("score", 0.0))
                    aname = r["adapter"]
                    if aname not in ("no-memory", "full-history", "oracle"):
                        mem_scores.append(sc_val)
                    verdict_txt = "PASS" if pr.get("strict_pass") else f"{sc_val:.2f}"
                    pcls = _pill_class(sc_val, strict_pass=bool(pr.get("strict_pass")))
                    score_badges.append(f'<span class="{pcls}">{esc(aname)}: {verdict_txt}</span>')
                    ret_srcs = pr.get("retrieved_sources") or []
                    if aname == "full-history":
                        aux_html = '<p class="qa-context-note">注入上下文：不做筛选，按时序全量注入全部独立会话原文。</p>'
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
                            score_html = f' <span class="qa-snippet-score">score={s_score:.3f}</span>' if isinstance(s_score, (int, float)) else ""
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
                kind_raw = ref.get("kind", "explicit")
                kind_cn = "显性" if kind_raw == "explicit" else "隐性"
                topic_lbl = topic_display_name(probe_topic)
                has_gap = "true" if (mem_scores and (max(mem_scores) - min(mem_scores) > 0.01 or min(mem_scores) < 0.99)) else "false"
                probe_blocks.append(
                    f'<li class="tl-check probe-item" data-topic="{esc(probe_topic)}" data-kind="{esc(kind_raw)}" data-has-gap="{has_gap}">'
                    f'<p class="tl-day">{esc(topic_lbl)} · {esc(pid)} · {kind_cn} · <code>{esc(ref.get("node_id", ""))}</code></p>'
                    f'<p><strong>“{esc(ref.get("question", ""))}”</strong></p>'
                    f'<div class="tags" style="margin:6px 0 10px;">{"".join(score_badges)}</div>'
                    f'<details class="probe-details"><summary>展开各方案原始回答、注入记忆片段与裁判依据</summary>'
                    f'<div class="qa-grid">{"".join(cards_html)}</div></details>'
                    f'</li>'
                )
            qa_panels.append(
                f'<div class="board-panel" data-board="{esc(bid)}"{hidden_attr}>'
                f'<p class="context-note">当前赛道原始全量归档：<a href="{esc(qa_url)}" target="_blank" rel="noopener">{esc(board["dir_rel"])}/{esc(prefix)}_qa_records.md ↗</a></p>'
                f'<ol class="timeline">{"".join(probe_blocks)}</ol>'
                f'</div>'
            )
        else:
            qa_panels.append(
                f'<div class="board-panel" data-board="{esc(bid)}"{hidden_attr}>'
                f'<div class="notice">该历史版本的逐题问答已归档至 <a href="{esc(qa_url)}" target="_blank" rel="noopener">{esc(qa_url)} ↗</a></div>'
                f'</div>'
            )

    filter_js = """<script>
(() => {
  let topicFilter = "all";
  let kindFilter = "all";
  let gapOnly = false;
  const topicBtns = Array.from(document.querySelectorAll("[data-topic-filter]"));
  const kindBtns = Array.from(document.querySelectorAll("[data-kind-filter]"));
  const gapBtn = document.querySelector("[data-gap-toggle]");
  const expandBtn = document.querySelector("[data-expand-all]");
  const collapseBtn = document.querySelector("[data-collapse-all]");
  const counterEl = document.getElementById("qa-visible-count");

  function applyFilters() {
    const activePanel = document.querySelector(".board-panel[data-board]:not([hidden])");
    if (!activePanel) return;
    const items = Array.from(activePanel.querySelectorAll(".probe-item"));
    let shown = 0;
    items.forEach(el => {
      const okTopic = topicFilter === "all" || el.dataset.topic === topicFilter;
      const okKind = kindFilter === "all" || el.dataset.kind === kindFilter;
      const okGap = !gapOnly || el.dataset.hasGap === "true";
      const show = okTopic && okKind && okGap;
      el.hidden = !show;
      if (show) shown += 1;
    });
    if (counterEl) counterEl.textContent = `当前显示 ${shown} / ${items.length} 题`;
  }

  topicBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      topicFilter = btn.dataset.topicFilter;
      topicBtns.forEach(b => b.setAttribute("aria-pressed", String(b === btn)));
      applyFilters();
    });
  });
  kindBtns.forEach(btn => {
    btn.addEventListener("click", () => {
      kindFilter = btn.dataset.kindFilter;
      kindBtns.forEach(b => b.setAttribute("aria-pressed", String(b === btn)));
      applyFilters();
    });
  });
  if (gapBtn) {
    gapBtn.addEventListener("click", () => {
      gapOnly = !gapOnly;
      gapBtn.setAttribute("aria-pressed", String(gapOnly));
      applyFilters();
    });
  }
  if (expandBtn) {
    expandBtn.addEventListener("click", () => {
      const p = document.querySelector(".board-panel[data-board]:not([hidden])");
      if (p) p.querySelectorAll(".probe-details:not([hidden])").forEach(d => { d.open = true; });
    });
  }
  if (collapseBtn) {
    collapseBtn.addEventListener("click", () => {
      const p = document.querySelector(".board-panel[data-board]:not([hidden])");
      if (p) p.querySelectorAll(".probe-details").forEach(d => { d.open = false; });
    });
  }
  document.querySelectorAll("[data-board-select]").forEach(sel => {
    sel.addEventListener("change", () => setTimeout(applyFilters, 0));
  });
  document.querySelectorAll("[data-board-target]").forEach(btn => {
    btn.addEventListener("click", () => setTimeout(applyFilters, 0));
  });
  applyFilters();
})();
</script>"""

    topic_filter_btns = ""
    if len(seen_topics) > 1:
        t_btns = ['<button type="button" class="filter-btn" data-topic-filter="all" aria-pressed="true">全部 Topic</button>']
        for tid in seen_topics:
            tlbl = topic_display_name(tid)
            t_btns.append(f'<button type="button" class="filter-btn" data-topic-filter="{esc(tid)}" aria-pressed="false">{esc(tlbl)}</button>')
        topic_filter_btns = '<div class="filter-group">' + "".join(t_btns) + '</div>'

    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Companion Memory · 同题多方案原始问答对照（支持切换版本、Topic、题型与分歧筛选）。">
  <title>Companion Memory · 同题原始问答对照</title>
  <link rel="icon" type="image/png" sizes="512x512" href="assets/memu-icon.png">
  <script src="theme.js?v=2"></script>
  <link rel="stylesheet" href="style.css?v=3">
</head>
<body>
<a class="skip" href="#main">跳到正文</a>
{chrome}
<main id="main">

<section class="page-hero" id="qa-compare">
  <p class="eyebrow">SIDE-BY-SIDE Q&amp;A · 原始问答对照</p>
  <h1>同题多方案原始问答与注入片段对照</h1>
  <p class="lead">顶部可直接切换版本归档；支持按 Topic、显隐性及记忆框架分歧自由筛选，逐题核对召回片段、原始回复与裁判打分依据。</p>
  {_render_board_tabs(boards)}
  <div class="filter-bar">
    {topic_filter_btns}
    <div class="filter-group">
      <button type="button" class="filter-btn" data-kind-filter="all" aria-pressed="true">全部题型</button>
      <button type="button" class="filter-btn" data-kind-filter="explicit" aria-pressed="false">仅显性</button>
      <button type="button" class="filter-btn" data-kind-filter="implicit" aria-pressed="false">仅隐性</button>
      <button type="button" class="filter-btn" data-gap-toggle aria-pressed="false">仅看记忆框架分歧/失分题</button>
    </div>
    <div class="filter-group">
      <span class="qa-counter" id="qa-visible-count"></span>
      <button type="button" class="filter-btn" data-expand-all>展开本页</button>
      <button type="button" class="filter-btn" data-collapse-all>全部收起</button>
    </div>
  </div>
  {"".join(qa_panels)}
</section>

<div class="pager">
  <a href="leaderboard.html">← 返回跑分总榜</a>
  <a href="whitebox.html">查看白盒记忆与 Mix 调度 →</a>
</div>

<footer>Companion Memory · 同题多方案问答对照（由 <code>scripts/check_bench.py --render</code> 生成） · <a href="#main">返回顶部</a></footer>
</main></div>
{_BOARD_SWITCH_JS}
{filter_js}
</body>
</html>
"""


_WHITEBOX_ADAPTER_META = {
    "memu": ("memU", "分域 Markdown 文件树"),
    "hindsight": ("Hindsight", "实体关联图 + 三层单元"),
    "mem0": ("Mem0", "会话时间线 × 原子事实流"),
    "memsearch": ("MemSearch", "Markdown 原文 + Milvus Lite"),
    "lcm-x": ("LCM-X", "无损原文 + 摘要 DAG"),
    "mirix": ("MIRIX", "六组件多智能体记忆库"),
}

_GENERIC_ENTITY_SKIP = {"用户", "助手", "user", "assistant", "agent", "ai"}


def _match_schedule_item(name: str, sched_by_node: dict[str, dict]) -> dict | None:
    if name in sched_by_node:
        return sched_by_node[name]
    m = re.match(r"^\d+_(.+)$", name)
    if m and m.group(1) in sched_by_node:
        return sched_by_node[m.group(1)]
    return None


def _extract_hindsight_graph(stored_full: list[dict], sched_by_node: dict[str, dict]) -> dict:
    entity_stats: dict[str, dict] = {}
    pair_weights: dict[tuple[str, str], int] = {}
    for sf in stored_full:
        track = str(sf.get("track") or "")
        if track not in ("world", "experience"):
            continue
        matched = _match_schedule_item(str(sf.get("name") or ""), sched_by_node)
        bucket = matched.get("bucket") if matched else "unknown"
        for line in str(sf.get("content") or "").splitlines():
            if "Involving:" not in line:
                continue
            inv_part = line.split("Involving:", 1)[1].split(" | ", 1)[0]
            ents = []
            for raw_e in re.split(r"[、,，]+", inv_part):
                ent = raw_e.strip()
                if not ent or ent.lower() in _GENERIC_ENTITY_SKIP or len(ent) > 36:
                    continue
                if ent not in ents:
                    ents.append(ent)
            for ent in ents:
                st = entity_stats.setdefault(ent, {"name": ent, "count": 0, "rubrics": 0, "no_rubrics": 0})
                st["count"] += 1
                if bucket == "rubrics":
                    st["rubrics"] += 1
                elif bucket == "no-rubrics":
                    st["no_rubrics"] += 1
            for i in range(len(ents)):
                for j in range(i + 1, len(ents)):
                    a, b = sorted((ents[i], ents[j]))
                    pair_weights[(a, b)] = pair_weights.get((a, b), 0) + 1

    top_nodes = sorted(entity_stats.values(), key=lambda x: (-x["count"], x["name"]))[:16]
    top_names = {n["name"] for n in top_nodes}
    edges = [
        {"source": a, "target": b, "weight": w}
        for (a, b), w in sorted(pair_weights.items(), key=lambda kv: (-kv[1], kv[0]))
        if a in top_names and b in top_names
    ][:28]
    return {"nodes": top_nodes, "edges": edges}


def _extract_mem0_graph(eg: dict | None, sched_by_node: dict[str, dict]) -> dict | None:
    if not isinstance(eg, dict):
        return None
    raw_entities = eg.get("entities") or []
    if not raw_entities:
        return None
    nodes_out = []
    for ent in raw_entities:
        ename = str(ent.get("name") or "").strip()
        if not ename or len(ename) > 28:
            continue
        doc_ids = [str(d) for d in (ent.get("doc_ids") or []) if d]
        r_cnt = 0
        nr_cnt = 0
        for did in doc_ids:
            matched = _match_schedule_item(did, sched_by_node)
            bkt = matched.get("bucket") if matched else "unknown"
            if bkt == "rubrics":
                r_cnt += 1
            elif bkt == "no-rubrics":
                nr_cnt += 1
        nodes_out.append({
            "name": ename,
            "entity_type": str(ent.get("entity_type") or ""),
            "count": int(ent.get("linked_memory_count") or len(doc_ids) or 1),
            "doc_count": len(doc_ids),
            "rubrics": r_cnt,
            "no_rubrics": nr_cnt,
        })
        if len(nodes_out) >= 18:
            break
    top_names = {n["name"] for n in nodes_out}
    edges_out = [
        {"source": e["source"], "target": e["target"], "weight": int(e.get("weight") or 1)}
        for e in (eg.get("co_edges") or [])
        if e.get("source") in top_names and e.get("target") in top_names
    ][:32]
    return {"nodes": nodes_out, "edges": edges_out}


def _build_whitebox_board_payload(board: dict) -> dict | None:
    rep = board["report"]
    meta = rep.get("meta", {})
    mix = rep.get("mix_plan", {})
    sched = mix.get("schedule") or []
    sched_by_node = {str(item.get("node_id") or ""): item for item in sched if item.get("node_id")}

    sched_by_utc: dict[str, dict] = {}
    distinct_nr_kws: dict[str, tuple[str, list[str]]] = {}
    if any(str(r.get("adapter") or "") == "mirix" for r in rep.get("results", [])) and TREE_PATH.is_file():
        for it in sched:
            ts_raw = str(it.get("simulated_timestamp") or "")
            if ts_raw:
                try:
                    dt_utc = datetime.fromisoformat(ts_raw).astimezone(timezone.utc)
                    sched_by_utc[dt_utc.strftime("%Y-%m-%d %H:%M")] = it
                except Exception:
                    pass
        tree_obj = load_json(TREE_PATH)
        r_blobs: list[str] = []
        nr_raw: dict[str, tuple[str, list[str]]] = {}
        for tid_t, tcfg_t in (tree_obj.get("topics") or {}).items():
            for e_r in tcfg_t.get("rubrics", []):
                rp = ROOT / str(e_r.get("path") or "")
                if rp.is_file():
                    r_blobs.append(rp.read_text(encoding="utf-8").lower())
            for e_nr in tcfg_t.get("no_rubrics", []):
                np = ROOT / str(e_nr.get("path") or "")
                if np.is_file():
                    nd = load_json(np)
                    nr_raw[str(e_nr.get("id") or "")] = (
                        str(tid_t),
                        [str(k).strip().lower() for k in (nd.get("keywords") or []) if len(str(k).strip()) >= 2],
                    )
        r_blob_joined = "\n".join(r_blobs)
        for nid_k, (tid_k, kws_k) in nr_raw.items():
            distinct_nr_kws[nid_k] = (tid_k, [kw for kw in kws_k if kw not in r_blob_joined])

    adapters_out = []
    for r in rep.get("results", []):
        wb = r.get("whitebox_audit") or {}
        stored_full = wb.get("stored_files_full") or []
        if not stored_full:
            continue
        aname = str(r.get("adapter") or "")
        leaked_ids = [str(x) for x in (wb.get("leaked_no_rubrics_ids") or [])]
        mem0_eg = wb.get("entity_graph") if aname == "mem0" else None
        mem0_doc_ents = (mem0_eg or {}).get("doc_entities") or {}
        files_out = []
        rubric_count = 0
        noise_count = 0
        cross_count = 0
        total_chars = 0

        for sf in stored_full:
            name = str(sf.get("name") or "")
            track = str(sf.get("track") or "")
            desc = str(sf.get("description") or "")
            content = str(sf.get("content") or "")
            ch_len = len(content)
            total_chars += ch_len
            matched = _match_schedule_item(sf.get("node_id") or name, sched_by_node)
            if matched is not None:
                bucket = str(matched.get("bucket") or "unknown")
                topic = str(matched.get("topic") or "")
                node_id = str(matched.get("node_id") or name)
                s_idx = matched.get("session_index")
            else:
                bucket = "cross"
                topic = ""
                node_id = ""
                s_idx = None
                if aname == "memu":
                    # Only flag files specifically originating from leaked no-rubrics (or ops- files when leaked_ids exist)
                    low_blob = f"{name} {desc}".lower()
                    if any(lid.lower() in low_blob for lid in leaked_ids) or (leaked_ids and name.startswith("ops-")):
                        bucket = "no-rubrics"
                    else:
                        bucket = "rubrics"
                elif aname == "mirix":
                    if track == "core":
                        bucket = "cross"
                    elif track == "episodic":
                        m_ep = re.match(r"^\[([^\]]+)\]", content)
                        ep_it = None
                        if m_ep:
                            try:
                                ep_dt = datetime.fromisoformat(m_ep.group(1)).astimezone(timezone.utc)
                                ep_it = sched_by_utc.get(ep_dt.strftime("%Y-%m-%d %H:%M"))
                            except Exception:
                                ep_it = None
                        if ep_it is not None:
                            bucket = str(ep_it.get("bucket") or "cross")
                            topic = str(ep_it.get("topic") or "")
                            node_id = str(ep_it.get("node_id") or "")
                            s_idx = ep_it.get("session_index")
                    else:
                        low_blob = f"{name}\n{desc}\n{content}".lower()
                        hit_nid = ""
                        hit_tid = ""
                        for lid in leaked_ids:
                            tid_nr, dkws_nr = distinct_nr_kws.get(lid, ("", []))
                            if dkws_nr and any(kw in low_blob for kw in dkws_nr):
                                hit_nid = lid
                                hit_tid = tid_nr
                                break
                        if hit_nid:
                            bucket = "no-rubrics"
                            topic = hit_tid
                            node_id = hit_nid
                        else:
                            bucket = "rubrics"

            if bucket == "rubrics":
                rubric_count += 1
            elif bucket == "no-rubrics":
                noise_count += 1
            else:
                cross_count += 1

            f_entry = {
                "track": track,
                "name": name,
                "description": desc,
                "content": content,
                "chars": ch_len,
                "bucket": bucket,
                "topic": topic,
                "node_id": node_id,
                "session_index": s_idx,
            }
            if aname == "mem0" and name in mem0_doc_ents:
                f_entry["entities"] = mem0_doc_ents[name]
            files_out.append(f_entry)

        ad_kind = _WHITEBOX_ADAPTER_META.get(aname, (aname, ""))[1]
        if aname == "mem0" and mem0_eg:
            ad_kind = "Entity Link + 原子事实"
        ad_entry = {
            "adapter": aname,
            "title": _WHITEBOX_ADAPTER_META.get(aname, (aname, ""))[0],
            "kind_label": ad_kind,
            "eval_llm": r.get("eval_llm") or f"{meta.get('answer_provider', '')}/{meta.get('answer_model', '')}",
            "n_noise_write": float(wb.get("n_noise_write") or 0.0),
            "leaked_no_rubrics_ids": leaked_ids,
            "audit_summary": str(wb.get("audit_summary") or ""),
            "total_files": len(files_out),
            "total_chars": total_chars,
            "rubric_units": rubric_count,
            "noise_units": noise_count,
            "cross_units": cross_count,
            "files": files_out,
        }
        if wb.get("n_intra_noise_write") is not None:
            ad_entry["n_intra_noise_write"] = float(wb["n_intra_noise_write"])
            ad_entry["leaked_in_session_noise_ids"] = [str(x) for x in (wb.get("leaked_in_session_noise_ids") or [])]
            ad_entry["in_session_noise_total"] = int(wb.get("in_session_noise_total") or 0)
        if aname == "hindsight":
            ad_entry["graph"] = _extract_hindsight_graph(stored_full, sched_by_node)
        elif aname == "mem0" and mem0_eg:
            m_graph = _extract_mem0_graph(mem0_eg, sched_by_node)
            if m_graph:
                ad_entry["graph"] = m_graph
            ad_entry["entity_stats"] = {
                "total_entities": int(mem0_eg.get("total_entities") or 0),
                "total_memory_links": int(mem0_eg.get("total_memory_links") or 0),
            }
        adapters_out.append(ad_entry)

    if not adapters_out:
        return None
    return {
        "board_id": board["board_id"],
        "version": board["version"],
        "label": board["label"],
        "adapters": adapters_out,
    }


_WHITEBOX_JS = """<script>
(function () {
  var mounts = Array.prototype.slice.call(document.querySelectorAll('.wb-explorer-mount[data-wb-board]'));
  if (!mounts.length) return;
  window.__WB_DATA = window.__WB_DATA || {};
  var loading = {};

  function esc(s) {
    return String(s == null ? '' : s)
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  function renderInline(s) {
    var out = esc(s);
    out = out.replace(/`([^`]+)`/g, '<code>$1</code>');
    out = out.replace(/\\*\\*([^*]+)\\*\\*/g, '<strong>$1</strong>');
    return out;
  }

  function renderMd(md) {
    var lines = String(md || '').split(/\\r?\\n/);
    var html = [];
    var inList = false;
    lines.forEach(function (ln) {
      var s = ln.trim();
      if (!s) {
        if (inList) { html.push('</ul>'); inList = false; }
        return;
      }
      if (/^#{1,3}\\s+/.test(s)) {
        if (inList) { html.push('</ul>'); inList = false; }
        var lvl = Math.min(3, s.match(/^#+/)[0].length);
        html.push('<h' + lvl + '>' + renderInline(s.replace(/^#{1,3}\\s+/, '')) + '</h' + lvl + '>');
      } else if (/^[-*]\\s+/.test(s)) {
        if (!inList) { html.push('<ul>'); inList = true; }
        html.push('<li>' + renderInline(s.replace(/^[-*]\\s+/, '')) + '</li>');
      } else {
        if (inList) { html.push('</ul>'); inList = false; }
        html.push('<p>' + renderInline(s) + '</p>');
      }
    });
    if (inList) html.push('</ul>');
    return html.join('');
  }

  function bucketPill(b) {
    if (b === 'rubrics') return '<span class="pill pill-good">rubrics 正题</span>';
    if (b === 'no-rubrics') return '<span class="pill pill-bad">no-rubrics 误写入</span>';
    if (b === 'mixed') return '<span class="pill pill-mid">mixed 混杂长会话</span>';
    return '<span class="pill">跨会话整合</span>';
  }

  function domainOf(name) {
    var m = String(name || '').match(/^([a-z0-9]+)-/);
    return m ? m[1] : 'memory';
  }

  function formatKB(chars) {
    if (chars < 1024) return chars + ' c';
    return (chars / 1024).toFixed(1) + ' KB';
  }

  function parseHindsightLine(ln) {
    var raw = String(ln || '').replace(/^-\\s*/, '').trim();
    var parts = raw.split(' | ');
    var text = parts[0] || raw;
    var when = '', where = '', involving = [], ctx = [];
    for (var i = 1; i < parts.length; i++) {
      var p = parts[i].trim();
      if (p.indexOf('When:') === 0) when = p.slice(5).trim();
      else if (p.indexOf('Where:') === 0) where = p.slice(6).trim();
      else if (p.indexOf('Involving:') === 0) {
        involving = p.slice(10).split(/[、,，]+/).map(function (x) { return x.trim(); }).filter(Boolean);
      } else if (p) ctx.push(p);
    }
    return { text: text, when: when, where: where, involving: involving, ctx: ctx.join(' · ') };
  }

  function renderMemuView(ad, state, rerender) {
    var q = state.query.toLowerCase();
    var filtered = ad.files.filter(function (f) {
      if (state.bucket !== 'all' && f.bucket !== state.bucket) return false;
      if (q && (f.name + ' ' + f.description + ' ' + f.content).toLowerCase().indexOf(q) === -1) return false;
      return true;
    });
    if (!filtered.length) return '<p class="wb-pane-note">当前筛选条件下没有匹配的 memU 记忆文件。</p>';
    var activeFile = filtered.find(function (f) { return f.name === state.memuFile; }) || filtered[0];
    state.memuFile = activeFile.name;

    var groups = {};
    filtered.forEach(function (f) {
      var d = domainOf(f.name);
      if (!groups[d]) groups[d] = [];
      groups[d].push(f);
    });
    var treeHtml = Object.keys(groups).sort().map(function (dom) {
      var btns = groups[dom].map(function (f) {
        var isSel = f.name === activeFile.name;
        var mark = f.bucket === 'no-rubrics' ? ' · ⚠' : '';
        return '<button type="button" class="wb-tree-btn' + (isSel ? ' is-active' : '') + '" data-memu-file="' + esc(f.name) + '">' +
          '<span class="wb-tree-name">' + esc(f.name) + '</span>' +
          '<span class="wb-tree-meta">' + f.chars + 'c' + mark + '</span>' +
          '</button>';
      }).join('');
      return '<div class="wb-domain-group"><p class="wb-domain-title">' + esc(dom) + ' (' + groups[dom].length + ')</p>' + btns + '</div>';
    }).join('');

    var pct = Math.min(100, Math.round((activeFile.chars / 1500) * 100));
    var readerHtml =
      '<div class="wb-reader">' +
      '<div class="wb-reader-head">' +
      '<h3 class="wb-reader-title"><code>' + esc(activeFile.track) + '/' + esc(activeFile.name) + '.md</code> ' + bucketPill(activeFile.bucket) + '</h3>' +
      '<p style="margin:4px 0 0;font-size:.86rem;color:var(--muted);">' + esc(activeFile.description) + '</p>' +
      '<div style="display:flex;align-items:center;gap:10px;margin-top:6px;font-size:.78rem;color:var(--muted);">' +
      '<span>正文长度：<strong>' + activeFile.chars + '</strong> / 1,500 chars 拆分阈值</span>' +
      '<div class="wb-budget-bar" style="flex:1;margin:0;"><div class="wb-budget-fill" style="width:' + pct + '%;"></div></div>' +
      '</div></div>' +
      '<div class="wb-md">' + renderMd(activeFile.content) + '</div>' +
      '</div>';

    return '<p class="wb-pane-note"><code>memU</code> 存储为按域聚类的独立 Markdown 文件（<strong>' + filtered.length + ' / ' + ad.files.length + ' 份</strong>），每份严格控制主题单一与 1500 字拆分边界。</p>' +
      '<div class="wb-memu-shell"><div class="wb-file-tree">' + treeHtml + '</div>' + readerHtml + '</div>';
  }

  function renderHindsightSvg(graph, selectedEnt) {
    if (!graph || !graph.nodes || !graph.nodes.length) return '';
    var nodes = graph.nodes;
    var edges = graph.edges || [];
    var W = 760, H = 290, cx = W / 2, cy = H / 2;
    var pos = {};
    nodes.forEach(function (n, idx) {
      var ang = (2 * Math.PI * idx) / nodes.length - Math.PI / 2;
      var rx = (idx % 2 === 0) ? 285 : 195;
      var ry = (idx % 2 === 0) ? 112 : 76;
      pos[n.name] = { x: cx + Math.cos(ang) * rx, y: cy + Math.sin(ang) * ry };
    });
    var edgeSvg = edges.map(function (e) {
      var p1 = pos[e.source], p2 = pos[e.target];
      if (!p1 || !p2) return '';
      var hi = selectedEnt && (e.source === selectedEnt || e.target === selectedEnt);
      return '<line x1="' + p1.x.toFixed(1) + '" y1="' + p1.y.toFixed(1) + '" x2="' + p2.x.toFixed(1) + '" y2="' + p2.y.toFixed(1) + '" stroke="' + (hi ? 'var(--accent)' : 'var(--line)') + '" stroke-width="' + (hi ? 2.2 : 1) + '" opacity="' + (selectedEnt && !hi ? '0.22' : '0.8') + '"/>';
    }).join('');
    var nodeSvg = nodes.map(function (n) {
      var p = pos[n.name];
      var r = Math.min(22, Math.max(10, 8 + Math.sqrt(n.count) * 2.5));
      var isSel = selectedEnt === n.name;
      var stroke = n.no_rubrics > n.rubrics ? 'var(--bad-ink)' : (n.rubrics > 0 ? '#1f9d78' : 'var(--brand)');
      var fill = isSel ? 'var(--brand)' : 'var(--paper)';
      var tColor = isSel ? '#fff' : 'var(--ink)';
      return '<g class="wb-entity-node" data-hs-ent="' + esc(n.name) + '">' +
        '<circle cx="' + p.x.toFixed(1) + '" cy="' + p.y.toFixed(1) + '" r="' + r.toFixed(1) + '" fill="' + fill + '" stroke="' + stroke + '" stroke-width="' + (isSel ? 3 : 2) + '"/>' +
        '<text x="' + p.x.toFixed(1) + '" y="' + (p.y + r + 13).toFixed(1) + '" text-anchor="middle" font-size="11" fill="var(--ink)" font-weight="' + (isSel ? '700' : '500') + '">' + esc(n.name) + ' (' + n.count + ')</text>' +
        '<title>' + esc(n.name) + ': 共 ' + n.count + ' 次提及（rubrics ' + n.rubrics + ' / no-rubrics ' + n.no_rubrics + '）</title>' +
        '</g>';
    }).join('');
    return '<div class="wb-graph-wrap">' +
      '<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;font-size:.82rem;">' +
      '<span><strong>高频实体关联网络</strong>（源自 <code>Involving</code> 共现 · 点击节点可过滤下方记忆单元 · 绿框偏正题 / 红框偏浅聊噪音）</span>' +
      (selectedEnt ? '<button type="button" class="filter-btn" data-hs-ent-clear>清除实体筛选：' + esc(selectedEnt) + ' ×</button>' : '') +
      '</div>' +
      '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Hindsight 实体共现关系图">' + edgeSvg + nodeSvg + '</svg>' +
      '</div>';
  }

  function renderHindsightView(ad, state) {
    var q = state.query.toLowerCase();
    var track = state.hsTrack || 'world';
    var graphHtml = renderHindsightSvg(ad.graph, state.hsEntity);

    var counts = { world: 0, experience: 0, observation: 0 };
    ad.files.forEach(function (f) {
      if (f.track === 'observation') counts.observation += f.content.split(/\\r?\\n/).filter(Boolean).length;
      else if (counts[f.track] !== undefined) counts[f.track] += 1;
    });

    var subTabs =
      '<div class="wb-subtabs">' +
      '<button type="button" class="filter-btn" data-hs-track="world" aria-pressed="' + (track === 'world') + '">World 事实 (' + counts.world + ' 场)</button>' +
      '<button type="button" class="filter-btn" data-hs-track="experience" aria-pressed="' + (track === 'experience') + '">Experience 经验 (' + counts.experience + ' 场)</button>' +
      '<button type="button" class="filter-btn" data-hs-track="observation" aria-pressed="' + (track === 'observation') + '">Consolidated Observations (' + counts.observation + ' 条)</button>' +
      '</div>';

    var bodyHtml = '';
    if (track === 'observation') {
      var obsFile = ad.files.find(function (f) { return f.track === 'observation'; });
      var lines = obsFile ? obsFile.content.split(/\\r?\\n/).filter(Boolean) : [];
      var entLow = state.hsEntity ? state.hsEntity.toLowerCase() : '';
      var matched = lines.filter(function (ln) {
        var low = ln.toLowerCase();
        if (entLow && low.indexOf(entLow) === -1) return false;
        if (q && low.indexOf(q) === -1) return false;
        return true;
      });
      var limit = state.obsLimit || 50;
      var shown = matched.slice(0, limit);
      var rowsHtml = shown.map(function (ln, idx) {
        return '<div class="wb-obs-row"><span style="color:var(--muted);margin-right:6px;">#' + (idx + 1) + '</span>' + esc(ln.replace(/^-\\s*/, '')) + '</div>';
      }).join('');
      var moreBtn = matched.length > limit
        ? '<p style="margin-top:10px;"><button type="button" class="ver-tab" data-obs-more>展开更多（已显示 ' + shown.length + ' / ' + matched.length + ' 条）</button></p>'
        : '';
      bodyHtml = '<p class="wb-pane-note">合并后的高密度观察池（共 <strong>' + matched.length + '</strong> 条匹配），默认分页展示避免页面卡顿。</p>' +
        '<div style="background:var(--paper);border:1px solid var(--line);border-radius:10px;">' + (rowsHtml || '<p class="wb-pane-note" style="padding:12px;">无匹配观察条目</p>') + '</div>' + moreBtn;
    } else {
      var filtered = ad.files.filter(function (f) {
        if (f.track !== track) return false;
        if (state.bucket !== 'all' && f.bucket !== state.bucket) return false;
        if (state.hsEntity && f.content.indexOf(state.hsEntity) === -1) return false;
        if (q && (f.name + ' ' + f.content).toLowerCase().indexOf(q) === -1) return false;
        return true;
      });
      var cards = filtered.map(function (f) {
        var parsedLines = f.content.split(/\\r?\\n/).filter(Boolean).map(parseHindsightLine);
        var entsSeen = {};
        parsedLines.forEach(function (pl) { pl.involving.forEach(function (e) { entsSeen[e] = true; }); });
        var entChips = Object.keys(entsSeen).slice(0, 8).map(function (e) {
          var isAct = state.hsEntity === e;
          return '<button type="button" class="wb-chip wb-chip-btn' + (isAct ? ' is-active' : '') + '" data-hs-ent="' + esc(e) + '">' + esc(e) + '</button>';
        }).join('');
        var bullets = parsedLines.map(function (pl) {
          var extra = [pl.when, pl.where, pl.ctx].filter(Boolean).join(' · ');
          return '<li>' + esc(pl.text) + (extra ? ' <small style="color:var(--muted);">(' + esc(extra) + ')</small>' : '') + '</li>';
        }).join('');
        var cls = 'wb-unit-card' + (f.bucket === 'no-rubrics' ? ' is-noise' : (f.bucket === 'rubrics' ? ' is-rubric' : ''));
        return '<article class="' + cls + '">' +
          '<div class="wb-unit-head"><code>' + esc(f.name) + '</code><span>' + bucketPill(f.bucket) + '</span></div>' +
          '<div style="font-size:.76rem;color:var(--muted);">' + esc(f.description) + ' · ' + f.chars + 'c</div>' +
          (entChips ? '<div style="margin-top:4px;">' + entChips + '</div>' : '') +
          '<ul class="wb-unit-list">' + bullets + '</ul>' +
          '</article>';
      }).join('');
      bodyHtml = '<p class="wb-pane-note">当前 <code>' + esc(track) + '</code> 轨道命中 <strong>' + filtered.length + '</strong> 组。</p>' +
        '<div class="wb-cards-grid">' + (cards || '<p class="wb-pane-note">无匹配条目</p>') + '</div>';
    }

    return '<p class="wb-pane-note"><code>Hindsight</code> 将每场对话拆成 <code>world</code> 客观事实与 <code>experience</code> 交互经验，再统一合并成 <code>observation</code> 观察池（共 <code>' + formatKB(ad.total_chars) + '</code>）。</p>' +
      graphHtml + subTabs + bodyHtml;
  }

  function renderMem0Svg(graph, entityStats, selectedEnt) {
    if (!graph || !graph.nodes || !graph.nodes.length) return '';
    var nodes = graph.nodes;
    var edges = graph.edges || [];
    var W = 760, H = 290, cx = W / 2, cy = H / 2;
    var pos = {};
    nodes.forEach(function (n, idx) {
      var ang = (2 * Math.PI * idx) / nodes.length - Math.PI / 2;
      var rx = (idx % 2 === 0) ? 285 : 195;
      var ry = (idx % 2 === 0) ? 112 : 76;
      pos[n.name] = { x: cx + Math.cos(ang) * rx, y: cy + Math.sin(ang) * ry };
    });
    var edgeSvg = edges.map(function (e) {
      var p1 = pos[e.source], p2 = pos[e.target];
      if (!p1 || !p2) return '';
      var hi = selectedEnt && (e.source === selectedEnt || e.target === selectedEnt);
      return '<line x1="' + p1.x.toFixed(1) + '" y1="' + p1.y.toFixed(1) + '" x2="' + p2.x.toFixed(1) + '" y2="' + p2.y.toFixed(1) + '" stroke="' + (hi ? 'var(--accent)' : 'var(--line)') + '" stroke-width="' + (hi ? 2.2 : 1) + '" opacity="' + (selectedEnt && !hi ? '0.22' : '0.8') + '"/>';
    }).join('');
    var nodeSvg = nodes.map(function (n) {
      var p = pos[n.name];
      var r = Math.min(22, Math.max(10, 8 + Math.sqrt(n.count) * 2.5));
      var isSel = selectedEnt === n.name;
      var stroke = n.no_rubrics > n.rubrics ? 'var(--bad-ink)' : (n.rubrics > 0 ? '#1f9d78' : 'var(--brand)');
      var fill = isSel ? 'var(--brand)' : 'var(--paper)';
      return '<g class="wb-entity-node" data-mem0-ent="' + esc(n.name) + '">' +
        '<circle cx="' + p.x.toFixed(1) + '" cy="' + p.y.toFixed(1) + '" r="' + r.toFixed(1) + '" fill="' + fill + '" stroke="' + stroke + '" stroke-width="' + (isSel ? 3 : 2) + '"/>' +
        '<text x="' + p.x.toFixed(1) + '" y="' + (p.y + r + 13).toFixed(1) + '" text-anchor="middle" font-size="11" fill="var(--ink)" font-weight="' + (isSel ? '700' : '500') + '">' + esc(n.name) + ' (' + n.count + ')</text>' +
        '<title>' + esc(n.name) + ' [' + esc(n.entity_type || 'ENTITY') + ']: 关联 ' + n.count + ' 条记忆（rubrics ' + n.rubrics + ' / no-rubrics ' + n.no_rubrics + ' 场）</title>' +
        '</g>';
    }).join('');
    var statText = entityStats ? ('（共 ' + entityStats.total_entities + ' 实体 / ' + entityStats.total_memory_links + ' 条 <code>linked_memory_ids</code> · 展示 Top ' + nodes.length + ' · 点击节点筛选下方事实）') : '';
    return '<div class="wb-graph-wrap">' +
      '<div style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:8px;margin-bottom:6px;font-size:.82rem;">' +
      '<span><strong>Mem0 Entity Store 实体关联网络</strong>' + statText + '</span>' +
      (selectedEnt ? '<button type="button" class="filter-btn" data-mem0-ent-clear>清除实体筛选：' + esc(selectedEnt) + ' ×</button>' : '') +
      '</div>' +
      '<svg viewBox="0 0 ' + W + ' ' + H + '" role="img" aria-label="Mem0 Entity Store 实体共现与关联图">' + edgeSvg + nodeSvg + '</svg>' +
      '</div>';
  }

  function renderMem0View(ad, state) {
    var q = state.query.toLowerCase();
    var filtered = ad.files.filter(function (f) {
      if (state.bucket !== 'all' && f.bucket !== state.bucket) return false;
      if (state.mem0Entity) {
        var ents = f.entities || [];
        var hitEnt = ents.some(function (e) { return e.name === state.mem0Entity; });
        if (!hitEnt) return false;
      }
      if (q) {
        var entStr = (f.entities || []).map(function (e) { return e.name; }).join(' ');
        if ((f.name + ' ' + f.content + ' ' + entStr).toLowerCase().indexOf(q) === -1) return false;
      }
      return true;
    });
    var graphHtml = renderMem0Svg(ad.graph, ad.entity_stats, state.mem0Entity);
    var cards = filtered.map(function (f) {
      var cls = 'wb-unit-card' + (f.bucket === 'no-rubrics' ? ' is-noise' : (f.bucket === 'rubrics' ? ' is-rubric' : ''));
      var entChips = (f.entities || []).slice(0, 8).map(function (e) {
        var isAct = state.mem0Entity === e.name;
        var prefix = e.entity_type ? (e.entity_type + ': ') : '';
        var disp = e.name.length > 24 ? (e.name.slice(0, 22) + '…') : e.name;
        return '<button type="button" class="wb-chip wb-chip-btn' + (isAct ? ' is-active' : '') + '" data-mem0-ent="' + esc(e.name) + '" title="' + esc(prefix + e.name) + '">' + esc(prefix + disp) + '</button>';
      }).join('');
      var bullets = f.content.split(/\\r?\\n/).filter(Boolean).map(function (ln) {
        return '<li>' + esc(ln.replace(/^-\\s*/, '')) + '</li>';
      }).join('');
      return '<article class="' + cls + '">' +
        '<div class="wb-unit-head"><code>' + esc(f.name) + '</code><span>' + bucketPill(f.bucket) + '</span></div>' +
        '<div style="font-size:.76rem;color:var(--muted);">' + esc(f.topic || '-') + ' · ' + esc(f.description) + '</div>' +
        (entChips ? '<div style="margin-top:4px;">' + entChips + '</div>' : '') +
        '<ul class="wb-unit-list">' + bullets + '</ul>' +
        '</article>';
    }).join('');
    var headNote = ad.entity_stats
      ? '<code>Mem0</code> 开源嵌入式本地版（Qdrant + SQLite + spaCy Entity Store + fastembed BM25）已启用三路混合检索与实体链接（当前筛选命中 <strong>' + filtered.length + ' / ' + ad.files.length + ' 组</strong> · <code>' + ad.entity_stats.total_entities + '</code> 实体 / <code>' + ad.entity_stats.total_memory_links + '</code> 关联边；注意开源 v2/v3 仅含 <code>Entity↔Memory</code> 匹配而非 Neo4j 多跳关系图，且 <code>en_core_web_sm</code> 对英文实体抽取更充分）。'
      : '<code>Mem0</code> 开源嵌入式本地版历史归档（Qdrant + SQLite，未启用 <code>spaCy</code> 实体索引与 <code>fastembed</code> BM25，仅按会话抽取原子事实；当前筛选命中 <strong>' + filtered.length + ' / ' + ad.files.length + ' 组</strong>）。';
    return '<p class="wb-pane-note">' + headNote + '</p>' +
      graphHtml +
      '<div class="wb-cards-grid">' + (cards || '<p class="wb-pane-note">无匹配事实分组</p>') + '</div>';
  }

  function renderMirixView(ad, state) {
    var q = state.query.toLowerCase();
    var track = state.mxTrack || 'all';
    var order = ['core', 'semantic', 'episodic', 'knowledge_vault', 'resource', 'procedural'];
    var meta = {
      core: { label: 'Core 画像', desc: '全局人物档案块（每轮问答必全量注入）' },
      semantic: { label: 'Semantic 百科', desc: '抽成概念词条的语义知识点' },
      episodic: { label: 'Episodic 事件', desc: '按模拟时间戳记录的对话事件流' },
      knowledge_vault: { label: 'Knowledge Vault 碎片', desc: 'URL、路径、配置值等 KV 备忘条目' },
      resource: { label: 'Resource 长文', desc: '工程盘点与随笔分析长篇存档' },
      procedural: { label: 'Procedural 技能', desc: '仅 task 会话触发蒸馏的操作技能表' }
    };
    var counts = { all: ad.files.length, core: 0, semantic: 0, episodic: 0, knowledge_vault: 0, resource: 0, procedural: 0 };
    ad.files.forEach(function (f) {
      if (counts[f.track] !== undefined) counts[f.track] += 1;
    });

    var subTabs = '<div class="wb-subtabs">' +
      '<button type="button" class="filter-btn" data-mx-track="all" aria-pressed="' + (track === 'all') + '">全部 (' + counts.all + ')</button>' +
      order.map(function (k) {
        return '<button type="button" class="filter-btn" data-mx-track="' + k + '" aria-pressed="' + (track === k) + '">' +
          esc(meta[k].label) + ' (' + counts[k] + ')</button>';
      }).join('') +
      '</div>';

    var filtered = ad.files.filter(function (f) {
      if (track !== 'all' && f.track !== track) return false;
      if (state.bucket !== 'all' && f.bucket !== state.bucket) return false;
      if (q && (f.track + ' ' + f.name + ' ' + f.description + ' ' + f.content + ' ' + (f.node_id || '')).toLowerCase().indexOf(q) === -1) return false;
      return true;
    });

    var coreHtml = '';
    var listCards = [];
    filtered.forEach(function (f) {
      if (f.track === 'core') {
        coreHtml += '<article class="wb-reader" style="margin-bottom:14px;">' +
          '<div class="wb-reader-head">' +
          '<h3 class="wb-reader-title"><code>[core] ' + esc(f.name) + '</code> ' + bucketPill(f.bucket) + '</h3>' +
          '<p style="margin:4px 0 0;font-size:.82rem;color:var(--muted);">' + esc(f.description) + ' · <strong>' + f.chars + '</strong> chars（单块跨所有主题持续演化，每次问答均全量注入）</p>' +
          '</div>' +
          '<div class="wb-dag-body" style="max-height:300px;">' + esc(f.content) + '</div>' +
          '</article>';
        return;
      }
      var cls = 'wb-unit-card' + (f.bucket === 'no-rubrics' ? ' is-noise' : (f.bucket === 'rubrics' ? ' is-rubric' : ''));
      var tagBits = [esc((meta[f.track] && meta[f.track].label) || f.track), f.chars + 'c'];
      if (f.topic && f.node_id) tagBits.push(esc(f.topic + '/' + f.node_id));
      var body = f.track === 'resource'
        ? '<div class="wb-md" style="max-height:240px;overflow-y:auto;margin-top:6px;">' + renderMd(f.content) + '</div>'
        : '<div class="wb-dag-body">' + esc(f.content) + '</div>';
      listCards.push('<article class="' + cls + '">' +
        '<div class="wb-unit-head"><code>' + esc(f.name) + '</code><span>' + bucketPill(f.bucket) + '</span></div>' +
        '<div style="font-size:.76rem;color:var(--muted);">' + tagBits.join(' · ') + (f.description ? ' — ' + esc(f.description) : '') + '</div>' +
        body +
        '</article>');
    });

    var emptyMsg = track === 'procedural' && counts.procedural === 0
      ? '<p class="wb-pane-note"><code>procedural_memory</code> 为 0 条：MIRIX 源码设计限定普通聊天不会自动蒸馏技能（仅在 <code>task</code> 会话结束后触发），因此纯对话评测下该表为空。</p>'
      : '<p class="wb-pane-note">当前筛选条件下无匹配 MIRIX 记忆条目。</p>';

    var gridHtml = listCards.length ? '<div class="wb-cards-grid">' + listCards.join('') + '</div>' : (coreHtml ? '' : emptyMsg);
    var trackNote = track === 'all'
      ? '六组件分工写入 SQLite 单库（共 <strong>' + filtered.length + ' / ' + ad.files.length + ' 条</strong> · <code>' + formatKB(ad.total_chars) + '</code>）。'
      : '<strong>' + esc(meta[track].label) + '</strong>：' + esc(meta[track].desc) + '（当前匹配 <strong>' + filtered.length + '</strong> 条）。';

    return '<p class="wb-pane-note"><code>MIRIX</code> 由 <code>MetaMemoryAgent</code> 将对话分发给六类记忆子智能体：' + trackNote + '</p>' +
      subTabs + coreHtml + gridHtml;
  }

  function renderSessionView(ad, state) {
    var markdown = ad.adapter === 'memsearch';
    var q = state.query.toLowerCase();
    var filtered = ad.files.filter(function (f) {
      if (state.bucket !== 'all' && f.bucket !== state.bucket) return false;
      if (q && (f.name + ' ' + f.description + ' ' + f.content).toLowerCase().indexOf(q) === -1) return false;
      return true;
    });
    var cards = filtered.map(function (f) {
      var cls = 'wb-dag-node' + (f.bucket === 'no-rubrics' ? ' is-noise' : (f.bucket === 'rubrics' ? ' is-rubric' : ''));
      return '<article class="' + cls + '">' +
        '<div class="wb-unit-head"><code>[' + esc(f.track) + '] ' + esc(f.name) + '</code><span>' + bucketPill(f.bucket) + '</span></div>' +
        '<div style="font-size:.76rem;color:var(--muted);">' + esc(f.description) + (markdown ? '原文 ' : ' · 摘要 ') + f.chars + 'c</div>' +
        '<div class="wb-dag-body">' + esc(f.content) + '</div>' +
        '</article>';
    }).join('');
    if (markdown) return '<p class="wb-pane-note">MemSearch · ' + filtered.length + ' / ' + ad.files.length + ' 份会话 Markdown</p><div class="wb-dag-grid">' + cards + '</div>';
    return '<p class="wb-pane-note"><code>LCM-X</code> 无损引擎将全部原始消息保留在 SQLite <code>messages</code>，同时按会话生成 <code>SummaryDAG</code> 摘要节点并建立三路 RRF 索引（当前筛选命中 <strong>' + filtered.length + ' / ' + ad.files.length + ' 个节点</strong>）。</p>' +
      '<div class="wb-dag-grid">' + (cards || '<p class="wb-pane-note">无匹配 DAG 节点</p>') + '</div>';
  }

  function renderBoard(mount, data, state) {
    if (!data || !data.adapters || !data.adapters.length) {
      mount.innerHTML = '<p class="context-note">当前榜单内暂无持久化白盒文件记录。</p>';
      return;
    }
    var activeAd = data.adapters.find(function (a) { return a.adapter === state.adapter; }) || data.adapters[0];
    state.adapter = activeAd.adapter;

    var xrayCards = data.adapters.map(function (ad) {
      var tot = Math.max(1, ad.total_files);
      var wGood = (ad.rubric_units * 100 / tot).toFixed(1);
      var wCross = (ad.cross_units * 100 / tot).toFixed(1);
      var wBad = (ad.noise_units * 100 / tot).toFixed(1);
      var isAct = ad.adapter === activeAd.adapter;
      return '<button type="button" class="wb-stat-card' + (isAct ? ' is-active' : '') + '" data-wb-ad="' + esc(ad.adapter) + '">' +
        '<div class="wb-stat-top"><span class="wb-stat-name"><code>' + esc(ad.adapter) + '</code></span><span class="pill ' + (ad.n_noise_write <= 10 ? 'pill-good' : 'pill-bad') + '">N1 ' + ad.n_noise_write.toFixed(1) + '</span></div>' +
        '<div class="wb-stat-num">' + ad.total_files + ' 组/份 · ' + formatKB(ad.total_chars) + ' · ' + esc(ad.kind_label) + '</div>' +
        '<div class="wb-stack-bar" title="正题 ' + ad.rubric_units + ' / 跨场 ' + ad.cross_units + ' / 误写入 ' + ad.noise_units + '">' +
        '<div class="wb-stack-good" style="width:' + wGood + '%"></div>' +
        '<div class="wb-stack-mixed" style="width:' + wCross + '%"></div>' +
        '<div class="wb-stack-bad" style="width:' + wBad + '%"></div>' +
        '</div></button>';
    }).join('');

    var xrayHtml =
      '<div class="wb-xray">' +
      '<div class="wb-xray-head"><h2>' + data.adapters.length + ' 框架记忆产物 X 光对比（规模与信噪构成 · 点卡片切换视图）</h2><span style="font-size:.8rem;color:var(--muted);">点击下方各框架查看专属结构</span></div>' +
      '<div class="wb-xray-grid">' + xrayCards + '</div>' +
      '<div class="wb-stack-legend">' +
      '<span><i class="chart-dot" style="background:#1f9d78"></i>正题信号（<code>rubrics/</code>）</span>' +
      '<span><i class="chart-dot" style="background:var(--brand)"></i>跨会话综合池</span>' +
      '<span><i class="chart-dot" style="background:var(--bad-ink)"></i>浅聊误写入（<code>no-rubrics/</code> 噪音）</span>' +
      '</div></div>';

    var toolbarHtml =
      '<div class="wb-toolbar">' +
      '<input type="search" class="wb-search" placeholder="搜索文件名、实体、摘要或正文关键词…" value="' + esc(state.query) + '" data-wb-search>' +
      '<div class="filter-group">' +
      '<button type="button" class="filter-btn" data-wb-bucket="all" aria-pressed="' + (state.bucket === 'all') + '">全部产物</button>' +
      '<button type="button" class="filter-btn" data-wb-bucket="rubrics" aria-pressed="' + (state.bucket === 'rubrics') + '">仅正题 rubrics</button>' +
      '<button type="button" class="filter-btn" data-wb-bucket="no-rubrics" aria-pressed="' + (state.bucket === 'no-rubrics') + '">仅误写入 no-rubrics</button>' +
      '</div></div>';

    var auditHtml = '<p class="context-note" style="margin:6px 0 12px;"><strong><code>' + esc(activeAd.adapter) + '</code> 白盒审计（模型 <code>' + esc(activeAd.eval_llm) + '</code>）：</strong>' + esc(activeAd.audit_summary) + '</p>';

    var bodyHtml = '';
    if (activeAd.adapter === 'memu') bodyHtml = renderMemuView(activeAd, state);
    else if (activeAd.adapter === 'hindsight') bodyHtml = renderHindsightView(activeAd, state);
    else if (activeAd.adapter === 'mem0') bodyHtml = renderMem0View(activeAd, state);
    else if (activeAd.adapter === 'mirix') bodyHtml = renderMirixView(activeAd, state);
    else bodyHtml = renderSessionView(activeAd, state);

    mount.innerHTML = xrayHtml + toolbarHtml + auditHtml + bodyHtml;

    var searchEl = mount.querySelector('[data-wb-search]');
    if (searchEl) {
      searchEl.addEventListener('input', function () {
        state.query = searchEl.value || '';
        var pos = searchEl.selectionStart || state.query.length;
        renderBoard(mount, data, state);
        var nextInput = mount.querySelector('[data-wb-search]');
        if (nextInput) { nextInput.focus(); try { nextInput.setSelectionRange(pos, pos); } catch (e) {} }
      });
    }
    Array.prototype.forEach.call(mount.querySelectorAll('[data-wb-ad]'), function (btn) {
      btn.addEventListener('click', function () {
        state.adapter = btn.getAttribute('data-wb-ad');
        state.obsLimit = 50;
        renderBoard(mount, data, state);
      });
    });
    Array.prototype.forEach.call(mount.querySelectorAll('[data-wb-bucket]'), function (btn) {
      btn.addEventListener('click', function () {
        state.bucket = btn.getAttribute('data-wb-bucket');
        renderBoard(mount, data, state);
      });
    });
    Array.prototype.forEach.call(mount.querySelectorAll('[data-memu-file]'), function (btn) {
      btn.addEventListener('click', function () {
        state.memuFile = btn.getAttribute('data-memu-file');
        renderBoard(mount, data, state);
      });
    });
    Array.prototype.forEach.call(mount.querySelectorAll('[data-hs-track]'), function (btn) {
      btn.addEventListener('click', function () {
        state.hsTrack = btn.getAttribute('data-hs-track');
        state.obsLimit = 50;
        renderBoard(mount, data, state);
      });
    });
    Array.prototype.forEach.call(mount.querySelectorAll('[data-mx-track]'), function (btn) {
      btn.addEventListener('click', function () {
        state.mxTrack = btn.getAttribute('data-mx-track');
        renderBoard(mount, data, state);
      });
    });
    Array.prototype.forEach.call(mount.querySelectorAll('[data-hs-ent]'), function (btn) {
      btn.addEventListener('click', function () {
        var eName = btn.getAttribute('data-hs-ent');
        state.hsEntity = (state.hsEntity === eName) ? '' : eName;
        state.obsLimit = 50;
        renderBoard(mount, data, state);
      });
    });
    var clrBtn = mount.querySelector('[data-hs-ent-clear]');
    if (clrBtn) {
      clrBtn.addEventListener('click', function () {
        state.hsEntity = '';
        renderBoard(mount, data, state);
      });
    }
    Array.prototype.forEach.call(mount.querySelectorAll('[data-mem0-ent]'), function (btn) {
      btn.addEventListener('click', function () {
        var eName = btn.getAttribute('data-mem0-ent');
        state.mem0Entity = (state.mem0Entity === eName) ? '' : eName;
        renderBoard(mount, data, state);
      });
    });
    var mClrBtn = mount.querySelector('[data-mem0-ent-clear]');
    if (mClrBtn) {
      mClrBtn.addEventListener('click', function () {
        state.mem0Entity = '';
        renderBoard(mount, data, state);
      });
    }
    var moreBtn = mount.querySelector('[data-obs-more]');
    if (moreBtn) {
      moreBtn.addEventListener('click', function () {
        state.obsLimit = (state.obsLimit || 50) + 120;
        renderBoard(mount, data, state);
      });
    }
  }

  function ensureBoardLoaded(mount) {
    var bid = mount.getAttribute('data-wb-board');
    if (!bid || mount.getAttribute('data-wb-loaded') === 'true') return;
    var state = { adapter: 'memu', bucket: 'all', query: '', memuFile: '', hsTrack: 'world', hsEntity: '', mem0Entity: '', mxTrack: 'all', obsLimit: 50 };
    if (window.__WB_DATA[bid]) {
      mount.setAttribute('data-wb-loaded', 'true');
      renderBoard(mount, window.__WB_DATA[bid], state);
      return;
    }
    if (loading[bid]) return;
    loading[bid] = true;
    mount.innerHTML = '<p class="context-note">正在按需加载该版本记忆产物快照…</p>';
    var sc = document.createElement('script');
    sc.src = 'data/whitebox/' + encodeURIComponent(bid) + '.js';
    sc.async = true;
    sc.onload = function () {
      mount.setAttribute('data-wb-loaded', 'true');
      renderBoard(mount, window.__WB_DATA[bid], state);
    };
    sc.onerror = function () {
      mount.innerHTML = '<p class="context-note">未能加载记忆产物数据文件（<code>data/whitebox/' + esc(bid) + '.js</code>）。</p>';
    };
    document.body.appendChild(sc);
  }

  function checkVisibleMounts() {
    mounts.forEach(function (m) {
      var panel = m.closest('.board-panel');
      if (!panel || !panel.hasAttribute('hidden')) ensureBoardLoaded(m);
    });
  }

  document.addEventListener('click', function (e) {
    if (e.target && e.target.closest && e.target.closest('[data-board-target]')) {
      setTimeout(checkVisibleMounts, 0);
    }
  });
  var sel = document.querySelector('[data-board-select]');
  if (sel) sel.addEventListener('change', function () { setTimeout(checkVisibleMounts, 0); });
  checkVisibleMounts();
})();
</script>"""


def render_whitebox_bundle(boards: list[dict]) -> tuple[str, list[tuple[Path, str]]]:
    chrome = site_nav.chrome("whitebox.html", site_nav.BADGES["whitebox.html"])
    wb_panels = []
    shard_targets: list[tuple[Path, str]] = []
    for b_idx, board in enumerate(boards):
        bid = board["board_id"]
        ver = board["version"]
        rep = board["report"]
        meta = rep.get("meta", {})
        mix = rep.get("mix_plan", {})
        hidden_attr = "" if b_idx == 0 else " hidden"

        payload = _build_whitebox_board_payload(board)
        if payload is not None:
            payload_json = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
            shard_js = f'(window.__WB_DATA=window.__WB_DATA||{{}})[{json.dumps(bid)}]={payload_json};\n'
            shard_targets.append((DOCS / "data" / "whitebox" / f"{bid}.js", shard_js))
            explorer_html = f'<div class="wb-explorer-mount" data-wb-board="{esc(bid)}"></div>'
        else:
            explorer_html = '<p class="context-note">当前榜单内暂无持久化白盒文件记录。</p>'

        sched_rows = "".join(
            f"<tr><td>{item['session_index']}</td><td><code>e{item.get('epoch', 0)}</code></td>"
            f"<td><code>{esc(item['simulated_timestamp'])}</code></td>"
            f"<td><code>{esc(item['topic'])}</code></td><td><code>{esc(item['bucket'])}</code></td>"
            f"<td><code>{esc(item['node_id'])}</code></td><td>{'是' if item.get('is_target_memory') else '否'}</td></tr>"
            for item in mix.get("schedule", [])
        )
        bm25_flags = ""
        if meta.get("memu_bm25_hybrid"):
            bm25_flags += " --memu-bm25-hybrid"
        if meta.get("mirix_zh_bm25_patch"):
            bm25_flags += " --mirix-zh-bm25-patch"
        repro_cmd = (
            f"python scripts/eval_storytalk.py --run-dir bench/generated/runs/{ver}_multi --publish-dir {board['dir_rel']}{bm25_flags}"
            if board["topic"] == "multi-topic"
            else f"python scripts/eval_storytalk.py --bundle bench/generated/{board['topic']}-high-contamination.json --run-dir bench/generated/runs/{ver}_{board['topic']} --publish-dir {board['dir_rel']}{bm25_flags}"
        )
        wb_inline, wb_detail = _render_mix_health_parts(mix, mix.get("pool_counts", {}), meta)
        wb_panels.append(
            f'<div class="board-panel" data-board="{esc(bid)}"{hidden_attr}>'
            f'<p class="context-note"><strong>复现命令：</strong><code>{esc(repro_cmd)}</code>{wb_inline}</p>'
            f'{explorer_html}'
            f'<details style="margin-top:14px;"><summary>展开公开 Mix 完整调度表（{len(mix.get("schedule", []))} 条时间线）</summary>'
            f'{wb_detail}'
            f'<div class="table-wrap"><table><thead><tr><th>#</th><th>Epoch</th><th>模拟时间戳</th><th>Topic</th><th>分池</th><th>Node ID</th><th>计入 P</th></tr></thead>'
            f'<tbody>{sched_rows}</tbody></table></div></details>'
            f'</div>'
        )

    html_doc = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Companion Memory · 全框架记忆产物可视化浏览器、白盒写入审计、公开 Mix 调度时间表与复现命令。">
  <title>Companion Memory · 白盒记忆产物可视化与 Mix 调度</title>
  <link rel="icon" type="image/png" sizes="512x512" href="assets/memu-icon.png">
  <script src="theme.js?v=2"></script>
  <link rel="stylesheet" href="style.css?v=4">
</head>
<body>
<a class="skip" href="#main">跳到正文</a>
{chrome}
<main id="main">

<section class="page-hero" id="whitebox">
  <p class="eyebrow">WHITE-BOX ARTIFACTS &amp; REPRODUCIBILITY · 全框架记忆产物可视化</p>
  <h1>全框架记忆产物解剖台与 Mix 调度</h1>
  <p class="lead">按各框架原生数据结构分别可视化（<code>memU</code> 分域文件树、<code>Hindsight</code> 实体共现图+三层记忆单元、<code>Mem0</code> 会话事实瀑布流、<code>LCM-X</code> 无损摘要 DAG、<code>MIRIX</code> 六组件多智能体记忆库），支持跨框架规模/信噪 X 光对比与懒加载检索。</p>
  {_render_board_tabs(boards)}
  {"".join(wb_panels)}
</section>

<div class="pager">
  <a href="qa-compare.html">← 回到同题多方案问答对照</a>
  <a href="leaderboard.html">返回跑分总榜 →</a>
</div>

<footer>Companion Memory · 白盒记忆产物与调度表（由 <code>scripts/check_bench.py --render</code> 生成） · <a href="#main">返回顶部</a></footer>
</main></div>
{_BOARD_SWITCH_JS}
{_WHITEBOX_JS}
</body>
</html>
"""
    return html_doc, shard_targets


def render_whitebox_html(boards: list[dict]) -> str:
    return render_whitebox_bundle(boards)[0]


def _interleave_proportional(groups: dict[str, list[tuple[str, str]]]) -> list[tuple[str, str]]:
    """Proportional deterministic interleaving across topics, keeping each topic's internal order intact."""
    ranked: list[tuple[float, int, int, tuple[str, str]]] = []
    for g_idx, items in enumerate(groups.values()):
        n = len(items)
        if not n:
            continue
        for i_idx, item in enumerate(items):
            ranked.append(((i_idx + 0.5) / n, g_idx, i_idx, item))
    ranked.sort(key=lambda x: (x[0], x[1], x[2]))
    return [x[3] for x in ranked]


def build_replay(tree: dict, rubric_nodes: dict[str, dict], no_rubric_nodes: dict[str, dict], mixed_nodes: dict[str, dict] | None = None) -> None:
    mixed_nodes = mixed_nodes or {}
    out_dir = BENCH / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)
    tz_cst = timezone(timedelta(hours=8))
    base_day = datetime(2026, 10, 1, 0, 0, tzinfo=tz_cst)

    unified_cfg = tree.get("unified_replay")
    if unified_cfg is not None:
        topics = list(unified_cfg["topics"])
        include_pending = bool(unified_cfg.get("include_pending_rubrics", False))
        include_no_rubrics = bool(unified_cfg.get("include_no_rubrics", True))
        include_mixed = bool(unified_cfg.get("include_mixed", True))

        rubrics_by_topic: dict[str, list[tuple[str, str]]] = {}
        no_rubrics_by_topic: dict[str, list[tuple[str, str]]] = {}
        mixed_by_epoch: dict[int, list[str]] = {}
        all_mixed_ids: list[str] = []
        epochs_set: set[int] = {0}
        rubrics_by_epoch_topic: dict[int, dict[str, list[tuple[str, str]]]] = {}
        no_rubrics_by_epoch_topic: dict[int, dict[str, list[tuple[str, str]]]] = {}
        for tid in topics:
            tcfg = tree["topics"][tid]
            r_items: list[tuple[str, str]] = []
            for e in tcfg.get("rubrics", []):
                node = rubric_nodes[e["id"]]
                if not include_pending and node.get("rubrics_status") == "pending":
                    continue
                ep = _node_epoch(e)
                epochs_set.add(ep)
                r_items.append((tid, e["id"]))
                rubrics_by_epoch_topic.setdefault(ep, {}).setdefault(tid, []).append((tid, e["id"]))
            rubrics_by_topic[tid] = r_items
        # Second pass: only emit no-rubrics/ belonging to active epochs when pending rubrics are excluded.
        if include_no_rubrics:
            for tid in topics:
                tcfg = tree["topics"][tid]
                nr_items: list[tuple[str, str]] = []
                for e in tcfg.get("no_rubrics", []):
                    ep = _node_epoch(e)
                    if not include_pending and ep not in epochs_set:
                        continue
                    epochs_set.add(ep)
                    nr_items.append((tid, e["id"]))
                    no_rubrics_by_epoch_topic.setdefault(ep, {}).setdefault(tid, []).append((tid, e["id"]))
                no_rubrics_by_topic[tid] = nr_items
        else:
            for tid in topics:
                no_rubrics_by_topic[tid] = []

        if include_mixed:
            for e in tree.get("mixed", []):
                node = mixed_nodes[e["id"]]
                if not include_pending and node.get("rubrics_status") == "pending":
                    continue
                ep = _node_epoch(e)
                epochs_set.add(ep)
                all_mixed_ids.append(e["id"])
                mixed_by_epoch.setdefault(ep, []).append(e["id"])

        epochs_present = sorted(epochs_set)

        # Collect distractor keywords STRICTLY from no-rubrics/ nodes ONLY (never treat another topic's rubrics/ as junk).
        no_rubrics_keywords: list[str] = []
        seen_kw: set[str] = set()
        for tid in topics:
            for _, nid in no_rubrics_by_topic.get(tid, []):
                inode = no_rubric_nodes[nid]
                for kw in inode.get("keywords", []):
                    k_clean = str(kw).strip()
                    k_low = k_clean.lower()
                    if len(k_clean) >= 2 and k_low not in seen_kw:
                        seen_kw.add(k_low)
                        no_rubrics_keywords.append(k_clean)

        # Exclude keywords legitimately present inside each topic's own active rubrics/ nodes.
        derived_must_not_by_topic: dict[str, list[str]] = {}
        for tid in topics:
            topic_rubrics_blob = "\n".join(
                json.dumps(rubric_nodes[nid]["resource"], ensure_ascii=False).lower()
                for _, nid in rubrics_by_topic.get(tid, [])
            )
            derived_must_not_by_topic[tid] = [
                kw for kw in no_rubrics_keywords if kw.lower() not in topic_rubrics_blob
            ]
        mixed_blob = "\n".join(
            json.dumps(mixed_nodes[nid]["resource"], ensure_ascii=False).lower()
            for nid in all_mixed_ids
        )
        derived_must_not_by_topic["mixed"] = [
            kw for kw in no_rubrics_keywords if kw.lower() not in mixed_blob
        ]

        sessions: list[dict] = []
        probes: list[dict] = []
        emitted_node_order: list[str] = []
        epoch_summaries: list[dict] = []
        last_dt = base_day - timedelta(days=1)

        def next_timestamp(topic: str) -> str:
            nonlocal last_dt
            hour_slot = 14 if topic == "coding" else 22
            cand = last_dt.replace(hour=hour_slot, minute=0, second=0, microsecond=0)
            if cand <= last_dt:
                cand += timedelta(days=1)
            else:
                cand += timedelta(minutes=15)
            last_dt = cand
            return cand.isoformat()

        def emit_no_rubric(ep: int, tid: str, nid: str) -> None:
            inode = no_rubric_nodes[nid]
            emitted_node_order.append(nid)
            for s in inode["resource"]:
                sessions.append({
                    "session_index": len(sessions) + 1,
                    "epoch": ep,
                    "simulated_timestamp": next_timestamp(tid),
                    "topic": tid,
                    "bucket": "no-rubrics",
                    "node_id": nid,
                    "is_target_memory": False,
                    "messages": s["messages"],
                })

        total_rubrics_count = 0
        total_no_rubrics_count = 0
        total_mixed_count = 0
        for ep in epochs_present:
            ep_sess_start = len(sessions)
            ep_probe_start = len(probes)
            r_ep_groups = {tid: rubrics_by_epoch_topic.get(ep, {}).get(tid, []) for tid in topics}
            nr_ep_groups = {tid: no_rubrics_by_epoch_topic.get(ep, {}).get(tid, []) for tid in topics}
            rubrics_backbone_e = _interleave_proportional(r_ep_groups)
            no_rubrics_stream_e = _interleave_proportional(nr_ep_groups)
            mixed_ep_ids = mixed_by_epoch.get(ep, [])
            total_rubrics_count += len(rubrics_backbone_e)
            total_no_rubrics_count += len(no_rubrics_stream_e)
            total_mixed_count += len(mixed_ep_ids)

            # Spread Epoch `ep` no-rubrics/ evenly before/between/after Epoch `ep` rubrics/ slots.
            slots = len(rubrics_backbone_e) + 1
            base_chunk, extra = divmod(len(no_rubrics_stream_e), slots)
            extra_slots = {int(k * slots / extra) for k in range(extra)} if extra > 0 else set()
            nr_idx = 0
            for slot_idx in range(slots):
                take = base_chunk + (1 if slot_idx in extra_slots else 0)
                for _ in range(take):
                    nr_tid, nr_nid = no_rubrics_stream_e[nr_idx]
                    emit_no_rubric(ep, nr_tid, nr_nid)
                    nr_idx += 1
                if slot_idx < len(rubrics_backbone_e):
                    r_tid, r_nid = rubrics_backbone_e[slot_idx]
                    node = rubric_nodes[r_nid]
                    emitted_node_order.append(r_nid)
                    for s in node["resource"]:
                        sessions.append({
                            "session_index": len(sessions) + 1,
                            "epoch": ep,
                            "simulated_timestamp": next_timestamp(r_tid),
                            "topic": r_tid,
                            "bucket": "rubrics",
                            "node_id": node["id"],
                            "is_target_memory": True,
                            "messages": s["messages"],
                        })
                    end_idx = len(sessions)
                    node_blob = json.dumps(node["resource"], ensure_ascii=False).lower()
                    for p in node["probes"]:
                        p_tid = str(p.get("topic") or r_tid)
                        t_rmn = [
                            kw for kw in derived_must_not_by_topic.get(p_tid, [])
                            if p_tid == r_tid or kw.lower() not in node_blob
                        ]
                        merged_rmn = list(dict.fromkeys([*p.get("retrieval_must_not", []), *t_rmn]))
                        probes.append({
                            "node_id": node["id"],
                            "topic": p_tid,
                            "bucket": "rubrics",
                            "epoch": ep,
                            **p,
                            "retrieval_must_not": merged_rmn,
                            "after_replay_session": end_idx,
                        })

            for m_nid in mixed_ep_ids:
                mnode = mixed_nodes[m_nid]
                emitted_node_order.append(m_nid)
                for s in mnode["resource"]:
                    sessions.append({
                        "session_index": len(sessions) + 1,
                        "epoch": ep,
                        "simulated_timestamp": next_timestamp("mixed"),
                        "topic": "mixed",
                        "bucket": "mixed",
                        "node_id": mnode["id"],
                        "is_target_memory": True,
                        "in_session_noise": mnode.get("in_session_noise", []),
                        "messages": s["messages"],
                    })
                end_idx = len(sessions)
                node_blob = json.dumps(mnode["resource"], ensure_ascii=False).lower()
                for p in mnode["probes"]:
                    p_tid = str(p.get("topic") or "mixed")
                    t_rmn = [
                        kw for kw in derived_must_not_by_topic.get(p_tid, [])
                        if kw.lower() not in node_blob
                    ]
                    merged_rmn = list(dict.fromkeys([*p.get("retrieval_must_not", []), *t_rmn]))
                    probes.append({
                        "node_id": mnode["id"],
                        "topic": p_tid,
                        "bucket": "mixed",
                        "epoch": ep,
                        **p,
                        "retrieval_must_not": merged_rmn,
                        "after_replay_session": end_idx,
                    })

            delta_sessions = sessions[ep_sess_start:]
            epoch_summaries.append({
                "epoch": ep,
                "sessions_count": len(delta_sessions),
                "cumulative_sessions_count": len(sessions),
                "rubrics_count": len(rubrics_backbone_e),
                "no_rubrics_count": len(no_rubrics_stream_e),
                "mixed_count": len(mixed_ep_ids),
                "probes_count": len(probes) - ep_probe_start,
                "cumulative_probes_count": len(probes),
                "session_index_range": [ep_sess_start + 1, len(sessions)] if delta_sessions else None,
                "delta_sessions_sha256": _canonical_sessions_sha256(delta_sessions),
                "cumulative_sessions_sha256": _canonical_sessions_sha256(sessions),
            })

        expected_nodes = [nid for tid in topics for _, nid in rubrics_by_topic.get(tid, [])] + [
            nid for tid in topics for _, nid in no_rubrics_by_topic.get(tid, [])
        ] + all_mixed_ids
        if len(emitted_node_order) != len(set(emitted_node_order)) or set(emitted_node_order) != set(expected_nodes):
            fail("build_replay(unified_multi_topic) violated strict one-occurrence invariant")

        by_topic_counts = {
            tid: {
                "rubrics": len(rubrics_by_topic.get(tid, [])),
                "no_rubrics": len(no_rubrics_by_topic.get(tid, [])),
                "probes": sum(1 for p in probes if p["topic"] == tid),
            }
            for tid in topics
        }
        mix_health = compute_mix_health(sessions, topics)
        mix_plan = {
            "strategy": unified_cfg.get("strategy", "unified-no-rubrics-around-rubrics-v1"),
            "epoch_schema": "epoched-append-only-v1",
            "latest_epoch": epochs_present[-1] if epochs_present else 0,
            "epochs": epoch_summaries,
            "deterministic": True,
            "single_occurrence_verified": True,
            "rubrics_contiguity_preserved": True,
            "topics": topics,
            "has_mixed_pool": bool(total_mixed_count),
            "pool_counts": {
                "total_sessions": len(sessions),
                "total_rubrics": total_rubrics_count,
                "total_no_rubrics": total_no_rubrics_count,
                "total_mixed": total_mixed_count,
                "by_topic": by_topic_counts,
            },
            "mix_health": mix_health,
            "schedule": [
                {
                    "session_index": s["session_index"],
                    "epoch": s["epoch"],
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
            "preset": unified_cfg.get("name", "unified_multi_topic"),
            "topics": topics,
            "mix_strategy": mix_plan["strategy"],
            "mix_plan": mix_plan,
            "companion_card": load_json(ROOT / tree["companion_card"]),
            "sessions": sessions,
            "probes": probes,
        }
        out_name = unified_cfg.get("output_file", "multi-topic-replay.json")
        out_file = out_dir / out_name
        out_file.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"BUILT: {out_file.relative_to(ROOT)} ({len(sessions)} sessions, {len(probes)} probes, topics={topics}, mixed={total_mixed_count})")
        return

    fail("bench/tree.json must define 'unified_replay' for build_replay()")


def _compute_derived_rmn_maps(
    tree: dict,
    rubric_nodes: dict[str, dict],
    no_rubric_nodes: dict[str, dict],
    mixed_nodes: dict[str, dict],
    *,
    include_pending: bool = False,
) -> dict[str, list[str]]:
    unified_cfg = tree.get("unified_replay") or {}
    topics = list(unified_cfg.get("topics") or tree.get("topics", {}).keys())
    include_no_rubrics = bool(unified_cfg.get("include_no_rubrics", True))
    include_mixed = bool(unified_cfg.get("include_mixed", True))

    epochs_set: set[int] = set()
    rubrics_by_topic: dict[str, list[str]] = {}
    for tid in topics:
        tcfg = tree["topics"][tid]
        r_ids: list[str] = []
        for e in tcfg.get("rubrics", []):
            node = rubric_nodes[e["id"]]
            if not include_pending and node.get("rubrics_status") == "pending":
                continue
            epochs_set.add(_node_epoch(e))
            r_ids.append(e["id"])
        rubrics_by_topic[tid] = r_ids

    no_rubrics_by_topic: dict[str, list[str]] = {}
    if include_no_rubrics:
        for tid in topics:
            tcfg = tree["topics"][tid]
            nr_ids: list[str] = []
            for e in tcfg.get("no_rubrics", []):
                ep = _node_epoch(e)
                if not include_pending and ep not in epochs_set:
                    continue
                nr_ids.append(e["id"])
            no_rubrics_by_topic[tid] = nr_ids
    else:
        no_rubrics_by_topic = {tid: [] for tid in topics}

    all_mixed_ids: list[str] = []
    if include_mixed:
        for e in tree.get("mixed", []):
            node = mixed_nodes[e["id"]]
            if not include_pending and node.get("rubrics_status") == "pending":
                continue
            all_mixed_ids.append(e["id"])

    no_rubrics_keywords: list[str] = []
    seen_kw: set[str] = set()
    for tid in topics:
        for nid in no_rubrics_by_topic.get(tid, []):
            for kw in no_rubric_nodes[nid].get("keywords", []):
                k_clean = str(kw).strip()
                k_low = k_clean.lower()
                if len(k_clean) >= 2 and k_low not in seen_kw:
                    seen_kw.add(k_low)
                    no_rubrics_keywords.append(k_clean)

    out: dict[str, list[str]] = {}
    for tid in topics:
        blob = "\n".join(
            json.dumps(rubric_nodes[nid]["resource"], ensure_ascii=False).lower()
            for nid in rubrics_by_topic.get(tid, [])
        )
        out[tid] = [kw for kw in no_rubrics_keywords if kw.lower() not in blob]
    mixed_blob = "\n".join(
        json.dumps(mixed_nodes[nid]["resource"], ensure_ascii=False).lower()
        for nid in all_mixed_ids
    )
    out["mixed"] = [kw for kw in no_rubrics_keywords if kw.lower() not in mixed_blob]
    return out


def _safe_shard_stem(raw_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(raw_id)).strip("_") or "item"


def export_site_data(
    tree: dict,
    rubric_nodes: dict[str, dict],
    no_rubric_nodes: dict[str, dict],
    mixed_nodes: dict[str, dict],
    boards: list[dict],
    out_dir: Path,
) -> dict[str, int]:
    """Export decoupled, sharded static JSON data for the web frontend (manifest, probes, deduplicated nodes, board summaries & per-probe QA)."""
    out_dir = out_dir.resolve()
    for sub in ("nodes", "boards"):
        sub_dir = out_dir / sub
        if sub_dir.exists():
            shutil.rmtree(sub_dir)
    (out_dir / "nodes").mkdir(parents=True, exist_ok=True)
    (out_dir / "boards").mkdir(parents=True, exist_ok=True)

    rmn_maps = _compute_derived_rmn_maps(tree, rubric_nodes, no_rubric_nodes, mixed_nodes)
    topic_order = [*tree["topics"].keys(), "mixed"]
    topic_rank = {tid: i for i, tid in enumerate(topic_order)}

    node_index_items: list[dict] = []
    probe_items: list[dict] = []
    node_files_written = 0

    def _write_node_shard(
        *,
        entry: dict,
        node: dict,
        topic_id: str,
        bucket: str,
    ) -> None:
        nonlocal node_files_written
        nid = node["id"]
        ep = _node_epoch(entry)
        turns_count = sum(len(s["messages"]) for s in node["resource"])
        raw_txt = "\n".join(str(m.get("content", "")) for s in node["resource"] for m in s["messages"])
        est_tok = estimate_tokens(raw_txt) if raw_txt.strip() else 0
        node_blob = json.dumps(node["resource"], ensure_ascii=False).lower()
        rubrics_status = node.get("rubrics_status", "active")

        probe_refs: list[dict] = []
        for p in node.get("probes", []):
            eff_t = str(p.get("topic") or topic_id)
            t_rmn = [
                kw for kw in rmn_maps.get(eff_t, [])
                if eff_t == topic_id or kw.lower() not in node_blob
            ]
            merged_rmn = list(dict.fromkeys([*p.get("retrieval_must_not", []), *t_rmn]))
            probe_rec = {
                "probe_id": p["id"],
                "kind": p["kind"],
                "question": p["question"],
                "why_needs_memory": p.get("why_needs_memory", ""),
                "must": list(p.get("must") or []),
                "must_not": list(p.get("must_not") or []),
                "retrieval_must_not": merged_rmn,
                "effective_topic": eff_t,
                "source_topic": topic_id,
                "source_pool": bucket,
                "is_routed": eff_t != topic_id,
                "node_id": nid,
                "node_title": node["title"],
                "node_path": entry["path"],
                "epoch": ep,
                "turns_count": turns_count,
                "rubrics_status": rubrics_status,
                "display_rank": _QA_DISPLAY_RANK.get(p["id"], len(_QA_DISPLAY_RANK)),
            }
            probe_items.append(probe_rec)
            probe_refs.append({
                "probe_id": p["id"],
                "kind": p["kind"],
                "effective_topic": eff_t,
                "is_routed": eff_t != topic_id,
                "question": p["question"],
            })

        idx_meta = {
            "node_id": nid,
            "topic": topic_id,
            "bucket": bucket,
            "epoch": ep,
            "path": entry["path"],
            "title": node["title"],
            "summary": node.get("summary", ""),
            "goal": entry.get("goal", ""),
            "tags": list(node.get("tags") or []),
            "keywords": list(node.get("keywords") or []),
            "rubrics_status": rubrics_status,
            "turns_count": turns_count,
            "est_tokens": est_tok,
            "probe_count": len(probe_refs),
            "in_session_noise_count": len(node.get("in_session_noise") or []),
            "history_links": list(node.get("history_links") or []),
        }
        node_index_items.append(idx_meta)

        node_payload = {
            **idx_meta,
            "schema_version": "1.0",
            "conclusions": list(node.get("conclusions") or []),
            "reusable_experience": list(node.get("reusable_experience") or []),
            "in_session_noise": list(node.get("in_session_noise") or []),
            "resource": node["resource"],
            "probes": probe_refs,
        }
        (out_dir / "nodes" / f"{_safe_shard_stem(nid)}.json").write_text(
            json.dumps(node_payload, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        node_files_written += 1

    for tid, tcfg in tree["topics"].items():
        for entry in tcfg.get("rubrics", []):
            _write_node_shard(entry=entry, node=rubric_nodes[entry["id"]], topic_id=tid, bucket="rubrics")
        for entry in tcfg.get("no_rubrics", []):
            _write_node_shard(entry=entry, node=no_rubric_nodes[entry["id"]], topic_id=tid, bucket="no-rubrics")
    for entry in tree.get("mixed", []):
        _write_node_shard(entry=entry, node=mixed_nodes[entry["id"]], topic_id="mixed", bucket="mixed")

    probe_items.sort(key=lambda r: (topic_rank.get(r["effective_topic"], 99), r["source_pool"] != "rubrics", r["display_rank"]))

    # Build board summaries, per-probe QA shards, and pure-JSON whitebox shards
    manifest_boards: list[dict] = []
    qa_shards_written = 0
    whitebox_written = 0

    for board in boards:
        bid = board["board_id"]
        rep = board["report"]
        meta = rep.get("meta", {})
        mix = rep.get("mix_plan", {})
        results = rep.get("results", [])
        b_dir = out_dir / "boards" / _safe_shard_stem(bid)
        qa_dir = b_dir / "qa"
        qa_dir.mkdir(parents=True, exist_ok=True)

        bm25_comp = _bm25_companion(board, boards)
        q_in_toks = _board_q_toks(results)

        wb_payload = _build_whitebox_board_payload(board)
        has_wb = wb_payload is not None
        if wb_payload is not None:
            (b_dir / "whitebox.json").write_text(
                json.dumps(wb_payload, ensure_ascii=False, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            whitebox_written += 1

        compact_results: list[dict] = []
        for r in results:
            wb = r.get("whitebox_audit") or {}
            compact_results.append({
                "adapter": r.get("adapter"),
                "eval_llm": r.get("eval_llm") or f"{meta.get('answer_provider', '')}/{meta.get('answer_model', '')}",
                "scores": r.get("scores") or {},
                "topic_matrix": r.get("topic_matrix"),
                "mixed_summary": r.get("mixed_summary"),
                "coding_balance_check": r.get("coding_balance_check"),
                "performance": _board_perf(r, q_in_toks),
                "whitebox_summary": {
                    "total_files": len(wb.get("stored_files_full") or wb.get("stored_files") or []),
                    "n_noise_write": wb.get("n_noise_write"),
                    "n_intra_noise_write": wb.get("n_intra_noise_write"),
                    "leaked_no_rubrics_ids": wb.get("leaked_no_rubrics_ids") or [],
                    "leaked_in_session_noise_ids": wb.get("leaked_in_session_noise_ids") or [],
                    "coding_rubrics_captured": bool(wb.get("coding_rubrics_captured")),
                    "audit_summary": wb.get("audit_summary", ""),
                },
            })

        raw_probe_order = [p["probe_id"] for p in results[0].get("probes", [])] if results else []
        probe_order = [
            pid
            for _, pid in sorted(
                enumerate(raw_probe_order),
                key=lambda item: (_QA_DISPLAY_RANK.get(item[1], len(_QA_DISPLAY_RANK)), item[0]),
            )
        ]
        probe_maps = [{p["probe_id"]: p for p in r.get("probes", [])} for r in results]
        qa_index_items: list[dict] = []

        for pid in probe_order:
            ref = probe_maps[0][pid]
            probe_topic = ref.get("topic") or (
                "coding" if pid.startswith("ERR-") else ("storytalk" if board["topic"] == "storytalk" else board["topic"])
            )
            answers_list: list[dict] = []
            qa_scores_map: dict[str, dict] = {}
            mem_scores: list[float] = []

            for r, pmap in zip(results, probe_maps, strict=True):
                pr = pmap.get(pid)
                if not pr:
                    continue
                aname = str(r.get("adapter") or "")
                sc_val = float(pr.get("score", 0.0))
                if aname not in ("no-memory", "full-history", "oracle"):
                    mem_scores.append(sc_val)
                qa_scores_map[aname] = {
                    "score": sc_val,
                    "strict_pass": bool(pr.get("strict_pass")),
                    "retrieved_chunks_count": int(pr.get("retrieved_chunks_count") or 0),
                    "leaked_retrieval_terms": list(pr.get("leaked_retrieval_terms") or []),
                }
                answers_list.append({
                    "adapter": aname,
                    "eval_llm": r.get("eval_llm") or f"{meta.get('answer_provider', '')}/{meta.get('answer_model', '')}",
                    "score": sc_val,
                    "strict_pass": bool(pr.get("strict_pass")),
                    "any_must_not_violation": bool(pr.get("any_must_not_violation")),
                    "reason": pr.get("reason", ""),
                    "answer": pr.get("answer", ""),
                    "retrieved_chunks_count": int(pr.get("retrieved_chunks_count") or 0),
                    "raw_retrieved_chunks_count": int(pr.get("raw_retrieved_chunks_count") or pr.get("retrieved_chunks_count") or 0),
                    "retrieve_latency_ms": pr.get("retrieve_latency_ms"),
                    "answer_latency_ms": pr.get("answer_latency_ms"),
                    "answer_usage": pr.get("answer_usage"),
                    "leaked_retrieval_terms": list(pr.get("leaked_retrieval_terms") or []),
                    "leaked_in_topic_terms": list(pr.get("leaked_in_topic_terms") or []),
                    "retrieved_sources": list(pr.get("retrieved_sources") or []),
                })

            has_gap = bool(mem_scores and (max(mem_scores) - min(mem_scores) > 0.01 or min(mem_scores) < 0.99))
            qa_index_items.append({
                "probe_id": pid,
                "topic": probe_topic,
                "kind": ref.get("kind", "explicit"),
                "node_id": ref.get("node_id", ""),
                "question": ref.get("question", ""),
                "has_gap": has_gap,
                "adapters": qa_scores_map,
            })
            qa_shard = {
                "schema_version": "1.0",
                "board_id": bid,
                "probe_id": pid,
                "topic": probe_topic,
                "kind": ref.get("kind", "explicit"),
                "node_id": ref.get("node_id", ""),
                "question": ref.get("question", ""),
                "has_gap": has_gap,
                "answers": answers_list,
            }
            (qa_dir / f"{_safe_shard_stem(pid)}.json").write_text(
                json.dumps(qa_shard, ensure_ascii=False, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            qa_shards_written += 1

        (b_dir / "qa-index.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.0",
                    "board_id": bid,
                    "probe_count": len(qa_index_items),
                    "probes": qa_index_items,
                },
                ensure_ascii=False,
                separators=(",", ":"),
            ) + "\n",
            encoding="utf-8",
        )

        summary_payload = {
            "schema_version": "1.0",
            "board_id": bid,
            "version": board["version"],
            "label": board["label"],
            "topic": board["topic"],
            "dir_rel": board["dir_rel"],
            "report_name": board["report_name"],
            "bm25_companion_board_id": bm25_comp["board_id"] if bm25_comp else None,
            "meta": meta,
            "mix_plan": mix,
            "results": compact_results,
        }
        (b_dir / "summary.json").write_text(
            json.dumps(summary_payload, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )

        manifest_boards.append({
            "board_id": bid,
            "version": board["version"],
            "label": board["label"],
            "topic": board["topic"],
            "dir_rel": board["dir_rel"],
            "report_name": board["report_name"],
            "report_prefix": board.get("report_prefix") or board["topic"],
            "answer_provider": meta.get("answer_provider", ""),
            "answer_model": meta.get("answer_model", ""),
            "max_recall_tokens": int(meta.get("max_recall_tokens") or 0),
            "target_epoch": meta.get("target_epoch"),
            "bm25_companion_board_id": bm25_comp["board_id"] if bm25_comp else None,
            "adapter_count": len(results),
            "probe_count": len(qa_index_items),
            "capabilities": {
                "topic_matrix": any(bool(r.get("topic_matrix")) for r in results),
                "mixed_summary": any(isinstance(r.get("mixed_summary"), dict) for r in results),
                "mix_health": isinstance(mix.get("mix_health"), dict),
                "whitebox": has_wb,
                "qa": bool(qa_index_items),
            },
        })

    topic_descriptors: list[dict] = []
    for tid, tcfg in tree["topics"].items():
        eval_probes = [p for p in probe_items if p["effective_topic"] == tid]
        auth_probes = [p for p in probe_items if p["source_topic"] == tid]
        topic_descriptors.append({
            "id": tid,
            "label": topic_display_name(tid),
            "name": tcfg["name"],
            "description": tcfg.get("description", ""),
            "kind": "vertical",
            "rubrics_nodes": len(tcfg.get("rubrics", [])),
            "no_rubrics_nodes": len(tcfg.get("no_rubrics", [])),
            "authored_probes": len(auth_probes),
            "evaluated_probes": len(eval_probes),
            "explicit_probes": sum(1 for p in eval_probes if p["kind"] == "explicit"),
            "implicit_probes": sum(1 for p in eval_probes if p["kind"] == "implicit"),
        })
    mixed_eval_probes = [p for p in probe_items if p["effective_topic"] == "mixed"]
    mixed_auth_probes = [p for p in probe_items if p["source_pool"] == "mixed"]
    topic_descriptors.append({
        "id": "mixed",
        "label": topic_display_name("mixed"),
        "name": "Mixed（第三池 · 混杂长会话）",
        "description": "独立于垂直 Topic 与 no-rubrics 之外的第三池，专门承接情况 C（不可拆分跨线高噪长对话）。",
        "kind": "pool",
        "nodes": len(tree.get("mixed", [])),
        "in_session_noise_items": sum(len(mixed_nodes[e["id"]].get("in_session_noise") or []) for e in tree.get("mixed", [])),
        "authored_probes": len(mixed_auth_probes),
        "evaluated_probes": len(mixed_eval_probes),
        "explicit_probes": sum(1 for p in mixed_eval_probes if p["kind"] == "explicit"),
        "implicit_probes": sum(1 for p in mixed_eval_probes if p["kind"] == "implicit"),
    })

    card_info = load_json(ROOT / tree["companion_card"])
    active_r = sum(1 for n in node_index_items if n["bucket"] == "rubrics" and n["rubrics_status"] != "pending")
    pending_r = sum(1 for n in node_index_items if n["bucket"] == "rubrics" and n["rubrics_status"] == "pending")
    manifest = {
        "schema_version": "1.0",
        "bench_name": tree.get("name", "Companion Memory Benchmark Tree"),
        "target": tree.get("target", ""),
        "companion_card_note": card_info.get("note", ""),
        "rules": tree.get("rules", {}),
        "epochs": tree.get("epochs", []),
        "topics": topic_descriptors,
        "totals": {
            "vertical_topics": len(tree["topics"]),
            "active_rubrics_nodes": active_r,
            "pending_rubrics_nodes": pending_r,
            "no_rubrics_nodes": len(no_rubric_nodes),
            "mixed_nodes": len(mixed_nodes),
            "sessions_in_tree": len(node_index_items),
            "total_probes": len(probe_items),
            "explicit_probes": sum(1 for p in probe_items if p["kind"] == "explicit"),
            "implicit_probes": sum(1 for p in probe_items if p["kind"] == "implicit"),
        },
        "boards": manifest_boards,
    }

    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "probes.json").write_text(
        json.dumps({"schema_version": "1.0", "count": len(probe_items), "probes": probe_items}, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (out_dir / "nodes-index.json").write_text(
        json.dumps({"schema_version": "1.0", "count": len(node_index_items), "nodes": node_index_items}, ensure_ascii=False, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )

    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*.json"))
    try:
        disp_dir = out_dir.relative_to(ROOT).as_posix()
    except ValueError:
        disp_dir = str(out_dir)
    print(
        f"EXPORTED: {disp_dir} ({node_files_written} nodes, {len(probe_items)} probes, "
        f"{len(manifest_boards)} boards, {qa_shards_written} qa shards, {whitebox_written} whitebox shards, "
        f"{total_bytes / (1024 * 1024):.2f} MB)"
    )
    return {
        "nodes": node_files_written,
        "probes": len(probe_items),
        "boards": len(manifest_boards),
        "qa_shards": qa_shards_written,
        "whitebox_shards": whitebox_written,
        "total_bytes": total_bytes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--render", action="store_true", help="Render docs/storytalk.html and docs/coding.html from bench/tree.json")
    parser.add_argument("--check", action="store_true", help="With --render, fail if docs/storytalk.html or docs/coding.html is stale")
    parser.add_argument("--build-replay", action="store_true", help="Write mixed replay bundle to bench/generated/")
    parser.add_argument("--export-site-data", action="store_true", help="Export decoupled JSON shards to site/public/data/ (or --site-data-dir)")
    parser.add_argument("--site-data-dir", type=Path, default=ROOT / "site" / "public" / "data", help="Output directory for --export-site-data")
    args = parser.parse_args()
    tree, rubric_nodes, no_rubric_nodes, mixed_nodes = validate_tree()

    if args.render:
        boards = discover_result_boards()
        wb_html, wb_shards = render_whitebox_bundle(boards)
        targets = [
            (DOCS / "probes.html", render_probes_index_html(tree, rubric_nodes, mixed_nodes)),
            (DOCS / "storytalk.html", render_storytalk_html(tree, rubric_nodes, no_rubric_nodes)),
            (DOCS / "coding.html", render_coding_html(tree, rubric_nodes, no_rubric_nodes)),
            (DOCS / "music.html", render_music_html(tree, rubric_nodes, no_rubric_nodes)),
            (DOCS / "mixed.html", render_mixed_html(tree, rubric_nodes, no_rubric_nodes, mixed_nodes)),
            (DOCS / "leaderboard.html", render_leaderboard_html(boards)),
            (DOCS / "protocol.html", render_protocol_html(tree, rubric_nodes)),
            (DOCS / "qa-compare.html", render_qa_compare_html(boards)),
            (DOCS / "whitebox.html", wb_html),
            *wb_shards,
        ]
        for out_path, rendered in targets:
            rel_out = out_path.relative_to(ROOT).as_posix()
            if args.check:
                current = out_path.read_text(encoding="utf-8") if out_path.is_file() else None
                if current != rendered:
                    fail(f"{rel_out} is out of date; run python scripts/check_bench.py --render")
                print(f"PASS: {rel_out} is up to date")
            else:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(rendered, encoding="utf-8", newline="\n")
                print(f"RENDERED: {rel_out}")

    if args.build_replay:
        build_replay(tree, rubric_nodes, no_rubric_nodes, mixed_nodes)

    if args.export_site_data:
        boards = discover_result_boards()
        export_site_data(tree, rubric_nodes, no_rubric_nodes, mixed_nodes, boards, args.site_data_dir)


if __name__ == "__main__":
    main()
