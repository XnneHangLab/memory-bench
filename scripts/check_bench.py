"""Validate the symmetric Topic/Rubrics Bench tree; optionally build replay bundles or export sharded site JSON.

Usage:
  python scripts/check_bench.py                   # validate bench/tree.json and every bench/topics/** & bench/mixed/** JSON
  python scripts/check_bench.py --build-replay    # also build deterministic mixed replay bundle in bench/generated/
  python scripts/check_bench.py --export-site-data  # export decoupled JSON shards to site/public/data/
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapters.base import estimate_tokens  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
TOPICS_DIR = BENCH / "topics"
MIXED_DIR = BENCH / "mixed"
RESULTS_DIR = BENCH / "results"
TREE_PATH = BENCH / "tree.json"
VALID_ROLES = {"user", "assistant", "toolResult", "custom_message"}
VALID_PROBE_KINDS = {"explicit", "implicit"}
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
            elif vdir.name.endswith("-always-retrieve"):
                track_tag = "memu-py 关意图路由消融 · 实验"
                base_ver = vdir.name
            elif vdir.name.endswith("-pure-rag"):
                track_tag = "memu-py 纯 RAG 消融 · 实验"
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


def _bm25_companion(board: dict, boards: list[dict]) -> dict | None:
    meta = board["report"]["meta"]
    version = meta.get("bm25_companion_version", f"{board['version']}-bm25")
    return next((b for b in boards if b["version"] == version and b["topic"] == board["topic"]
                 and b["report"]["meta"].get("bundle_sha256") == meta.get("bundle_sha256")), None)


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


_WHITEBOX_ADAPTER_META = {
    "memu": ("memU", "分域 Markdown 文件树"),
    "memu-py": ("memu-py", "旧版 MemoryService 分类 + 原子事实"),
    "hindsight": ("Hindsight", "实体关联图 + 三层单元"),
    "mem0": ("Mem0", "会话时间线 × 原子事实流"),
    "memsearch": ("MemSearch", "Markdown 原文 + Milvus Lite"),
    "lcm-x": ("LCM-X", "无损原文 + 摘要 DAG"),
    "mirix": ("MIRIX", "六组件多智能体记忆库"),
}

_GENERIC_ENTITY_SKIP = {"用户", "助手", "user", "assistant", "agent", "ai"}


def _match_schedule_item(name: str, sched_by_node: dict[str, dict]) -> dict | None:
    cleaned = re.sub(r"_#segment_\d+$", "", name)
    for cand in (name, cleaned):
        if cand in sched_by_node:
            return sched_by_node[cand]
        m = re.match(r"^\d+_(.+)$", cand)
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
    parser.add_argument("--build-replay", action="store_true", help="Write mixed replay bundle to bench/generated/")
    parser.add_argument("--export-site-data", action="store_true", help="Export decoupled JSON shards to site/public/data/ (or --site-data-dir)")
    parser.add_argument("--site-data-dir", type=Path, default=ROOT / "site" / "public" / "data", help="Output directory for --export-site-data")
    args = parser.parse_args()
    tree, rubric_nodes, no_rubric_nodes, mixed_nodes = validate_tree()

    if args.build_replay:
        build_replay(tree, rubric_nodes, no_rubric_nodes, mixed_nodes)

    if args.export_site_data:
        boards = discover_result_boards()
        export_site_data(tree, rubric_nodes, no_rubric_nodes, mixed_nodes, boards, args.site_data_dir)


if __name__ == "__main__":
    main()
