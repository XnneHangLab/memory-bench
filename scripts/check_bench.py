"""Validate the Memory Bench tree, StoryTalk lines, and distractor nodes; optionally build mixed replay bundles.

Usage:
  python scripts/check_bench.py                 # validate bench/tree.json and every line/distractor JSON
  python scripts/check_bench.py --build-replay  # also build deterministic mixed replay bundles in bench/generated/
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
TREE_PATH = BENCH / "tree.json"
VALID_ROLES = {"user", "assistant"}
VALID_PROBE_KINDS = {"explicit", "implicit"}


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
            if msg.get("role") not in VALID_ROLES:
                fail(f"{rel} resource[{idx}].messages[{m_idx}] invalid role {msg.get('role')!r}")
            if not isinstance(msg.get("content"), str) or not msg["content"].strip():
                fail(f"{rel} resource[{idx}].messages[{m_idx}] empty content")


def validate_tree() -> tuple[dict, dict[str, dict], dict[str, dict]]:
    if not TREE_PATH.is_file():
        fail("Missing bench/tree.json")
    tree = load_json(TREE_PATH)

    card_path = ROOT / tree.get("companion_card", "")
    if not card_path.is_file():
        fail(f"Missing companion_card {tree.get('companion_card')!r}")
    load_json(card_path)

    story_entries = tree.get("branches", {}).get("storytalk", {}).get("lines", [])
    dist_entries = tree.get("branches", {}).get("distractors", {}).get("nodes", [])
    if not story_entries:
        fail("tree.json storytalk.lines is empty")
    if not dist_entries:
        fail("tree.json distractors.nodes is empty")

    story_by_id: dict[str, dict] = {}
    declared_story_paths = set()
    total_probes = 0
    explicit_count = 0
    implicit_count = 0

    for entry in story_entries:
        rel = entry["path"]
        p = ROOT / rel
        if not p.is_file():
            fail(f"Missing storytalk file {rel}")
        declared_story_paths.add(p.resolve())
        data = load_json(p)
        if data.get("id") != entry["id"]:
            fail(f"{rel} id {data.get('id')!r} != tree id {entry['id']!r}")
        validate_resource(data, rel)

        probes = data.get("probes")
        if not isinstance(probes, list) or not probes:
            fail(f"{rel} must define at least one probe")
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
        story_by_id[entry["id"]] = data

    actual_story_files = {p.resolve() for p in (BENCH / "storytalk").glob("*.json")}
    if actual_story_files != declared_story_paths:
        extra = [str(p.relative_to(ROOT)) for p in actual_story_files - declared_story_paths]
        fail(f"Unindexed files in bench/storytalk/: {extra}")

    dist_by_id: dict[str, dict] = {}
    declared_dist_paths = set()
    for entry in dist_entries:
        rel = entry["path"]
        p = ROOT / rel
        if not p.is_file():
            fail(f"Missing distractor file {rel}")
        declared_dist_paths.add(p.resolve())
        data = load_json(p)
        if data.get("id") != entry["id"]:
            fail(f"{rel} id {data.get('id')!r} != tree id {entry['id']!r}")
        validate_resource(data, rel)
        dist_by_id[entry["id"]] = data

    actual_dist_files = {p.resolve() for p in (BENCH / "distractors").glob("*.json")}
    if actual_dist_files != declared_dist_paths:
        extra = [str(p.relative_to(ROOT)) for p in actual_dist_files - declared_dist_paths]
        fail(f"Unindexed files in bench/distractors/: {extra}")

    for preset_name, preset in tree.get("replay_presets", {}).items():
        for did in preset.get("distractor_ids", []):
            if did not in dist_by_id:
                fail(f"replay_presets.{preset_name} references unknown distractor {did!r}")

    print(
        f"PASS: {len(story_by_id)} storytalk lines, {len(dist_by_id)} distractors, "
        f"{total_probes} probes (explicit={explicit_count}, implicit={implicit_count})"
    )
    return tree, story_by_id, dist_by_id


def build_replay(tree: dict, story_by_id: dict[str, dict], dist_by_id: dict[str, dict]) -> None:
    out_dir = BENCH / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)
    presets = tree.get("replay_presets", {})

    # High-contamination full suite: interleave all 8 storytalk lines with all distractors
    high_dists = [dist_by_id[d] for d in presets["high_contamination"]["distractor_ids"]]
    sessions = []
    probes = []
    d_idx = 0
    for line_entry in tree["branches"]["storytalk"]["lines"]:
        line = story_by_id[line_entry["id"]]
        for s in line["resource"]:
            sessions.append({
                "session_index": len(sessions) + 1,
                "source_type": "storytalk",
                "source_id": line["id"],
                "messages": s["messages"],
            })
        story_end_idx = len(sessions)
        for p in line["probes"]:
            probes.append({
                "line_id": line["id"],
                **p,
                "after_replay_session": story_end_idx,
            })
        if d_idx < len(high_dists):
            dist = high_dists[d_idx]
            d_idx += 1
            for s in dist["resource"]:
                sessions.append({
                    "session_index": len(sessions) + 1,
                    "source_type": "distractor",
                    "source_id": dist["id"],
                    "kind": dist.get("kind"),
                    "should_memorize": dist.get("should_memorize", False),
                    "messages": s["messages"],
                })
    while d_idx < len(high_dists):
        dist = high_dists[d_idx]
        d_idx += 1
        for s in dist["resource"]:
            sessions.append({
                "session_index": len(sessions) + 1,
                "source_type": "distractor",
                "source_id": dist["id"],
                "kind": dist.get("kind"),
                "should_memorize": dist.get("should_memorize", False),
                "messages": s["messages"],
            })

    bundle = {
        "preset": "high_contamination",
        "companion_card": load_json(ROOT / tree["companion_card"]),
        "sessions": sessions,
        "probes": probes,
    }
    out_file = out_dir / "storytalk-high-contamination.json"
    out_file.write_text(json.dumps(bundle, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"BUILT: {out_file.relative_to(ROOT)} ({len(sessions)} sessions, {len(probes)} probes)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-replay", action="store_true", help="Write mixed replay bundle to bench/generated/")
    args = parser.parse_args()
    tree, story_by_id, dist_by_id = validate_tree()
    if args.build_replay:
        build_replay(tree, story_by_id, dist_by_id)


if __name__ == "__main__":
    main()
