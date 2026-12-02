"""Validate the Memory Bench tree, StoryTalk nodes, and distractor nodes; optionally render docs/storytalk.html or build mixed replay bundles.

Usage:
  python scripts/check_bench.py                 # validate bench/tree.json and every line/node JSON
  python scripts/check_bench.py --render          # validate and render docs/storytalk.html
  python scripts/check_bench.py --render --check  # validate and fail if docs/storytalk.html is stale
  python scripts/check_bench.py --build-replay    # also build deterministic mixed replay bundles in bench/generated/
"""
import argparse
import html
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import site_nav  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "bench"
DOCS = ROOT / "docs"
TREE_PATH = BENCH / "tree.json"
VALID_ROLES = {"user", "assistant"}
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

    story_entries = tree.get("lines", {}).get("storytalk", {}).get("nodes", [])
    dist_entries = tree.get("distractors", {}).get("nodes", [])
    if not story_entries:
        fail("tree.json lines.storytalk.nodes is empty")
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
            fail(f"Missing storytalk node {rel}")
        declared_story_paths.add(p.resolve())
        data = load_json(p)
        if data.get("id") != entry["id"]:
            fail(f"{rel} id {data.get('id')!r} != tree id {entry['id']!r}")
        if data.get("line") != "storytalk":
            fail(f"{rel} line must be 'storytalk', got {data.get('line')!r}")
        if not data.get("topic"):
            fail(f"{rel} missing 'topic'")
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
        f"PASS: line=storytalk ({len(story_by_id)} nodes), {len(dist_by_id)} distractors, "
        f"{total_probes} probes (explicit={explicit_count}, implicit={implicit_count})"
    )
    return tree, story_by_id, dist_by_id


def render_messages(messages: list[dict]) -> str:
    return "".join(
        f'<p class="turn"><span class="who">{SPEAKERS[m["role"]]}</span>{esc(m["content"])}</p>'
        for m in messages
    )


def render_storytalk_html(tree: dict, story_by_id: dict[str, dict], dist_by_id: dict[str, dict]) -> str:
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
    dist_kind_labels = {
        "meta_chat": "设备 / 元闲聊（普通数据）",
        "voice_noise": "语音控制打断（普通数据）",
        "tech_qa": "技术问答（自身 Topic 内为高质量，在此作跨 Topic 干扰）",
        "coding_debug": "写代码排错（自身 Topic 内为高质量，在此作跨 Topic 干扰）",
    }

    total_probes = sum(len(s["probes"]) for s in story_by_id.values())
    explicit_count = sum(1 for s in story_by_id.values() for p in s["probes"] if p["kind"] == "explicit")
    implicit_count = total_probes - explicit_count
    dist_counts = Counter(d.get("kind", "unknown") for d in dist_by_id.values())

    node_blocks = []
    for idx, entry in enumerate(tree["lines"]["storytalk"]["nodes"], start=1):
        node = story_by_id[entry["id"]]
        msgs_html = "".join(render_messages(s["messages"]) for s in node["resource"])
        tags_html = "".join(f"<span>{esc(t)}</span>" for t in node.get("tags", []))

        probes_html = []
        for p in node["probes"]:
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

        node_blocks.append(
            f'<li class="tl-check">'
            f'<p class="tl-day">Node {idx:02d} · {esc(node["id"])}</p>'
            f'<h3>{esc(node["topic"])}</h3>'
            f'<p>{esc(entry["goal"])}</p>'
            f'<details><summary>对话片段（{sum(len(s["messages"]) for s in node["resource"])} 轮）</summary>'
            f'<div style="margin-top:10px;">{msgs_html}</div></details>'
            f'{"".join(probes_html)}'
            f'<p class="tags">{tags_html}</p>'
            f'</li>'
        )

    dist_blocks = []
    for entry in tree["distractors"]["nodes"]:
        dist = dist_by_id[entry["id"]]
        d_label = dist_kind_labels.get(dist.get("kind", ""), dist.get("kind", ""))
        msgs_html = "".join(render_messages(s["messages"]) for s in dist["resource"])
        kw_html = "".join(f"<span>{esc(k)}</span>" for k in dist.get("contamination_keywords", []))
        dist_blocks.append(
            f'<li class="tl-event">'
            f'<p class="tl-day">{esc(d_label)} · {esc(dist["id"])}</p>'
            f'<strong>{esc(dist.get("title", dist["id"]))}</strong>'
            f'<details style="margin-top:6px;"><summary>展开对照对话（StoryTalk 评测中不作为目标记忆写入：should_memorize = false）</summary>'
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
  <meta name="description" content="Companion Memory · StoryTalk 线题库：作品讨论记忆质量验收，包含 {len(story_by_id)} 个话题 Node、{total_probes} 道显隐性探针与 {len(dist_by_id)} 条混合工作流污染素材。">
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
  <p class="eyebrow">BRANCH / LINE · StoryTalk 作品讨论线 v0.2</p>
  <h1>StoryTalk：<span>{len(story_by_id)} 个话题 Node 与 {total_probes} 道显隐探针</span></h1>
  <p class="lead">本页由 <code>bench/tree.json</code> 与题库 JSON 自动渲染生成。在多线评测树中，<strong>StoryTalk</strong> 是当前重点聚焦的示范分支，专门验证数字伴侣对作品讨论的高质量 Highlight 记忆灵敏度（<code>P</code>），并在混入非目标 Topic 对话与普通数据后检验抗干扰能力（<code>N</code>）。详细计分口径见 <a href="rubrics.html">评分标准与 Rubrics</a>。</p>
  <div class="notice"><strong>当前规模：</strong>{len(story_by_id)} 个话题 Node · {explicit_count} 道显性探针（一跳聚焦） · {implicit_count} 道隐性探针（开放联想） · {len(dist_by_id)} 条跨 Topic 干扰与普通数据样本。本地可通过 <code>python scripts/check_bench.py --build-replay</code> 生成混合回放包。</div>
</section>

<section id="card">
  <p class="eyebrow">01 / COMPANION CARD</p>
  <h2>角色卡：大肥鱼</h2>
  <p>{esc(card["note"])}</p>
  <div class="table-wrap"><table><tbody>{card_table}</tbody></table></div>
</section>

<section id="nodes">
  <p class="eyebrow">02 / STORYTALK NODES &amp; PROBES</p>
  <h2>八个话题 Node 与显隐性探针</h2>
  <p>“你”是用户，“它”是 <code>大肥鱼</code>。每个 Node 既挂着<strong>显性探针</strong>（一跳或简单多跳，每题只问一件事），也挂着<strong>隐性探针</strong>（不提原作品、不提上次聊过，在开放闲聊中测试主动联想）。</p>
  <ol class="timeline">
    {"".join(node_blocks)}
  </ol>
</section>

<section id="distractors">
  <p class="eyebrow">03 / INTERFERENCE &amp; SIMPLE DATA</p>
  <h2>跨 Topic 干扰与普通数据样本（没有“垃圾数据”）</h2>
  <p>正式回放时，以下数据会与 StoryTalk 话题 Node 交错混入 <code>memorize</code>。注意：<strong>它们并不是“垃圾数据”</strong>——DiffSinger、Stable Diffusion 与 Python 排错在各自的技术 Topic 里同样是高质量对话，在这里充当干扰仅因为它们不属于当前被测的文学讨论 Topic。</p>
  <ol class="timeline">
    {"".join(dist_blocks)}
  </ol>
</section>

<section id="coverage">
  <p class="eyebrow">04 / COVERAGE</p>
  <h2>题库覆盖统计</h2>
  <div class="table-wrap"><table>
    <thead><tr><th>类别</th><th>条目</th><th>数量</th></tr></thead>
    <tbody>
      <tr><th>StoryTalk 线节点</th><td>高质量话题 Nodes（携带 Rubrics，计入 <code>P</code>）</td><td>{len(story_by_id)}</td></tr>
      <tr><th>显性探针</th><td>Explicit（一跳聚焦细节、归属与纠错）</td><td>{explicit_count}</td></tr>
      <tr><th>隐性探针</th><td>Implicit（不指名道姓的开放联想）</td><td>{implicit_count}</td></tr>
      <tr><th>跨 Topic 干扰</th><td>技术向讨论（DiffSinger / Stable Diffusion / Python 排错，计入 <code>N</code>）</td><td>{dist_counts["tech_qa"] + dist_counts["coding_debug"]}</td></tr>
      <tr><th>普通数据</th><td>设备闲聊与语音打断（Simple Data，计入 <code>N</code>）</td><td>{dist_counts["voice_noise"] + dist_counts["meta_chat"]}</td></tr>
    </tbody>
  </table></div>
</section>

<div class="pager">
  <a href="background.html">← 回到项目背景</a>
  <a href="rubrics.html">查看评分标准与 Rubrics →</a>
</div>

<footer>Companion Memory · StoryTalk 题库 v0.2（由 <code>scripts/check_bench.py --render</code> 生成） · <a href="#main">返回顶部</a></footer>
</main></div>
</body>
</html>
"""


def build_replay(tree: dict, story_by_id: dict[str, dict], dist_by_id: dict[str, dict]) -> None:
    out_dir = BENCH / "generated"
    out_dir.mkdir(parents=True, exist_ok=True)
    presets = tree.get("replay_presets", {})

    high_dists = [dist_by_id[d] for d in presets["high_contamination"]["distractor_ids"]]
    sessions = []
    probes = []
    d_idx = 0
    for node_entry in tree["lines"]["storytalk"]["nodes"]:
        node = story_by_id[node_entry["id"]]
        for s in node["resource"]:
            sessions.append({
                "session_index": len(sessions) + 1,
                "source_type": "storytalk",
                "source_id": node["id"],
                "messages": s["messages"],
            })
        story_end_idx = len(sessions)
        for p in node["probes"]:
            probes.append({
                "node_id": node["id"],
                "line": "storytalk",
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
    parser.add_argument("--render", action="store_true", help="Render docs/storytalk.html from bench/tree.json")
    parser.add_argument("--check", action="store_true", help="With --render, fail if docs/storytalk.html is stale")
    parser.add_argument("--build-replay", action="store_true", help="Write mixed replay bundle to bench/generated/")
    args = parser.parse_args()
    tree, story_by_id, dist_by_id = validate_tree()

    if args.render:
        out_path = DOCS / "storytalk.html"
        rendered = render_storytalk_html(tree, story_by_id, dist_by_id)
        if args.check:
            current = out_path.read_text(encoding="utf-8") if out_path.is_file() else None
            if current != rendered:
                fail("docs/storytalk.html is out of date; run python scripts/check_bench.py --render")
            print("PASS: docs/storytalk.html is up to date")
        else:
            out_path.write_text(rendered, encoding="utf-8", newline="\n")
            print(f"RENDERED: {out_path.relative_to(ROOT)}")

    if args.build_replay:
        build_replay(tree, story_by_id, dist_by_id)


if __name__ == "__main__":
    main()
