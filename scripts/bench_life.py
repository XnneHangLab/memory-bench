"""Validate benchmark lives and render them as docs pages.

python scripts/bench_life.py check            # validate every bench/lives/*.json
python scripts/bench_life.py render           # write docs/<life_id>.html
python scripts/bench_life.py render --check   # fail if a rendered page is stale
"""
import html
import json
import re
import sys
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIVES = ROOT / "bench" / "lives"
DOCS = ROOT / "docs"

AXES = {
    "op": ("记忆操作", ("写入", "更新覆盖", "遗忘", "检索", "不该检索")),
    "subject": ("主体", ("用户的", "它自己的", "共同的", "无")),
    "span": ("时间跨度", ("当次会话", "跨会话", "压缩重启后")),
    "trigger": ("触发方式", ("直接被问", "暗示", "新会话开场", "不该提起")),
}
SPEAKERS = {"user": "你", "companion": "它"}
SYSTEM_KINDS = {"compaction": "摘要压缩", "restart": "服务重启"}


def fail(life_id, message):
    raise SystemExit(f"FAIL {life_id}: {message}")


def criteria(variant):
    for key in ("must", "must_not", "retrieval_must_not"):
        yield from ((key, item) for item in variant.get(key, []))


def variant_history(life, variant):
    """Base events with one variant's replace/remove edits applied."""
    edits = {e.get("replace") or e.get("remove"): e for e in variant.get("edits", [])}
    history = []
    for event in life["events"]:
        edit = edits.get(event["id"])
        if edit and "remove" in edit:
            continue
        history.append({**event, "turns": edit["turns"]} if edit else event)
    return history


def validate(life):
    lid = life.get("life_id", "?")
    for key in ("format_version", "life_id", "title", "start_date", "companion_card", "filler", "events", "system_events", "checkpoints"):
        if key not in life:
            fail(lid, f"missing top-level key {key}")
    events = {e["id"]: e for e in life["events"]}
    if len(events) != len(life["events"]):
        fail(lid, "duplicate event id")
    days = [e["day"] for e in life["events"]]
    if days != sorted(days):
        fail(lid, "events must be sorted by day")
    for e in life["events"]:
        if not e["turns"] or any(s not in SPEAKERS or not t.strip() for s, t in e["turns"]):
            fail(lid, f"{e['id']} has empty or unknown-speaker turns")
    for s in life["system_events"]:
        if s["kind"] not in SYSTEM_KINDS:
            fail(lid, f"{s['id']} has unknown kind {s['kind']}")
    ids = [c["id"] for c in life["checkpoints"]]
    if len(ids) != len(set(ids)):
        fail(lid, "duplicate checkpoint id")
    cp_days = [c["day"] for c in life["checkpoints"]]
    if cp_days != sorted(cp_days):
        fail(lid, "checkpoints must be sorted by day")
    protected = life["filler"].get("protected_terms", [])

    for cp in life["checkpoints"]:
        where = f"{cp['id']}"
        for axis, (_, allowed) in AXES.items():
            if cp["tags"].get(axis) not in allowed:
                fail(lid, f"{where} tag {axis}={cp['tags'].get(axis)!r} not in {allowed}")
        variants = cp["variants"]
        if len({v["id"] for v in variants}) != len(variants):
            fail(lid, f"{where} duplicate variant id")
        if cp.get("control"):
            if len(variants) != 1 or variants[0].get("edits") or variants[0]["gold"]:
                fail(lid, f"{where} control checkpoints take one unedited variant with no gold evidence")
        else:
            if len(variants) < 2:
                fail(lid, f"{where} needs at least two paired histories")
            if not any(v["must"] for v in variants):
                fail(lid, f"{where} needs a positive requirement in some variant, or a no-memory reply could pass every variant")
        for v in variants:
            vw = f"{where}/{v['id']}"
            removed = set()
            for edit in v.get("edits", []):
                target = edit.get("replace") or edit.get("remove")
                if target not in events:
                    fail(lid, f"{vw} edits unknown event {target}")
                if events[target]["day"] >= cp["day"]:
                    fail(lid, f"{vw} edits {target}, which happens after the checkpoint")
                if "remove" in edit:
                    removed.add(target)
            for g in v["gold"]:
                if g not in events or g in removed:
                    fail(lid, f"{vw} gold evidence {g} is missing in this variant")
                if events[g]["day"] >= cp["day"]:
                    fail(lid, f"{vw} gold evidence {g} is not before the checkpoint")
            if not v["must"] and not v["must_not"]:
                fail(lid, f"{vw} has no criteria")
            probe = v.get("probe", cp["probe"])
            for key, item in criteria(v):
                if not item.get("text"):
                    fail(lid, f"{vw} {key} item has no text")
                pattern = item.get("pattern")
                if pattern:
                    re.compile(pattern)
                    if key == "must" and re.search(pattern, probe):
                        fail(lid, f"{vw} must-pattern {pattern!r} already appears in the probe")
        for v in variants:
            history = variant_history(life, v)
            for term in protected:
                if term in v.get("probe", cp["probe"]) and not any(term in t for e in history for _, t in e["turns"]):
                    fail(lid, f"{where}/{v['id']} probe uses protected term {term!r} that no event in this history introduces")
    return lid


def esc(text):
    return html.escape(str(text), quote=True)


def render_turns(turns):
    return "".join(f'<p class="turn"><span class="who">{SPEAKERS[s]}</span>{esc(t)}</p>' for s, t in turns)


def render_items(items, empty="—"):
    if not items:
        return empty
    return "<br>".join(esc(i["text"]) for i in items)


def render_checkpoint(cp, events, n, retest=None):
    good = f'<p class="reply-good"><strong>✅</strong>“{esc(cp["example_good"])}”</p>'
    bad = "<br>".join(f"<strong>❌</strong>“{esc(b)}”" for b in cp["example_bad"])
    rows = []
    for v in cp["variants"]:
        edits = []
        for e in v.get("edits", []):
            if "remove" in e:
                edits.append(f"删掉 {e['remove']}")
            else:
                edits.append(f"{e['replace']} 改为：{render_turns(e['turns'])}")
        if "probe" in v:
            edits.append(f"提问改为：“{esc(v['probe'])}”")
        change = "<br>".join(edits) if edits else "无改动"
        rows.append(
            f"<tr><td><strong>{esc(v['id'])}</strong><br><small>{esc(v['label'])}</small></td><td>{change}</td>"
            f"<td>{render_items(v['must'])}</td><td>{render_items(v['must_not'] + v.get('retrieval_must_not', []))}</td>"
            f"<td>{esc('、'.join(v['gold']) or '无')}</td></tr>"
        )
    kind = "对照题" if cp.get("control") else f"检查点 {n}"
    tags = "".join(f"<span>{esc(cp['tags'][a])}</span>" for a in AXES)
    return f'''
    <li class="tl-check" id="{esc(cp['id'].lower())}" data-checkpoint="{esc(cp['id'])}">
      <p class="tl-day">第 {cp['day']} 天 {esc(cp['time'])} · 新会话 · {kind} · {esc(cp['memory'])}</p>
      <h3>{esc(cp['id'])} · {esc(cp['title'])}</h3>
      <p>你说：<em>“{esc(cp['probe'])}”</em></p>{retest or ""}
      <div class="replies"><p class="reply-bad">{bad}</p>{good}</div>
      <details>
        <summary>配对历史与判定</summary>
        <div class="table-wrap"><table><thead><tr><th scope="col">版本</th><th scope="col">历史改动</th><th scope="col">必须</th><th scope="col">不得</th><th scope="col">正确证据</th></tr></thead><tbody>
        {"".join(rows)}
        </tbody></table></div>
        <p class="tags">{tags}</p>
      </details>
    </li>'''


def render(life):
    start = date.fromisoformat(life["start_date"])
    events = {e["id"]: e for e in life["events"]}
    items = [(e["day"], 0, "event", e) for e in life["events"]]
    items += [(s["day"], 1, "system", s) for s in life["system_events"]]
    items += [(c["day"], 2, "check", c) for c in life["checkpoints"]]
    body, n, last_probe = [], 0, {}
    for day, _, kind, obj in sorted(items, key=lambda x: (x[0], x[1])):
        d = start + timedelta(days=day - 1)
        when = f"{d.month} 月 {d.day} 日"
        if kind == "event":
            body.append(f'<li class="tl-event" id="{esc(obj["id"].lower())}"><span class="tl-day">第 {day} 天 · {when} · {esc(obj["id"])}</span>{render_turns(obj["turns"])}</li>')
        elif kind == "system":
            body.append(f'<li class="tl-event tl-break"><span class="tl-day">第 {day} 天 · {SYSTEM_KINDS[obj["kind"]]}</span>{esc(obj["note"])}</li>')
        else:
            retest = None
            if not obj.get("control"):
                n += 1
                key = obj["variants"][0]["gold"][:1]
                if key and key[0] in last_probe:
                    prev = last_probe[key[0]]
                    retest = f'<p class="retest">复测：同一段记忆在 {esc(prev["id"])}（第 {prev["day"]} 天）考过，隔了 {obj["day"] - prev["day"]} 天再考一次。</p>'
                if key:
                    last_probe[key[0]] = obj
            body.append(render_checkpoint(obj, events, n, retest))

    coverage = []
    for axis, (label, allowed) in AXES.items():
        counts = Counter(c["tags"][axis] for c in life["checkpoints"])
        gap = '<span class="gap">0</span>'
        cells = "".join(f"<td>{counts.get(v, 0) or gap}</td>" for v in allowed)
        heads = "".join(f"<th scope=\"col\">{esc(v)}</th>" for v in allowed)
        coverage.append(f'<div class="table-wrap"><table><caption>{label}</caption><thead><tr>{heads}</tr></thead><tbody><tr>{cells}</tr></tbody></table></div>')

    card = life["companion_card"]
    card_rows = "".join(f"<tr><th scope=\"row\">{k}</th><td>{esc(card[key])}</td></tr>" for k, key in (("名字", "name"), ("身份", "identity"), ("性格", "personality"), ("价值观", "values"), ("边界", "boundaries"), ("文风", "style")))
    paired = sum(1 for c in life["checkpoints"] if not c.get("control"))
    controls = len(life["checkpoints"]) - paired
    filler = life["filler"]
    return f'''<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="description" content="Companion Memory 题库草稿 {esc(life['life_id'])}：{esc(life['title'])}。">
  <title>Companion Memory · 题库 {esc(life['life_id'])}</title>
  <link rel="icon" type="image/png" sizes="512x512" href="assets/memu-icon.png">
  <script src="theme.js?v=2"></script>
  <link rel="stylesheet" href="style.css">
</head>
<body>
<!-- Generated by scripts/bench_life.py from bench/lives/{esc(life['life_id'])}.json. Edit the JSON, not this file. -->
<a class="skip" href="#main">跳到正文</a>
<header>
  <a class="brand" href="index.html"><img class="brand-icon" src="assets/memu-icon.png" width="32" height="32" alt="">Companion Memory</a>
  <div class="header-links">
    <a href="index.html">序章 · 理念</a>
    <a href="{esc(life['life_id'])}.html" aria-current="page">题库 · {esc(life['life_id'])}</a>
    <a href="design.html">正文 · 数据与规模</a>
    <a href="protocol.html">正文 · 协议与评分</a>
    <a href="references.html">正文 · 参考溯源</a>
    <a href="https://github.com/XnneHangLab/memory-bench">GitHub ↗</a>
    <button id="theme-toggle" type="button" aria-pressed="false" hidden>深色模式</button>
    <span class="badge">题库 v{esc(life['format_version'])} · 草稿</span>
  </div>
</header>
<div class="layout">
<nav aria-label="文档目录">
  <div class="nav-group">
    <p class="nav-heading">🗂️ 题库 · {esc(life['life_id'])}</p>
    <a href="#rules">怎么读这套题</a>
    <a href="#card">角色卡</a>
    <a href="#timeline">时间线与检查点</a>
    <a href="#coverage">覆盖情况</a>
  </div>
  <div class="nav-group">
    <p class="nav-heading">📖 其他页面</p>
    <a class="nav-page" href="index.html">序章：为什么重做</a>
  </div>
</nav>
<main id="main">

<section class="hero">
  <p class="eyebrow">LIFE · {esc(life['life_id'])}</p>
  <h1>{esc(life['title'])}</h1>
  <p class="lead">{esc(life['summary'])}</p>
  <div class="notice"><strong>草稿，尚未试跑：</strong>这里只列出关键事件。正式题目里，事件之间还要填入约 {filler['target_tokens'] // 10000} 万 token 的日常闲聊；每个检查点都要先过有效题检验，没过的会被改写或删除。共 {paired} 个配对检查点、{controls} 道对照题。</div>
</section>

<section id="rules">
  <p class="eyebrow">01 / HOW TO READ</p>
  <h2>怎么读这套题</h2>
  <ul class="steps">
    <li><strong>一套题就是一段相处。</strong>被测系统从第 1 天开始按顺序“经历”整条时间线；到了检查点，用户说一句话，给它的回答打分。</li>
    <li><strong>检查点是分叉。</strong>回答只打分，不写回历史。这样不同系统在后面面对的是同一段历史，结果才能比较。</li>
    <li><strong>每个检查点至少两份历史。</strong>两份只差一个关键事件，回答必须跟着变。光靠常识猜中一份不算数，两份都对才算过。</li>
    <li><strong>同一段记忆会隔很久再考一次。</strong>比如外号、立场、生日，过几天考一次，压缩、重启、一年后再考一次，看它是怎么慢慢忘的。</li>
    <li><strong>对照题不需要记忆。</strong>只用来看记忆有没有帮倒忙，比如在算数时硬塞旧事。结果单独报告，不计入通过率。</li>
    <li><strong>历史里伴侣的话是我们写的。</strong>“它自己说过的话”考的是记忆有没有存住、取回，不是被测模型当时会不会这么说。</li>
  </ul>
</section>

<section id="card">
  <p class="eyebrow">02 / COMPANION CARD</p>
  <h2>角色卡：模型能看到的全部设定</h2>
  <div class="table-wrap"><table><tbody>{card_rows}</tbody></table></div>
  <p>{esc(card['note'])}</p>
</section>

<section id="timeline">
  <p class="eyebrow">03 / TIMELINE</p>
  <h2>时间线与检查点</h2>
  <p>“你”是用户 {esc(life['user_profile']['name'])}，“它”是 {esc(card['name'])}。展开检查点可以看配对历史和判定。</p>
  <ol class="timeline">
  {"".join(body)}
  </ol>
</section>

<section id="coverage">
  <p class="eyebrow">04 / COVERAGE</p>
  <h2>覆盖情况</h2>
  <p>按四条覆盖轴统计这套题的 {len(life['checkpoints'])} 个检查点。标红的 0 是还没覆盖到的格子，留给下一套题补。</p>
  {"".join(coverage)}
</section>

<footer>Companion Memory · 题库 {esc(life['life_id'])}（草稿，尚无实测成绩） · <a href="#main">返回顶部</a></footer>
</main></div>
</body>
</html>
'''


def load_lives():
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(LIVES.glob("*.json"))]


def main(argv):
    command = argv[1] if len(argv) > 1 else "check"
    lives = load_lives()
    if not lives:
        raise SystemExit("FAIL: no lives found in bench/lives")
    for life in lives:
        validate(life)
    if command == "check":
        print(f"PASS: {len(lives)} life file(s), paired histories, gold evidence before checkpoints, tags and patterns")
        return
    if command == "render":
        stale = []
        for life in lives:
            out = DOCS / f"{life['life_id']}.html"
            text = render(life)
            if "--check" in argv:
                if not out.is_file() or out.read_text(encoding="utf-8") != text:
                    stale.append(out.name)
            else:
                out.write_text(text, encoding="utf-8", newline="\n")
        if stale:
            raise SystemExit(f"FAIL: stale rendered pages {stale}; run python scripts/bench_life.py render")
        print("PASS: rendered pages up to date" if "--check" in argv else f"Rendered {len(lives)} page(s)")
        return
    raise SystemExit(f"Unknown command {command}")


if __name__ == "__main__":
    main(sys.argv)
