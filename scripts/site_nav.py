"""One header and sidebar for every docs page, so navigation never changes shape between pages.

python scripts/site_nav.py           # rewrite the chrome block in hand-written pages
python scripts/site_nav.py --check   # fail if any hand-written page is out of date

Hand-written pages keep their header and sidebar between the two SITE_CHROME markers.
"""
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
START, END = "<!-- SITE_CHROME:START -->", "<!-- SITE_CHROME:END -->"
HAND_WRITTEN = ("index.html", "background.html", "rubrics.html", "roadmap.html", "references.html")

SECTIONS = {
    "index.html": [("why", "三个核心矛盾"), ("stance", "四条评测底线"), ("moments", "StoryTalk 线检查点"), ("scoring", "三池评测树与三层判分")],
    "background.html": [("goal", "一句话定位与被测对象"), ("why-fail", "传统 Bench 的四堵墙"), ("tree-line", "三池 + 多线评测树"), ("probes-contamination", "显隐探针与三池抗污染"), ("calibration", "有效题底线与三层判分")],
    "probes.html": [("overview", "各 Topic 题目汇总"), ("probes-list", "全部题目与 Oracle 索引"), ("pools-map", "三池存根入口")],
    "storytalk.html": [("card", "零前置角色卡口径"), ("nodes", "rubrics/ 高质量 Node"), ("distractors", "同流其它 Topic"), ("coverage", "题库覆盖统计")],
    "coding.html": [("rubric-scope", "Coding Rubrics 定位"), ("nodes", "rubrics/ 高质量 Node"), ("no-rubrics", "no-rubrics/ 普通对照数据"), ("distractors", "同流其它 Topic"), ("coverage", "题库覆盖统计")],
    "music.html": [("rubric-scope", "Music Rubrics 定位"), ("nodes", "rubrics/ 高质量 Node"), ("no-rubrics", "no-rubrics/ 普通对照数据"), ("distractors", "同流其它 Topic"), ("coverage", "题库覆盖统计")],
    "mixed.html": [("pool-scope", "三池定位与场内噪声"), ("nodes", "mixed/ 混杂长会话 Node"), ("other-pools", "垂直 Topic 参考池"), ("coverage", "混杂池覆盖统计")],
    "rubrics.html": [("data-view", "三池数据观：无绝对垃圾"), ("highlights", "Topic 核心：Rubrics 定位"), ("pn-scoring", "双轨计分：P = 100, N = 0"), ("schema", "Rubric 结构示例")],
    "leaderboard.html": [("overview", "总榜与 Token 一览"), ("boards", "各版本详细跑分"), ("explore-bench", "延伸专页入口"), ("history", "跨版本演进总表")],
    "protocol.html": [("tracks", "单轨口径与防塞水约束"), ("baselines", "七方案接入与出厂默认"), ("session-mix", "Session 构造与混排")],
    "qa-compare.html": [("qa-compare", "同题多方案原始问答")],
    "whitebox.html": [("whitebox", "白盒记忆与 Mix 调度")],
    "roadmap.html": [("overview", "当前进度总览"), ("phases", "分阶段里程碑"), ("next", "下一阶段计划")],
    "references.html": [("scale-ref", "现有 Bench 实际在做什么"), ("our-bench", "我们的定位"), ("sharp-review", "后续 · 锐评系列视频")],
}

TOPICS_SUITE = ("probes.html", "storytalk.html", "coding.html", "music.html", "mixed.html")
TOPIC_LINKS = [
    ("probes.html", "按 Topic 查题（Probe → Oracle）"),
    ("storytalk.html", "StoryTalk · 作品讨论"),
    ("coding.html", "Coding · 工程检索"),
    ("music.html", "Music · 音乐回忆"),
    ("mixed.html", "Mixed · 混杂长会话池"),
]

LEADERBOARD_SUITE = ("leaderboard.html", "protocol.html", "qa-compare.html", "whitebox.html")
LEADERBOARD_LINKS = [
    ("leaderboard.html", "总榜视图"),
    ("qa-compare.html", "同题问答对照"),
    ("whitebox.html", "白盒记忆审计"),
    ("protocol.html", "Baseline 与混排规则"),
]


def pages():
    """(file, sidebar label, header label) in a fixed order."""
    return [
        ("index.html", "📖 序章：为什么重做", "序章"),
        ("background.html", "🧭 项目背景：我们要做什么", "项目背景"),
        ("probes.html", "🗂️ 题库：按 Topic 查题", "题库"),
        ("rubrics.html", "📐 评分标准与 Rubrics", "评分与 Rubrics"),
        ("leaderboard.html", "🏆 跑分榜：Leaderboard", "跑分榜"),
        ("roadmap.html", "🗺️ 路线图：Roadmap", "Roadmap"),
        ("references.html", "📚 Bench 参考", "Bench 参考"),
    ]


def chrome(current, badge):
    header_links, nav = [], []
    lb_active = current in LEADERBOARD_SUITE
    topic_active = current in TOPICS_SUITE
    for file, nav_label, header_label in pages():
        is_suite_parent = (
            (file == "probes.html" and topic_active)
            or (file == "leaderboard.html" and lb_active)
        )
        is_here = (file == current) or is_suite_parent
        here = ' aria-current="page"' if (file == current and not is_suite_parent) else ""
        parent_cls = " is-parent" if is_suite_parent else ""
        header_here = ' aria-current="page"' if is_here else ""
        header_links.append(f'    <a href="{file}"{header_here}>{escape(header_label)}</a>')
        nav.append(f'  <a class="nav-page{parent_cls}" href="{file}"{here}>{escape(nav_label)}</a>')
        if file == "probes.html" and topic_active:
            sub_items = []
            for t_file, t_label in TOPIC_LINKS:
                t_here = ' aria-current="page"' if t_file == current else ""
                sub_items.append(f'<a class="nav-sub-page" href="{t_file}"{t_here}>{escape(t_label)}</a>')
                if t_file == current:
                    anchors = "".join(f'<a href="#{sec_id}">{escape(sec_title)}</a>' for sec_id, sec_title in SECTIONS.get(current, []))
                    if anchors:
                        sub_items.append(f'<div class="nav-anchors">{anchors}</div>')
            nav.append('  <div class="nav-sub">' + "".join(sub_items) + "</div>")
        elif file == "leaderboard.html" and lb_active:
            sub_items = []
            for sub_f, sub_t in LEADERBOARD_LINKS:
                s_here = ' aria-current="page"' if sub_f == current else ""
                sub_items.append(f'<a class="nav-sub-page" href="{sub_f}"{s_here}>{escape(sub_t)}</a>')
                if sub_f == current:
                    anchors = "".join(
                        f'<a href="#{sec_id}">{escape(sec_title)}</a>'
                        for sec_id, sec_title in SECTIONS.get(current, [])
                        if sec_id not in ("qa-compare", "whitebox")
                    )
                    if anchors:
                        sub_items.append(f'<div class="nav-anchors">{anchors}</div>')
            nav.append('  <div class="nav-sub">' + "".join(sub_items) + "</div>")
        elif file == current:
            anchors = "".join(f'<a href="#{i}">{escape(t)}</a>' for i, t in SECTIONS[file])
            if anchors:
                nav.append(f'  <div class="nav-anchors nav-anchors-top">{anchors}</div>')
    return "\n".join([
        START,
        "<header>",
        '  <a class="brand" href="index.html"><img class="brand-icon" src="assets/memu-icon.png" width="32" height="32" alt="">Companion Memory</a>',
        '  <div class="header-links">',
        *header_links,
        '    <a href="https://github.com/XnneHangLab/memory-bench">GitHub ↗</a>',
        '    <button id="theme-toggle" type="button" aria-pressed="false" hidden>深色模式</button>',
        f'    <span class="badge">{escape(badge)}</span>',
        "  </div>",
        "</header>",
        '<div class="layout">',
        '<nav aria-label="文档目录">',
        *nav,
        "</nav>",
        END,
    ])


BADGES = {
    "index.html": "v0.7.3 · 序章",
    "background.html": "v0.7.3 · 背景规范",
    "probes.html": "v0.8 · 题目总索引",
    "storytalk.html": "v0.7.3 · StoryTalk",
    "coding.html": "v0.7.3 · Coding",
    "music.html": "v0.7.3 · Music",
    "mixed.html": "v0.8 · Mixed 池",
    "rubrics.html": "v0.7.3 · 评分规范",
    "leaderboard.html": "v0.7.3 · 跑分榜",
    "protocol.html": "v0.7.3 · 评测口径",
    "qa-compare.html": "v0.7.3 · 问答对照",
    "whitebox.html": "v0.7.3 · 白盒审计",
    "roadmap.html": "v0.7.3 · 路线图",
    "references.html": "v0.7.3 · 参考",
}


def sync(check):
    stale = []
    for name in HAND_WRITTEN:
        path = DOCS / name
        text = path.read_text(encoding="utf-8")
        if START not in text or END not in text:
            raise SystemExit(f"FAIL: {name} has no SITE_CHROME markers")
        head, rest = text.split(START, 1)
        _, tail = rest.split(END, 1)
        new = head + chrome(name, BADGES[name]) + tail
        if new != text:
            stale.append(name)
            if not check:
                path.write_text(new, encoding="utf-8", newline="\n")
    if check and stale:
        raise SystemExit(f"FAIL: stale navigation in {stale}; run python scripts/site_nav.py")
    print("PASS: shared navigation up to date" if check else f"Updated {len(stale)} page(s)")


if __name__ == "__main__":
    sync("--check" in sys.argv)
