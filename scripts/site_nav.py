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
    "index.html": [("why", "三个核心矛盾"), ("stance", "四条评测底线"), ("moments", "StoryTalk 线检查点"), ("scoring", "评测树与三层判分")],
    "background.html": [("goal", "一句话定位与被测对象"), ("why-fail", "传统 Bench 的四堵墙"), ("tree-line", "多线评测树：Tree · Line · Node"), ("probes-contamination", "显隐探针与混合干扰"), ("calibration", "有效题底线与三层判分")],
    "storytalk.html": [("card", "角色卡：大肥鱼"), ("nodes", "rubrics/ 八个对话 Node"), ("distractors", "对抗 Topic：Coding"), ("coverage", "题库覆盖统计")],
    "coding.html": [("rubric-scope", "Coding Rubrics 定位"), ("nodes", "rubrics/ 高质量 Node"), ("no-rubrics", "no-rubrics/ 普通对照数据"), ("distractors", "对抗 Topic：StoryTalk"), ("coverage", "题库覆盖统计")],
    "rubrics.html": [("data-view", "数据观：没有垃圾数据"), ("highlights", "Topic 核心：Rubrics（以 StoryTalk 为例）"), ("pn-scoring", "双轨计分：P = 100, N = 0"), ("schema", "Rubric 结构示例")],
    "leaderboard.html": [("boards", "各版本评分榜"), ("baselines", "Baseline 具体形式"), ("session-mix", "Session 构造与混排"), ("qa-compare", "同题四方对比"), ("whitebox", "白盒记忆与 Mix"), ("history", "跨版本对比趋势")],
    "roadmap.html": [("overview", "当前进度总览"), ("phases", "分阶段里程碑"), ("next", "第二次推进清单")],
    "references.html": [("scale-ref", "现有 Bench 实际在做什么"), ("our-bench", "我们的定位"), ("sharp-review", "后续 · 锐评系列视频")],
}


def pages():
    """(file, sidebar label, header label) in a fixed order."""
    return [
        ("index.html", "📖 序章：为什么重做", "序章"),
        ("background.html", "🧭 项目背景：我们要做什么", "项目背景"),
        ("storytalk.html", "🗂️ 题库：StoryTalk", "题库 · StoryTalk"),
        ("coding.html", "💻 题库：Coding", "题库 · Coding"),
        ("rubrics.html", "📐 评分标准与 Rubrics", "评分与 Rubrics"),
        ("leaderboard.html", "🏆 跑分榜：Leaderboard", "跑分榜"),
        ("roadmap.html", "🗺️ 路线图：Roadmap", "Roadmap"),
        ("references.html", "📚 Bench 参考", "Bench 参考"),
    ]


def chrome(current, badge):
    header_links, nav = [], []
    for file, nav_label, header_label in pages():
        here = ' aria-current="page"' if file == current else ""
        header_links.append(f'    <a href="{file}"{here}>{escape(header_label)}</a>')
        nav.append(f'  <a class="nav-page" href="{file}"{here}>{escape(nav_label)}</a>')
        if file == current:
            sections = SECTIONS[file]
            nav.append('  <div class="nav-sub">' + "".join(f'<a href="#{i}">{escape(t)}</a>' for i, t in sections) + "</div>")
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
    "index.html": "v0.2 · 序章",
    "background.html": "v0.2 · 背景规范",
    "storytalk.html": "v0.2 · StoryTalk",
    "coding.html": "v0.2 · Coding",
    "rubrics.html": "v0.2 · 评分规范",
    "leaderboard.html": "v0.2 · 跑分榜",
    "roadmap.html": "v0.2 · 路线图",
    "references.html": "v0.2 · 参考",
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
