"""Offline structural checks across all docs pages: python scripts/check_site.py."""
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
REQUIRED_PAGES = (
    "index.html",
    "background.html",
    "probes.html",
    "storytalk.html",
    "coding.html",
    "music.html",
    "mixed.html",
    "rubrics.html",
    "leaderboard.html",
    "protocol.html",
    "qa-compare.html",
    "whitebox.html",
    "roadmap.html",
    "references.html",
)


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.moments = []
        self.links = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if "data-moment" in attrs:
            self.moments.append(attrs["data-moment"])
        for key in ("href", "src"):
            if key in attrs:
                self.links.append(attrs[key])


def parse_page(path: Path) -> Page:
    page = Page()
    page.feed(path.read_text(encoding="utf-8"))
    assert len(page.ids) == len(set(page.ids)), f"Duplicate HTML IDs in {path.name}"
    return page


def main():
    pages = {name: parse_page(DOCS / name) for name in REQUIRED_PAGES}
    moments = pages["index.html"].moments
    assert len(moments) >= 3 and len(moments) == len(set(moments)), "At least three distinct timeline checkpoints required on index.html"
    assert {"why", "stance", "moments", "scoring", "explore"} <= set(pages["index.html"].ids)
    assert {"goal", "why-fail", "tree-line", "probes-contamination", "calibration"} <= set(pages["background.html"].ids)
    assert {"overview", "probes-list", "pools-map"} <= set(pages["probes.html"].ids)
    assert {"card", "nodes", "distractors", "coverage"} <= set(pages["storytalk.html"].ids)
    assert {"rubric-scope", "nodes", "no-rubrics", "distractors", "coverage"} <= set(pages["coding.html"].ids)
    assert {"rubric-scope", "nodes", "no-rubrics", "distractors", "coverage"} <= set(pages["music.html"].ids)
    assert {"pool-scope", "nodes", "other-pools", "coverage"} <= set(pages["mixed.html"].ids)
    assert {"data-view", "highlights", "pn-scoring", "schema"} <= set(pages["rubrics.html"].ids)
    assert {"overview", "boards", "explore-bench", "history"} <= set(pages["leaderboard.html"].ids)
    assert {"tracks", "baselines", "session-mix"} <= set(pages["protocol.html"].ids)
    assert {"qa-compare"} <= set(pages["qa-compare.html"].ids)
    assert {"whitebox"} <= set(pages["whitebox.html"].ids)
    assert {"overview", "phases", "next"} <= set(pages["roadmap.html"].ids)
    assert {"scale-ref", "our-bench", "sharp-review"} <= set(pages["references.html"].ids)

    for name, page in pages.items():
        for link in page.links:
            url = urlsplit(link)
            if url.scheme or url.netloc:
                continue
            target_page = name
            if url.path:
                target_file = DOCS / unquote(url.path)
                assert target_file.is_file(), f"Missing target {link} in {name}"
                target_page = unquote(url.path)
            if url.fragment:
                assert target_page in pages, f"Unknown HTML page {target_page} for fragment #{url.fragment}"
                assert url.fragment in pages[target_page].ids, f"Missing anchor #{url.fragment} in {target_page} (linked from {name})"

    print("PASS: multi-page docs, timeline checkpoints, unique IDs, local assets, cross-page anchors and required sections")


if __name__ == "__main__":
    main()
