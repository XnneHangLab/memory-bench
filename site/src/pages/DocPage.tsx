import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";
import backgroundMd from "../content/background.md?raw";
import referencesMd from "../content/references.md?raw";
import roadmapMd from "../content/roadmap.md?raw";
import rubricsMd from "../content/rubrics.md?raw";

const DOCS_MAP: Record<string, { eyebrow: string; body: string }> = {
  background: { eyebrow: "PROJECT BACKGROUND · 唯一事实规范", body: backgroundMd },
  rubrics: { eyebrow: "SCORING & RUBRICS · 三池数据观与计分标准", body: rubricsMd },
  roadmap: { eyebrow: "ROADMAP · 推进路线图与 EPOCH 演进", body: roadmapMd },
  references: { eyebrow: "BENCHMARKS OVERVIEW · 行业坐标与定位", body: referencesMd },
};

export function DocPage({ slug }: { slug: string }) {
  const entry = DOCS_MAP[slug] ?? DOCS_MAP.background;
  return (
    <article className="section-block prose">
      <p className="eyebrow">{entry.eyebrow}</p>
      <Markdown remarkPlugins={[remarkGfm]}>{entry.body}</Markdown>
    </article>
  );
}
