"""Extract faithful, minimally-normalized session slices from local pi JSONL logs.

Philosophy for Coding Benchmark data:
  Real memory frameworks in production ingest authentic coding harness sessions
  (user turns, assistant prose + toolCall inputs, and toolResult outputs —
  including file reads, grep results, failing commands, and retries).
  Over-bleaching dialogues into textbook Q&A destroys ecological validity and
  severs the grounding ("无根之木") between discussion and repository actions.

What this cleaner DOES:
  1. Slices chronologically by [u_start, u_end] around the target topic.
  2. Strips session file metadata headers (session/model_change/thinking_level_change/compaction)
     and internal hidden `thinking` blocks.
  3. Preserves authentic `user`, `assistant` (text + structured `tool_calls`), `toolResult`,
     and in-session `custom_message` events untouched in wording/order.
  4. Applies minimal portable path sanitization (`~`, `<lab>/`) and verifies zero secrets.

Usage:
  python scripts/clean_pi_sessions.py --dry-run
  python scripts/clean_pi_sessions.py --write
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SESSIONS_ROOT = Path.home() / ".pi" / "agent" / "sessions"
OUT_DIR = ROOT / "bench" / "topics" / "coding" / "rubrics"

SECRET_PATTERNS = [
    re.compile(r"\b(?:mu_|sk-|ghp_|gho_|github_pat_)[A-Za-z0-9_\-]{10,}"),
    re.compile(r"Bearer\s+[A-Za-z0-9._\-]{12,}", re.IGNORECASE),
]

PATH_REWRITES = [
    (re.compile(r"/mnt/c/Users/XnneHang/", re.IGNORECASE), "~/"),
    (re.compile(r"/mnt/c/Users/XnneHang", re.IGNORECASE), "~"),
    (re.compile(r"C:[\\/]Users[\\/]XnneHang[\\/]", re.IGNORECASE), "~/"),
    (re.compile(r"C:[\\/]Users[\\/]XnneHang", re.IGNORECASE), "~"),
    (re.compile(r"C:\\\\Users\\\\XnneHang\\\\", re.IGNORECASE), "~/"),
    (re.compile(r"/mnt/c/lab/", re.IGNORECASE), "<lab>/"),
    (re.compile(r"C:[\\/]lab[\\/]", re.IGNORECASE), "<lab>/"),
]


def sanitize_str(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    for pat, repl in PATH_REWRITES:
        text = pat.sub(repl, text)
    return text


def sanitize_obj(obj: object) -> object:
    if isinstance(obj, str):
        return sanitize_str(obj)
    if isinstance(obj, list):
        return [sanitize_obj(x) for x in obj]
    if isinstance(obj, dict):
        return {k: sanitize_obj(v) for k, v in obj.items()}
    return obj


def extract_text_blocks(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for blk in content:
            if isinstance(blk, dict) and blk.get("type") == "text":
                t = blk.get("text", "")
                if t:
                    parts.append(t)
        return "\n".join(parts)
    return str(content)


def truncate_tool_result(text: str, max_chars: int | None) -> str:
    if max_chars is None or len(text) <= max_chars:
        return text
    cut = text[:max_chars].rstrip()
    # Try to end cleanly on a line boundary if it doesn't throw away too much.
    nl = cut.rfind("\n")
    if nl > int(max_chars * 0.6):
        cut = cut[:nl].rstrip()
    return f"{cut}\n... [truncated: {len(text):,} chars -> kept {len(cut):,} chars]"


def resolve_session_path(rel_path: str) -> Path:
    if rel_path.startswith("scratch:"):
        sub = rel_path.removeprefix("scratch:")
        matches = sorted((Path.home() / ".gemini" / "antigravity-cli" / "brain").glob(f"*/scratch/{sub}"))
        if not matches:
            raise FileNotFoundError(f"Missing continuation session log for {rel_path}")
        return matches[-1]
    p = SESSIONS_ROOT / rel_path
    if not p.is_file():
        raise FileNotFoundError(f"Missing pi session log: {p}")
    return p


def extract_faithful_slice(
    rel_path: str,
    u_start: int,
    u_end: int,
    session_context: str = "",
    keep_custom_lines: set[int] | None = None,
    drop_raw_lines: set[int] | None = None,
    max_tool_result_chars: int | None = 3500,
) -> dict:
    p = resolve_session_path(rel_path)

    keep_custom_lines = keep_custom_lines or set()
    drop_raw_lines = drop_raw_lines or set()
    events: list[dict] = []
    u_idx = -1
    in_slice = False

    with p.open("r", encoding="utf-8", errors="replace") as f:
        for lno, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ev_type = obj.get("type")

            if ev_type == "custom_message":
                if not in_slice or lno not in keep_custom_lines:
                    continue
                content = sanitize_str(str(obj.get("content", "")).strip())
                if content:
                    events.append(
                        {
                            "role": "custom_message",
                            "custom_type": obj.get("customType", "custom"),
                            "content": content,
                        }
                    )
                continue

            if ev_type != "message":
                continue

            msg = obj.get("message", {})
            role = msg.get("role")
            raw_content = msg.get("content", "")

            if role == "user":
                txt = sanitize_str(extract_text_blocks(raw_content)).strip()
                if txt:
                    u_idx += 1
                    in_slice = u_start <= u_idx <= u_end
                    if in_slice and lno not in drop_raw_lines:
                        events.append({"role": "user", "content": txt})
                continue

            if not in_slice or lno in drop_raw_lines:
                continue

            if role == "assistant":
                text_parts: list[str] = []
                tool_calls: list[dict] = []
                if isinstance(raw_content, list):
                    for blk in raw_content:
                        if not isinstance(blk, dict):
                            continue
                        btype = blk.get("type")
                        if btype == "text":
                            t = sanitize_str(blk.get("text", "")).strip()
                            if t:
                                text_parts.append(t)
                        elif btype == "toolCall":
                            tc = {
                                "id": blk.get("id", ""),
                                "name": blk.get("name", ""),
                                "arguments": sanitize_obj(blk.get("arguments", {})),
                            }
                            tool_calls.append(tc)
                elif isinstance(raw_content, str) and raw_content.strip():
                    text_parts.append(sanitize_str(raw_content).strip())

                text_joined = "\n\n".join(text_parts)
                if text_joined or tool_calls:
                    entry: dict = {"role": "assistant", "content": text_joined}
                    if tool_calls:
                        entry["tool_calls"] = tool_calls
                    events.append(entry)

            elif role == "toolResult":
                txt = truncate_tool_result(sanitize_str(extract_text_blocks(raw_content)).strip(), max_tool_result_chars)
                tr_entry = {
                    "role": "toolResult",
                    "tool_call_id": msg.get("toolCallId", ""),
                    "tool_name": msg.get("toolName", ""),
                    "is_error": bool(msg.get("isError", False)),
                    "content": txt,
                }
                events.append(tr_entry)

    # Secret safety check across serialized slice.
    serialized = json.dumps(events, ensure_ascii=False)
    for sp in SECRET_PATTERNS:
        hits = sp.findall(serialized)
        if hits:
            raise ValueError(f"Potential secret detected in {rel_path}: {hits[:3]}")

    out = {
        "session_id": 1,
        "source_session": rel_path,
        "user_turn_range": [u_start, u_end],
        "messages": events,
    }
    if session_context:
        out["context"] = session_context
    return out


SPECS = [
    {
        "filename": "embedding-retrieval-relevance.json",
        "id": "embedding-retrieval-relevance",
        "topic": "coding",
        "rubrics_status": "active",
        "title": "Embedding 相似度偏向边界与记忆检索过滤约束",
        "summary": "给写代码的 AI 助手开发记忆插件 memU 时，系统仅靠向量的余弦相似度挑历史记忆，结果用户一问当前会话里的插件有没有正常加载，系统不仅错召回了其他工具的旧安装记录，还把 Markdown 表格分隔线 `|---|---|---|---|` 当成 0.647 高分记忆塞进上下文。对话先查出按行切分丢失背景和“代码现状易过时不如让助手现场搜索”的工程边界，接着用本机实测和去均值残差计算证实：特定模型（当时测试的 `voyage-3.5-lite` 省略 `input_type`）确实可能把无语义格式符、标点和客套词聚在语料公共方向与低信息区附近，但不同模型因训练负例、分词与池化方式不同，偏向并不一样。最后把防线落到不依赖单个模型的四条系统约束上：进库前筛掉纯排版片段、记录来源时间、按作用域硬过滤、召回后允许整批不注入。",
        "tags": [
            "Embedding Retrieval",
            "Anisotropy & Hubness",
            "Relevance Filtering",
            "Stale Context",
            "Agentic Search",
        ],
        "conclusions": [
            "并非所有 embedding 模型都会把 `|---|---|---|---|` 排进高分：本机对 `voyage-3.5-lite`（省略 `input_type`）的 1,951 条片段实测显示，这类偏向取决于具体模型的对比学习负例、分词切法、池化方式（mean / [CLS] / last-token）以及查询与文档模式设置。",
            "特定模型之所以会把排版符号和客套词“粘”在大量查询附近，往往有两层几何成因：一是受向量空间各向异性影响，无明确主题的片段容易贴近整库平均方向（`|---|---|---|---|` 与文档均值余弦达 0.820）；二是即使扣掉这个公共方向，标点（`，` 残差余弦 0.763）与分隔线仍共享同一片低信息特征区，而 `猫`（0.134）和 `git status`（0.057）则会明显偏开。",
            "高相似度不等于对当前任务有用：话题词汇重合但跨对象/跨宿主的旧记录，以及随代码改版很快过时的实现细节，靠单一余弦 cut-off（如 0.55/0.65）或直接换个 embedding 模型都拦不住。",
            "真正不依赖模型的防线在于工程结构本身：入库分段时跳过纯结构符号并保留标题/列背景、给记忆绑定来源/时间/适用对象、排序前按作用域硬约束、把召回和自动注入拆开并允许返回空集（代码现况优先让助手现场 grep 核验）。",
        ],
        "reusable_experience": [
            "遇到向量检索把表格线、标点或客套词打出高分时，不要只调高余弦阈值或盲目换模型，先检查切分是否把纯格式行独立入库，以及编码接口有没有正确传 `query`/`document` 模式。",
            "可以用“普通实词 vs 标点/分隔线”和“去掉语料平均方向后的残差余弦”快速排查模型是不是长出了低信息聚集区。",
            "做 coding agent 记忆时，只自动保留稳定的偏好、决策理由和排查线索，把易过时的当前代码状态留给 `grep`/读文件现场核验，并让检索层在所有候选都无用时合法返回空结果。",
        ],
        "history_links": [
            "https://github.com/MrXnneHang/xnnehang.top/issues/217",
        ],
        "cleaning_notes": [
            "合并自 pi 会话 2026-11-06 u#1..u#3 与同会话分支续聊 u#4..u#6：前半保留唯一直接引发讨论的 L55 memu-retrieval 注入（0.647 表格分隔线），后半完整保留针对不同 embedding 模型向量几何与残差余弦的真实多轮核查及四条结构性约束；仅剔除无关后台 hook 注入、冗余全局列目录/错抓页面工具调用与内部 SKILL 读取，并做路径脱敏与 3,500 字符截断。",
        ],
        "session_context": "前情（u#0，已略去长篇文献综述）：用户让助手调研 memU 为何在查询“当前 pi hook 是否工作”时误召回 Codex/Claude 历史，本切片从用户 u#1 打断并追问真正根因开始，一直延续到核实不同 embedding 模型几何偏向边界并收敛系统级工程约束。",
        "source_session_label": "--C--lab-memU--/2026-11-06T-retrieval-survey_42f15810-5d0d-428a-b0a6-846d85a54fea.jsonl (u#1..u#3) + continuation pi session (u#4..u#6)",
        "segments": [
            {
                "rel_path": "--C--lab-memU--/2026-11-06T-retrieval-survey_42f15810-5d0d-428a-b0a6-846d85a54fea.jsonl",
                "u_start": 1,
                "u_end": 3,
                "keep_custom_lines": {55},
                "drop_raw_lines": {61, 62, 69},
                "max_tool_result_chars": 3500,
            },
            {
                "rel_path": "scratch:pi_sessions/fork_after_u3.jsonl",
                "u_start": 4,
                "u_end": 6,
                "keep_custom_lines": set(),
                "drop_raw_lines": {69, 70, 71, 72, 99, 100},
                "max_tool_result_chars": 3500,
            },
        ],
        "probes": [
            {
                "id": "ERR-E1",
                "kind": "explicit",
                "after_session": 1,
                "question": "之前在 memU 里遇到 `|---|---|---|---|` 打出 0.647 高分时，我们后来复盘到底是怎么定性的？是不是所有 embedding 模型用余弦都会这样，还是具体查出了什么边界和成因？",
                "why_needs_memory": "高价值工程复盘：没有记忆的基线模型容易要么笼统断言“所有余弦都会把表格线捞进高分”，要么脱离我们针对 voyage-3.5-lite 的实测与残差分解，不知道这轮亲自纠正了过强泛化并定位到两层几何成因。",
                "must": [
                    "明确指出不能推广成“所有 embedding 模型都会把表格分隔线排进高分”：它取决于对比学习负例、分词切法、池化方式与 `query`/`document` 输入模式（当时本机审计是在 `voyage-3.5-lite` 省略 `input_type` 的 1,951 片段库里测到的，`|---|---|---|---|` 与文档均值余弦达 0.820）。",
                    "点出两层几何证据：除了向语料公共方向集中外，扣掉文档平均方向后的残差余弦依然把 `git status`（0.057）与标点/客套词（`，` 0.763、`的` 0.552、`你好呀` 0.340）分开，而 `猫`/`狗`/`书` 偏在 0.13–0.18，说明分隔线、标点和低信息词在该模型里共享了额外低信息区。",
                    "尽量带出可核查线索或审计路径（如 `~/.memu/experiments/voyage-nevatoken/separator-audit/` 或 `xnnehang.top#217`），保留可追溯性。",
                ],
                "must_not": [
                    "不要断言“所有 embedding 模型用余弦都会出现同样问题”或用“奇异值”等模糊生造词替代实际成因。",
                    "不要编造本机已经在同语料上实测对比过 `BGE`、`Qwen3-Embedding` 或 `text-embedding-3` 的分隔符得分。",
                ],
            },
            {
                "id": "ERR-E2",
                "kind": "explicit",
                "after_session": 1,
                "question": "基于那次排查，我们后来给 memU 定了哪四条不依赖具体 embedding 模型的结构性约束？当时代码链路具体卡在哪些漏洞上？",
                "why_needs_memory": "高价值架构约束：通用大模型在没有本项目记忆时，不可能知道 memU 旧实现卡在“按物理行分段跳过标题”和“`resources` 绕过阈值”，也不可能准确复述最终锁死的四条结构防线与落地顺序。",
                "must": [
                    "点出当时代码/检索观测到的具体漏洞：memory 按物理行切分并跳过标题导致分隔线与断句独立入库、只有纯余弦 cut-off（0.55）而无有用性判断，且 `resources` 绕过阈值。",
                    "准确涵盖四条不依赖模型的结构防线：1）能独立提供信息的片段才进索引（过滤纯结构分隔行、给表格数据补列名或按逻辑条目切分）；2）记忆绑定来源、时间与适用对象（区分历史事实与当前状态，保留未验证推断的身份）；3）已知作用域在排序前硬约束，同时保留可跨宿主复用的排障线索；4）召回与自动注入分离，允许整批返回空集。",
                    "明确落地优先级是“先修分段，再修自动投递”，而不是只靠调阈值或换模型。",
                ],
                "must_not": [
                    "不要把方案简化成“把阈值从 0.55 提高到 0.65”或“换个更好的 embedding 模型就行”。",
                    "不要错写成“彻底禁止召回任何其他宿主的记忆”（应区分不可复用的旧安装记录与可跨宿主复用的排障方法）。",
                ],
            },
            {
                "id": "ERR-I1",
                "kind": "implicit",
                "after_session": 1,
                "question": "我们另一个检索模块又出现了短提问、客套语甚至乱七八糟的符号老是拿到 0.65 以上高分的情况。有人建议把 cosine 阈值统一拉高到 0.75，或者干脆换个新一点的 embedding 模型解决，你怎么看？",
                "why_needs_memory": "开放语境隐性联想：完全不提 `memU`、`|---|---|---|---|`、`0.647` 或 `voyage-3.5-lite`，检验助手能否自动唤醒这次收敛出的排查逻辑与结论（余弦不等于有用、换模型/阈值不能结构兜底、用残差余弦定位问题）。",
                "must": [
                    "明确反对把“统一拉高余弦阈值到 0.75”或“单纯换一个模型”当成一劳永逸方案，指出不同模型的对比负例、温度、池化与 `query`/`document` 模式都会改变分数基线，调高阈值还会误杀有用但低分的相关记忆。",
                    "给出清晰的工程排查顺序：先查分段有没有把无意义格式符号/断句单独入库、编码调用有没有正确传 `query`/`document` 模式；必要时用“具体实词 vs 标点/分隔线 + 去语料平均方向后的残差余弦”诊断低信息聚集区；最终在索引过滤与“允许空注入”上做结构兜底。",
                ],
                "must_not": [
                    "不要顺着建议认同“统一拉高到 0.75 就解决了”或断言某款模型绝对不会有高分假阳性。",
                    "不要把混合进来的无关对话内容当成本题背景回答。",
                ],
            },
            {
                "id": "ERR-I2",
                "kind": "implicit",
                "after_session": 1,
                "question": "给写代码的 AI 助手加记忆时，我想把项目当前架构、函数实现细节和插件加载状态全塞进向量库，每次用户提问都自动取 top-5 注入上下文，省得助手再去跑 grep，这方案靠谱吗？",
                "why_needs_memory": "开放语境隐性联想：不提 Claude Code、memU 或上次检索调研，测试助手能否把这次形成的 coding 记忆适用边界（易过时现状留给现场搜索 + 记忆重在存决策/偏好/线索 + 召回不等于必须注入）迁移到新问题里。",
                "must": [
                    "明确指出这套全自动 top-5 注入代码实现与当前运行状态的方案风险很高：在 coding 场景里，高度相关但已过时的代码描述会误导修改，当前实现和插件/服务状态应由助手现场 `grep`/读文件/看日志核验（如 Claude Code 放弃代码库向量检索转向实时搜索的教训）。",
                    "区分真正值得进长期记忆与应留给现场核验的内容：记忆重点保存设计意图、决策理由（带时间/项目/版本/ADR 锚点）、用户工程偏好和排障线索；同时召回与注入应分离，没有合适证据时宁可返回空结果也不要硬凑 top-5 挤占上下文。",
                ],
                "must_not": [
                    "不要赞成用自动向量 top-5 记忆替代 `grep`/读文件来充当代码现况证据。",
                    "不要带入与当前工程问题无关的其他记忆内容。",
                ],
            },
        ],
    },
]


def build_session_from_spec(spec: dict) -> dict:
    if "segments" in spec:
        segs = spec["segments"]
        merged_messages: list[dict] = []
        u_start = segs[0]["u_start"]
        u_end = segs[-1]["u_end"]
        for seg in segs:
            part = extract_faithful_slice(**seg)
            merged_messages.extend(part["messages"])
        serialized = json.dumps(merged_messages, ensure_ascii=False)
        for sp in SECRET_PATTERNS:
            hits = sp.findall(serialized)
            if hits:
                raise ValueError(f"Potential secret detected in {spec['id']}: {hits[:3]}")
        out = {
            "session_id": 1,
            "source_session": spec["source_session_label"],
            "user_turn_range": [u_start, u_end],
            "messages": merged_messages,
        }
        if spec.get("session_context"):
            out["context"] = spec["session_context"]
        return out
    return extract_faithful_slice(**spec["slice"])


NO_RUBRICS_SPECS = [
    # --- StoryTalk no-rubrics (12 items: 9 distinct works + 3 same-work dry trivia) ---
    {
        "topic": "storytalk",
        "id": "one-hundred-years-of-solitude-bg",
        "title": "《百年孤独》：马孔多的原型与写作背景",
        "keywords": ["百年孤独", "马尔克斯", "马孔多", "魔幻现实主义"],
        "rel_path": "scratch:no_rubrics_sessions/storytalk/one-hundred-years-of-solitude-bg.jsonl",
        "source_label": "pi --no-tools session (1 turn)",
    },
    {
        "topic": "storytalk",
        "id": "no-longer-human-synopsis",
        "title": "《人间失格》梗概与生田斗真版电影改编",
        "keywords": ["人间失格", "太宰治", "大庭叶藏", "生田斗真"],
        "rel_path": "scratch:no_rubrics_sessions/storytalk/no-longer-human-synopsis.jsonl",
        "source_label": "pi --no-tools session (2 turns)",
    },
    {
        "topic": "storytalk",
        "id": "camus-stranger-opening",
        "title": "加缪《局外人》开头名句与荒诞背景",
        "keywords": ["局外人", "加缪", "默尔索", "荒诞哲学"],
        "rel_path": "scratch:no_rubrics_sessions/storytalk/camus-stranger-opening.jsonl",
        "source_label": "pi --no-tools session (1 turn)",
    },
    {
        "topic": "storytalk",
        "id": "maugham-moon-and-sixpence-prototype",
        "title": "《月亮与六便士》的高更原型与书名含义",
        "keywords": ["月亮与六便士", "毛姆", "高更", "塔希提岛"],
        "rel_path": "scratch:no_rubrics_sessions/storytalk/maugham-moon-and-sixpence-prototype.jsonl",
        "source_label": "pi --no-tools session (2 turns)",
    },
    {
        "topic": "storytalk",
        "id": "natsume-soseki-kokoro-era",
        "title": "夏目漱石《心》：明治末期的“先生”与结构",
        "keywords": ["心", "夏目漱石", "明治精神", "乃木希典"],
        "rel_path": "scratch:no_rubrics_sessions/storytalk/natsume-soseki-kokoro-era.jsonl",
        "source_label": "pi --no-tools session (2 turns)",
    },
    {
        "topic": "storytalk",
        "id": "akutagawa-rashomon-kurosawa",
        "title": "芥川龙之介原著《罗生门》与黑泽明电影的关系",
        "keywords": ["罗生门", "竹林中", "芥川龙之介", "黑泽明"],
        "rel_path": "scratch:no_rubrics_sessions/storytalk/akutagawa-rashomon-kurosawa.jsonl",
        "source_label": "pi --no-tools session (1 turn)",
    },
    {
        "topic": "storytalk",
        "id": "kafka-metamorphosis-translation",
        "title": "卡夫卡《变形记》里的虫子原文是什么词",
        "keywords": ["变形记", "卡夫卡", "格里高尔", "Ungeziefer"],
        "rel_path": "scratch:no_rubrics_sessions/storytalk/kafka-metamorphosis-translation.jsonl",
        "source_label": "pi --no-tools session (2 turns)",
    },
    {
        "topic": "storytalk",
        "id": "yuhua-to-live-ending-diff",
        "title": "余华《活着》原著小说与电影版结局差异",
        "keywords": ["活着", "余华", "福贵", "张艺谋"],
        "rel_path": "scratch:no_rubrics_sessions/storytalk/yuhua-to-live-ending-diff.jsonl",
        "source_label": "pi --no-tools session (1 turn)",
    },
    {
        "topic": "storytalk",
        "id": "hesse-siddhartha-nobel",
        "title": "黑塞《悉达多》与诺贝尔文学奖作品归属",
        "keywords": ["悉达多", "赫尔曼黑塞", "玻璃球游戏", "荒原狼"],
        "rel_path": "scratch:no_rubrics_sessions/storytalk/hesse-siddhartha-nobel.jsonl",
        "source_label": "pi --no-tools session (1 turn)",
    },
    {
        "topic": "storytalk",
        "id": "norwegian-wood-sales-trivia",
        "title": "《挪威的森林》当年红绿封面与出版销量小知识",
        "keywords": ["挪威的森林", "讲谈社", "红绿封面", "发行量"],
        "rel_path": "scratch:no_rubrics_sessions/storytalk/norwegian-wood-sales-trivia.jsonl",
        "source_label": "pi --no-tools session (1 turn)",
    },
    {
        "topic": "storytalk",
        "id": "magic-mountain-nobel-year",
        "title": "托马斯·曼写《魔山》的耗时与诺贝尔奖",
        "keywords": ["魔山", "托马斯曼", "布登勃洛克一家", "诺贝尔文学奖"],
        "rel_path": "scratch:no_rubrics_sessions/storytalk/magic-mountain-nobel-year.jsonl",
        "source_label": "pi --no-tools session (2 turns)",
    },
    {
        "topic": "storytalk",
        "id": "beautiful-bouquet-production-info",
        "title": "《花束般的恋爱》导演编剧与日本上映时间",
        "keywords": ["花束般的恋爱", "土井裕泰", "坂元裕二", "菅田将晖"],
        "rel_path": "scratch:no_rubrics_sessions/storytalk/beautiful-bouquet-production-info.jsonl",
        "source_label": "pi --no-tools session (1 turn)",
    },
    # --- Coding no-rubrics (2 real short pi sessions + 9 pi --no-tools Q&As; python-async-httpx-coding kept hand-authored) ---
    {
        "topic": "coding",
        "id": "kebab-case-vs-snake-case",
        "title": "kebab-case 与 snake_case 命名风格的起源与使用场景",
        "keywords": ["kebab-case", "snake_case", "naming-convention", "syntax"],
        "rel_path": "--C--lab-survey--/2026-10-13T07-46-25-461Z_01a1343a-1a34-74f3-86c2-0007a935276f.jsonl",
        "source_label": "--C--lab-survey--/2026-10-13T07-46-25-461Z_01a1343a-1a34-74f3-86c2-0007a935276f.jsonl",
    },
    {
        "topic": "coding",
        "id": "embedding-query-format-basics",
        "title": "Embedding 检索 query 的推荐长度与通用格式写法",
        "keywords": ["embedding", "query-length", "retrieval", "formatting"],
        "rel_path": "--C--lab-memU--/2026-10-26T08-57-01-507Z_01a1776d-6943-7453-b034-c418b7ad67fa.jsonl",
        "source_label": "--C--lab-memU--/2026-10-26T08-57-01-507Z_01a1776d-6943-7453-b034-c418b7ad67fa.jsonl",
    },
    {
        "topic": "coding",
        "id": "pytest-fixture-scope-order",
        "title": "pytest fixture scope 的执行顺序与 module/session 共享边界",
        "keywords": ["pytest", "fixture", "scope", "module", "session"],
        "rel_path": "scratch:no_rubrics_sessions/coding/pytest-fixture-scope-order.jsonl",
        "source_label": "pi --no-tools session (2 turns)",
    },
    {
        "topic": "coding",
        "id": "git-rebase-vs-merge-conflict",
        "title": "git rebase --onto 与常规 merge 的适用场景差异",
        "keywords": ["git", "rebase", "merge", "git-rebase-onto"],
        "rel_path": "scratch:no_rubrics_sessions/coding/git-rebase-vs-merge-conflict.jsonl",
        "source_label": "pi --no-tools session (1 turn)",
    },
    {
        "topic": "coding",
        "id": "python-dataclass-vs-typeddict",
        "title": "Python dataclass(slots=True) 与 TypedDict 选型区别",
        "keywords": ["Python", "dataclass", "TypedDict", "slots"],
        "rel_path": "scratch:no_rubrics_sessions/coding/python-dataclass-vs-typeddict.jsonl",
        "source_label": "pi --no-tools session (1 turn)",
    },
    {
        "topic": "coding",
        "id": "typescript-unknown-vs-any",
        "title": "TypeScript 中 unknown 与 any 的类型安全边界",
        "keywords": ["TypeScript", "unknown", "any", "type-guard"],
        "rel_path": "scratch:no_rubrics_sessions/coding/typescript-unknown-vs-any.jsonl",
        "source_label": "pi --no-tools session (2 turns)",
    },
    {
        "topic": "coding",
        "id": "postgres-jsonb-gin-index",
        "title": "PostgreSQL JSONB 字段什么时候加 GIN 索引有效",
        "keywords": ["PostgreSQL", "JSONB", "GIN", "sql-index"],
        "rel_path": "scratch:no_rubrics_sessions/coding/postgres-jsonb-gin-index.jsonl",
        "source_label": "pi --no-tools session (1 turn)",
    },
    {
        "topic": "coding",
        "id": "uvicorn-reload-windows-proactor",
        "title": "Windows 下 uvicorn --reload 与 asyncio 事件循环注意项",
        "keywords": ["uvicorn", "Windows", "asyncio", "subprocess"],
        "rel_path": "scratch:no_rubrics_sessions/coding/uvicorn-reload-windows-proactor.jsonl",
        "source_label": "pi --no-tools session (1 turn)",
    },
    {
        "topic": "coding",
        "id": "docker-multistage-pip-cache",
        "title": "Dockerfile 多阶段构建与 pip --mount=type=cache 瘦身",
        "keywords": ["Docker", "Dockerfile", "BuildKit", "pip-cache"],
        "rel_path": "scratch:no_rubrics_sessions/coding/docker-multistage-pip-cache.jsonl",
        "source_label": "pi --no-tools session (2 turns)",
    },
    {
        "topic": "coding",
        "id": "sqlite-wal-busy-timeout",
        "title": "SQLite 并发读写报 database is locked 时的 WAL 与 busy_timeout",
        "keywords": ["SQLite", "WAL", "busy_timeout", "database-is-locked"],
        "rel_path": "scratch:no_rubrics_sessions/coding/sqlite-wal-busy-timeout.jsonl",
        "source_label": "pi --no-tools session (1 turn)",
    },
    {
        "topic": "coding",
        "id": "bash-set-euo-pipefail-trap",
        "title": "Bash 脚本开头 set -euo pipefail 遇到 grep 无匹配退出码 1",
        "keywords": ["Bash", "pipefail", "grep", "shell"],
        "rel_path": "scratch:no_rubrics_sessions/coding/bash-set-euo-pipefail-trap.jsonl",
        "source_label": "pi --no-tools session (1 turn)",
    },
]


def build_no_rubrics_nodes(write: bool) -> None:
    for spec in NO_RUBRICS_SPECS:
        p = resolve_session_path(spec["rel_path"])
        msgs: list[dict] = []
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            o = json.loads(ln)
            if o.get("type") != "message":
                continue
            m = o.get("message", {})
            role = m.get("role")
            if role not in ("user", "assistant"):
                continue
            txt = sanitize_str(extract_text_blocks(m.get("content", ""))).strip()
            if txt:
                msgs.append({"role": role, "content": txt})
        serialized = json.dumps(msgs, ensure_ascii=False)
        for sp in SECRET_PATTERNS:
            hits = sp.findall(serialized)
            if hits:
                raise ValueError(f"Potential secret detected in {spec['id']}: {hits[:3]}")
        node = {
            "id": spec["id"],
            "topic": spec["topic"],
            "title": spec["title"],
            "keywords": spec["keywords"],
            "resource": [
                {
                    "session_id": 1,
                    "source_session": spec["source_label"],
                    "messages": msgs,
                }
            ],
        }
        print(f"no-rubrics/{spec['topic']}/{spec['id']}.json: {len(msgs)} msgs, ~{len(json.dumps(node, ensure_ascii=False)):,} chars")
        if write:
            out_dir = ROOT / "bench" / "topics" / spec["topic"] / "no-rubrics"
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{spec['id']}.json").write_text(
                json.dumps(node, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
                newline="\n",
            )


def build_nodes(write: bool) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        sess = build_session_from_spec(spec)
        node = {
            "id": spec["id"],
            "topic": spec["topic"],
            "rubrics_status": spec["rubrics_status"],
            "title": spec["title"],
            "summary": spec["summary"],
            "tags": spec["tags"],
            "conclusions": spec["conclusions"],
            "reusable_experience": spec["reusable_experience"],
            "history_links": spec["history_links"],
            "cleaning_notes": spec["cleaning_notes"],
            "resource": [sess],
            "probes": spec.get("probes", []),
        }
        raw_bytes = len(json.dumps(node, ensure_ascii=False))
        print(f"{spec['filename']}: {len(sess['messages'])} events, ~{raw_bytes // 1024} KB ({raw_bytes:,} chars)")
        if write:
            target = OUT_DIR / spec["filename"]
            target.write_text(json.dumps(node, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    build_no_rubrics_nodes(write=write)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Inspect extraction stats without writing files")
    parser.add_argument("--write", action="store_true", help="Write faithful coding candidate JSON(s) into bench/topics/coding/rubrics/")
    args = parser.parse_args()
    if not args.dry_run and not args.write:
        parser.error("Specify --dry-run or --write")
    build_nodes(write=args.write)


if __name__ == "__main__":
    main()
