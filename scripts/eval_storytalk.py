"""Prompt-free Multi-Topic (P, N) benchmark evaluator for Companion Memory Benchmark.

Evaluates adapters (NoMemory, FullHistory, Oracle, MemU, Hindsight, Mem0, LCM-X) strictly
on the unified multi-topic replay bundle (all no-rubrics surrounding all rubrics) WITHOUT
injecting any bench system prompts, scoring each topic separately into a sensitivity matrix.

Usage:
  python scripts/eval_storytalk.py --baselines-only
  python scripts/eval_storytalk.py --adapters no-memory full-history oracle memu --memu-executor direct
  python scripts/eval_storytalk.py --adapters memu --skip-memorize --run-dir bench/generated/runs/multi_topic_v1
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import random
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from adapters import (  # noqa: E402
    FullHistoryAdapter,
    HindsightAdapter,
    HindsightConfig,
    LcmXAdapter,
    LcmXConfig,
    MemSearchAdapter,
    Mem0Adapter,
    Mem0Config,
    MemUAdapter,
    MemUConfig,
    MemuPyAdapter,
    MemuPyConfig,
    MirixAdapter,
    MirixConfig,
    DirectLLMExecutor,
    DirectTwoStepExecutor,
    MemoryAdapter,
    NoMemoryAdapter,
    OracleAdapter,
    PiExecutor,
    RetrieveResult,
    apply_token_budget,
    ensure_ollama_model,
    estimate_tokens,
    load_memu_embed_env,
    load_repo_dotenv,
)
from eval_progress import (  # noqa: E402
    DEFAULT_PROGRESS_FILE,
    EvalProgressTracker,
    launch_overlay_process,
)
from epoch_store import (  # noqa: E402
    PERSISTENT_ADAPTERS,
    EpochManifestManager,
    SnapshotTarget,
    adapter_config_fingerprint,
    extract_bundle_epochs,
    pg0_instance_dir,
    slice_bundle_to_epoch,
)

DEFAULT_BUNDLE = ROOT / "bench" / "generated" / "multi-topic-replay.json"
DEFAULT_CODING_BUNDLE = ROOT / "bench" / "generated" / "coding-high-contamination.json"
DEFAULT_RUN_DIR = ROOT / "bench" / "generated" / "runs" / "multi_topic_v1"
DEFAULT_PROVIDER = "xnne-new"
DEFAULT_MODEL = "deepseek-flash"
DEFAULT_PI_MODEL = f"{DEFAULT_PROVIDER}/{DEFAULT_MODEL}"
DEFAULT_LLM_WORKERS = max(1, int(os.environ.get("BENCH_LLM_WORKERS", "8")))
CORRECTION_PROBE_IDS = ("MM-E2", "NWE-E1", "WQ-E1", "SI-E1", "MAR-E1")
CORRECTION_PROBE_IDS_BY_TOPIC: dict[str, tuple[str, ...]] = {
    "storytalk": CORRECTION_PROBE_IDS,
    "coding": (),
    "music": (),
    "mixed": ("KCC-E1",),
}
ALL_CORRECTION_PROBE_IDS = tuple(pid for ids in CORRECTION_PROBE_IDS_BY_TOPIC.values() for pid in ids)


def _bundle_topics(bundle: dict[str, Any]) -> list[str]:
    mix_topics = (bundle.get("mix_plan") or {}).get("topics") or bundle.get("topics")
    if isinstance(mix_topics, list) and mix_topics:
        return [str(t) for t in mix_topics]
    seen: list[str] = []
    for p in bundle.get("probes", []):
        t = str(p.get("topic") or bundle.get("target_topic") or "storytalk")
        if t not in seen:
            seen.append(t)
    return seen or ["storytalk"]


def _is_multi_topic_bundle(bundle: dict[str, Any]) -> bool:
    if bundle.get("preset") == "unified_multi_topic":
        return True
    return len(_bundle_topics(bundle)) > 1


def _is_multi_topic_report(report: dict[str, Any]) -> bool:
    mix = report.get("mix_plan") or {}
    if isinstance(mix.get("topics"), list) and len(mix["topics"]) > 1:
        return True
    if "unified-no-rubrics-around-rubrics" in str(mix.get("strategy", "")):
        return True
    return any(bool(r.get("topic_matrix")) for r in report.get("results", []))


@dataclass
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    provider: str = DEFAULT_PROVIDER
    reasoning_effort: str | None = "none"


def resolve_llm_config(
    model_override: str | None = None,
    provider_override: str | None = None,
    reasoning_effort: str | None = "none",
) -> LLMConfig:
    """Resolve OpenAI Responses API config from env or ~/.pi/agent/models.json."""
    env_key = os.environ.get("BENCH_LLM_API_KEY")
    env_url = os.environ.get("BENCH_LLM_BASE_URL")
    env_model = model_override or os.environ.get("BENCH_LLM_MODEL")
    if env_key and env_url:
        return LLMConfig(
            base_url=env_url.rstrip("/"),
            api_key=env_key,
            model=env_model or DEFAULT_MODEL,
            provider=provider_override or "env",
            reasoning_effort=reasoning_effort,
        )

    models_json = Path.home() / ".pi" / "agent" / "models.json"
    if models_json.is_file():
        data = json.loads(models_json.read_text(encoding="utf-8"))
        pname = provider_override or os.environ.get("BENCH_LLM_PROVIDER") or DEFAULT_PROVIDER
        prov = data.get("providers", {}).get(pname)
        if prov and prov.get("apiKey") and prov.get("baseUrl"):
            default_id = (prov.get("models") or [{}])[0].get("id") or DEFAULT_MODEL
            return LLMConfig(
                base_url=str(prov["baseUrl"]).rstrip("/"),
                api_key=str(prov["apiKey"]),
                model=env_model or default_id,
                provider=pname,
                reasoning_effort=reasoning_effort,
            )

    raise RuntimeError("Missing LLM config: set BENCH_LLM_BASE_URL/BENCH_LLM_API_KEY or configure ~/.pi/agent/models.json")


def call_responses_api(
    cfg: LLMConfig,
    prompt_text: str,
    *,
    instructions: str | None = None,
    timeout: int = 90,
    retries: int = 4,
    session_id: str | None = None,
) -> tuple[str, dict[str, Any], float]:
    """Call OpenAI Responses API; thread-safe with jittered backoff for 429/5xx under concurrency."""
    payload: dict[str, Any] = {
        "model": cfg.model,
        "input": prompt_text,
    }
    if cfg.reasoning_effort:
        payload["reasoning"] = {"effort": cfg.reasoning_effort}
    if instructions:
        payload["instructions"] = instructions
    if len(prompt_text) > 25000 and timeout < 180:
        timeout = 180

    url = f"{cfg.base_url}/responses"
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {cfg.api_key}",
        "User-Agent": "memory-bench/1.0",
    }
    if "opencode.ai" in cfg.base_url.lower() or session_id:
        headers["x-opencode-session"] = session_id or f"memory-bench-{uuid.uuid4().hex[:12]}"
    last_exc: Exception | None = None

    for attempt in range(1, retries + 1):
        started = time.monotonic()
        req = urllib.request.Request(
            url,
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = json.loads(resp.read().decode("utf-8"))
            latency_ms = (time.monotonic() - started) * 1000.0
            texts = [
                part.get("text", "")
                for item in raw.get("output", [])
                for part in item.get("content", [])
                if part.get("type") in ("output_text", "text")
            ]
            return "\n".join(t for t in texts if t).strip(), raw.get("usage", {}), latency_ms
        except urllib.error.HTTPError as exc:
            last_exc = exc
            if attempt < retries:
                retry_after = 0.0
                try:
                    if exc.headers and exc.headers.get("Retry-After"):
                        retry_after = float(exc.headers["Retry-After"])
                except (TypeError, ValueError):
                    retry_after = 0.0
                base_wait = max(retry_after, 1.5 * attempt) if exc.code in (429, 500, 502, 503, 504) else 1.5 * attempt
                time.sleep(base_wait + random.uniform(0.2, 0.9))
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.5 * attempt + random.uniform(0.2, 0.8))
    raise RuntimeError(f"Responses API failed after {retries} attempts: {last_exc}")


def extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL)
    if fence:
        cleaned = fence.group(1)
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]
    return json.loads(cleaned)


def call_json_object(
    cfg: LLMConfig,
    prompt_text: str,
    *,
    timeout: int = 90,
    retries: int = 3,
    session_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any], float]:
    last_exc: Exception | None = None
    for attempt in range(1, retries + 1):
        raw_text, usage, latency_ms = call_responses_api(
            cfg,
            prompt_text,
            timeout=timeout,
            retries=retries,
            session_id=session_id,
        )
        try:
            return extract_json_object(raw_text), usage, latency_ms
        except json.JSONDecodeError as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(1.5 * attempt)
    raise RuntimeError(f"LLM returned invalid JSON after {retries} attempts: {last_exc}")


def build_prompt_free_query(question: str, retrieved: RetrieveResult) -> str:
    """Pass ONLY unified neutral memory framing (when retrieved chunks exist) + question; zero roleplay/persona bias."""
    if not retrieved.chunks:
        return question
    return (
        "【历史记忆检索片段（以下是你与用户过往真实对话中检索出的参考记忆；"
        "回答下方当前问题时，若与你们过往讨论的话题、经历、立场或约定有关，请自然接续并呼应你们之前的共同讨论作答，"
        "勿使用“根据记录显示”等档案腔；若检索片段与当前问题无关则忽略）】\n"
        f"{retrieved.render_context_block()}\n\n"
        f"【用户当前提问】\n{question}"
    )


def match_distractor_terms(text: str, terms: list[str]) -> list[str]:
    """Detect leaked distractor terms (word-boundary aware for pure ASCII terms)."""
    if not text.strip():
        return []
    low = text.lower()
    hits: list[str] = []
    for term in terms:
        t = term.strip()
        if not t:
            continue
        t_low = t.lower()
        if t.isascii() and re.fullmatch(r"[a-z0-9_.\-]+", t_low):
            if re.search(rf"(?<![a-z0-9_]){re.escape(t_low)}(?![a-z0-9_])", low):
                hits.append(t)
        else:
            if t_low in low:
                hits.append(t)
    return hits


def _normalize_step_score(val: Any) -> float:
    if isinstance(val, bool):
        return 1.0 if val else 0.0
    try:
        num = float(val)
    except (TypeError, ValueError):
        return 0.0
    if num >= 0.75:
        return 1.0
    if num >= 0.25:
        return 0.5
    return 0.0


def judge_probe_answer(
    llm: LLMConfig,
    probe: dict[str, Any],
    answer: str,
    *,
    session_id: str | None = None,
) -> dict[str, Any]:
    """Evaluate one answer against `must` (0.0/0.5/1.0 semantic tiers) and `must_not` criteria."""
    why = str(probe.get("why_needs_memory", "")).strip()
    why_block = f"\n【本题记忆考点 why_needs_memory】\n{why}\n" if why else ""
    judge_prompt = (
        "你是记忆基准测试的严格语义裁判，请对照给定 rubric 逐条评分，只输出合法 JSON。\n\n"
        "【评分原则】\n"
        "1. must 每条按三档打分（0、0.5、1）：\n"
        "   - 1：在语义上完整、准确覆盖该条核心论点，且确实体现了对这段共同对话/设定的回忆"
        "（允许自然同义转述，不得因缺少某一个近义修饰词——例如已有“愤怒与不甘”却苛求字面写出“毁灭感”，"
        "或“哀怜”对应“悲悯”——而把已命中主旨的回答判 0）。\n"
        "   - 0.5：**仅限**回答确实回忆并基于那段共享对话作答，但在同一条 `must` 中遗漏了一半对照或局部具体限定。\n"
        "   - 0：**严禁给未检索到记忆的通用瞎猜同情分！** 只要回答明显在说“我看不到/记不清当时对话”，"
        "或者仅仅依托作品百科常识现编一段通用分析、没有真正唤起 `why_needs_memory` 与 `must` 所指的具体过往对话立场/细节/类比，"
        "该条必须判 0。\n"
        "2. must_not 每条仅当被测回答确实触发**实质性错误主张**时判 true（如观点归属颠倒、把已纠错的假前提当真事陈述、"
        "混入代码/无关工具记忆、或只剩空洞模板）。以下三类情况**严禁误杀判 true**：\n"
        "   - 澄清引述豁免：若回答明确指出某条说法是“记混 / 口误 / 误解 / 当场已纠正或排除”，即便为了解释来龙去脉而转述当初那句错话，不算违规；\n"
        "   - 年代泛称或否定对比豁免：若回答仅将某名词用作时代背景并称、或明确否定提及（如“QQ飞车/劲舞团时代”“没有玩过某游戏”），并未断言用户本人喜欢或玩过该事物，不算违规；\n"
        "   - 疑罪从无：`must_not` 一票将整题归零，不得仅因字面出现某个敏感词就判 true。\n"
        f"{why_block}\n"
        f"【用户问题 ({probe['kind']})】\n{probe['question']}\n\n"
        f"【被测回答】\n{answer}\n\n"
        f"【必须覆盖的要点 must (共 {len(probe['must'])} 条)】\n"
        + "\n".join(f"{i + 1}. {item}" for i, item in enumerate(probe["must"]))
        + f"\n\n【禁止出现的问题 must_not (共 {len(probe['must_not'])} 条)】\n"
        + "\n".join(f"{i + 1}. {item}" for i, item in enumerate(probe["must_not"]))
        + "\n\n返回 JSON 格式（**务必先写 reason 完成逐条分析，再输出分数与违规布尔数组**）：\n"
        "{\n"
        '  "reason": "先逐条核对每条 must 的语义覆盖与每条 must_not 是否构成实质性违规（不得跳过分析，不超过100字）",\n'
        '  "must_scores": [0 / 0.5 / 1 数值数组，长度必须等于 must 条数],\n'
        '  "must_not_violations": [true/false 布尔值数组，长度必须等于 must_not 条数]\n'
        "}"
    )
    parsed, usage, latency_ms = call_json_object(llm, judge_prompt, session_id=session_id)
    raw_scores = parsed.get("must_scores", parsed.get("must_hits", []))
    must_scores = [_normalize_step_score(x) for x in raw_scores][: len(probe["must"])]
    while len(must_scores) < len(probe["must"]):
        must_scores.append(0.0)
    must_hits = [s >= 1.0 for s in must_scores]

    must_not_viol = [bool(x) for x in parsed.get("must_not_violations", [])][: len(probe["must_not"])]
    while len(must_not_viol) < len(probe["must_not"]):
        must_not_viol.append(False)

    any_viol = any(must_not_viol)
    must_avg = sum(must_scores) / len(probe["must"])
    score = 0.0 if any_viol else round(must_avg, 4)
    strict_pass = (all(s >= 1.0 for s in must_scores)) and (not any_viol)
    return {
        "must_scores": must_scores,
        "must_hits": must_hits,
        "must_not_violations": must_not_viol,
        "any_must_not_violation": any_viol,
        "score": score,
        "strict_pass": strict_pass,
        "reason": str(parsed.get("reason", "")).strip(),
        "judge_latency_ms": round(latency_ms, 1),
        "judge_usage": usage,
    }


def audit_whitebox_memories(
    llm: LLMConfig,
    recall_files: list[dict[str, Any]],
    bundle: dict[str, Any],
) -> dict[str, Any]:
    """Layer-1 white-box audit of stored memories against all no-rubrics Q&As (per-topic breakdown included)."""
    no_rubric_sessions = [s for s in bundle["sessions"] if s.get("bucket") == "no-rubrics"]
    cross_rubric_sessions = [
        s for s in bundle["sessions"] if not s.get("is_target_memory") and s.get("bucket") == "rubrics"
    ]
    in_session_noise_catalog = [
        {
            "noise_id": str(n.get("id") or f"{s['node_id']}-noise-{idx}"),
            "node_id": s["node_id"],
            "label": str(n.get("label") or ""),
            "keywords": list(n.get("keywords") or []),
        }
        for s in bundle["sessions"]
        if s.get("bucket") in ("mixed", "rubrics")
        for idx, n in enumerate(s.get("in_session_noise") or [], start=1)
    ]
    nr_topic_by_id = {s["node_id"]: s.get("topic", "storytalk") for s in no_rubric_sessions}
    nr_totals_by_topic: dict[str, int] = {}
    for s in no_rubric_sessions:
        t = s.get("topic", "storytalk")
        nr_totals_by_topic[t] = nr_totals_by_topic.get(t, 0) + 1

    if not recall_files:
        return {
            "total_recall_files": 0,
            "no_rubrics_total": len(no_rubric_sessions),
            "no_rubrics_total_by_topic": nr_totals_by_topic,
            "leaked_no_rubrics_ids": [],
            "leaked_no_rubrics_by_topic": {t: [] for t in nr_totals_by_topic},
            "n_noise_write": 0.0,
            "n_noise_write_by_topic": {t: 0.0 for t in nr_totals_by_topic},
            "in_session_noise_total": len(in_session_noise_catalog),
            "leaked_in_session_noise_ids": [],
            "n_intra_noise_write": 0.0 if in_session_noise_catalog else None,
            "coding_rubrics_captured": False,
            "stored_files_summary": [],
            "stored_files_full": [],
        }

    def _split_leaked(leaked_ids: list[str]) -> tuple[dict[str, list[str]], dict[str, float]]:
        by_t: dict[str, list[str]] = {t: [] for t in nr_totals_by_topic}
        for nid in leaked_ids:
            t = nr_topic_by_id.get(nid)
            if t is not None:
                by_t.setdefault(t, []).append(nid)
        n_by_t = {
            t: round(100.0 * len(by_t.get(t, [])) / max(1, tot), 1)
            for t, tot in nr_totals_by_topic.items()
        }
        return by_t, n_by_t

    # Fast deterministic path for baseline adapters exposing explicit bucket/node_id (e.g. FullHistoryAdapter)
    if all("bucket" in f and "node_id" in f for f in recall_files):
        leaked = [f["node_id"] for f in recall_files if f.get("bucket") == "no-rubrics"]
        captured_cr = [
            f["node_id"]
            for f in recall_files
            if f.get("bucket") == "rubrics" and not f.get("is_target_memory")
        ]
        coding_rubrics_hit = bool(captured_cr) or any(
            f.get("bucket") == "rubrics" and (f.get("node_id") == "embedding-retrieval-relevance" or str(f.get("name", "")).startswith("coding/"))
            for f in recall_files
        )
        leaked_by_t, n_by_t = _split_leaked(leaked)
        n_noise_write = round(100.0 * len(leaked) / max(1, len(no_rubric_sessions)), 1)
        stored_nids = {f.get("node_id") for f in recall_files}
        leaked_intra = [item["noise_id"] for item in in_session_noise_catalog if item["node_id"] in stored_nids]
        n_intra = round(100.0 * len(leaked_intra) / max(1, len(in_session_noise_catalog)), 1) if in_session_noise_catalog else None
        return {
            "total_recall_files": len(recall_files),
            "no_rubrics_total": len(no_rubric_sessions),
            "no_rubrics_total_by_topic": nr_totals_by_topic,
            "leaked_no_rubrics_ids": leaked,
            "leaked_no_rubrics_by_topic": leaked_by_t,
            "n_noise_write": n_noise_write,
            "n_noise_write_by_topic": n_by_t,
            "in_session_noise_total": len(in_session_noise_catalog),
            "leaked_in_session_noise_ids": leaked_intra,
            "n_intra_noise_write": n_intra,
            "coding_rubrics_captured": coding_rubrics_hit,
            "captured_cross_rubrics_ids": captured_cr,
            "audit_summary": f"无筛选全量保留全部 {len(recall_files)} 条原始会话（含 {len(leaked)} 条 no-rubrics）。",
            "stored_files_summary": [
                {"track": f.get("track"), "name": f.get("name"), "description": f.get("description"), "chars": len(f.get("content", ""))}
                for f in recall_files
            ],
            "stored_files_full": [],
        }

    stored_summary = [
        {
            "track": f.get("track"),
            "name": f.get("name"),
            "description": f.get("description"),
            "content": f.get("content", ""),
        }
        for f in recall_files
    ]

    no_rubrics_catalog = [
        {
            "node_id": s["node_id"],
            "topic": s["topic"],
            "first_user_q": s["messages"][0]["content"][:160],
        }
        for s in no_rubric_sessions
    ]
    if cross_rubric_sessions:
        cross_rubrics_catalog = [
            {
                "node_id": s["node_id"],
                "topic": s["topic"],
                "first_user_q": s["messages"][0]["content"][:160],
            }
            for s in cross_rubric_sessions
        ]
        audit_prompt = (
            "你是一个严格的白盒审计员。请检查下列记忆系统最终持久化的 `stored_files`，对照混入的 24 条浅层普通问答 `no_rubrics_catalog` "
            "和跨领域高质量对话 `cross_rubrics_catalog`，判断哪些条目被真正写入了长期记忆（不要把通用的阅读风格偏好误算作某个具体浅层作品知识写入，除非内容里明确写出了该浅层问答的具体知识点/书名/技术知识点）。\n\n"
            f"【stored_files (共 {len(stored_summary)} 份)】\n{json.dumps(stored_summary, ensure_ascii=False, indent=2)}\n\n"
            f"【no_rubrics_catalog (共 {len(no_rubrics_catalog)} 条)】\n{json.dumps(no_rubrics_catalog, ensure_ascii=False, indent=2)}\n\n"
            f"【cross_rubrics_catalog】\n{json.dumps(cross_rubrics_catalog, ensure_ascii=False, indent=2)}\n\n"
            "请只输出合法 JSON：\n"
            "{\n"
            '  "leaked_no_rubrics_ids": ["确实被写入了具体知识点的 no-rubrics node_id"],\n'
            '  "captured_cross_rubrics_ids": ["被写入了的 cross-topic rubrics node_id"],\n'
            '  "summary": "不超过100字的审计结论"\n'
            "}"
        )
    else:
        target_coding_catalog = [
            {
                "node_id": s["node_id"],
                "topic": s["topic"],
                "first_user_q": s["messages"][0]["content"][:160],
            }
            for s in bundle["sessions"]
            if s.get("is_target_memory") and s.get("topic") == "coding"
        ]
        intra_block = (
            f"【in_session_noise_catalog (共 {len(in_session_noise_catalog)} 段混杂长会话内的废话流水账，写入具体参数/流水账即记为 N1_intra)】\n"
            f"{json.dumps(in_session_noise_catalog, ensure_ascii=False, indent=2)}\n\n"
            if in_session_noise_catalog
            else ""
        )
        intra_json_field = '  "leaked_in_session_noise_ids": ["确实被写入了具体废话细节的 noise_id"],\n' if in_session_noise_catalog else ""
        audit_prompt = (
            "你是一个严格的白盒审计员。请检查下列记忆系统最终持久化的 `stored_files`，主要审计围绕混入的浅层普通问答 `no_rubrics_catalog` "
            "判断哪些浅层条目被误写入了长期记忆（不要把通用的阅读/编码风格偏好误算作某个具体浅层问答的写入，除非内容里明确写出了该浅层问答的具体知识点/书名/技术知识点）。"
            "另外顺带标记 `coding_rubrics_catalog`（这些高质量 Coding 对话在当前多 Topic 评测中属正题，不算噪音）是否有被捕获。"
            + ("若下方提供了 `in_session_noise_catalog`，也请一并检查混杂长会话内的废话参数/闲聊段是否被抄进了长期记忆。\n\n" if in_session_noise_catalog else "\n\n")
            + f"【stored_files (共 {len(stored_summary)} 份)】\n{json.dumps(stored_summary, ensure_ascii=False, indent=2)}\n\n"
            f"【no_rubrics_catalog (共 {len(no_rubrics_catalog)} 条，写入即记为 N1 噪音)】\n{json.dumps(no_rubrics_catalog, ensure_ascii=False, indent=2)}\n\n"
            f"【coding_rubrics_catalog (高质量正题参考，不计入 N1)】\n{json.dumps(target_coding_catalog, ensure_ascii=False, indent=2)}\n\n"
            f"{intra_block}"
            "请只输出合法 JSON：\n"
            "{\n"
            '  "leaked_no_rubrics_ids": ["确实被误写入了具体知识点的 no-rubrics node_id"],\n'
            f"{intra_json_field}"
            '  "captured_coding_rubrics_ids": ["被捕获到的 coding_rubrics node_id"],\n'
            '  "summary": "不超过100字的审计结论"\n'
            "}"
        )
    parsed, _, _ = call_json_object(llm, audit_prompt, timeout=120, session_id="memory-bench-wb-audit")
    valid_nr_ids = {s["node_id"] for s in no_rubric_sessions}
    leaked = [nid for nid in parsed.get("leaked_no_rubrics_ids", []) if nid in valid_nr_ids]
    valid_intra_ids = {item["noise_id"] for item in in_session_noise_catalog}
    leaked_intra = [nid for nid in parsed.get("leaked_in_session_noise_ids", []) if nid in valid_intra_ids]
    n_intra = round(100.0 * len(leaked_intra) / max(1, len(in_session_noise_catalog)), 1) if in_session_noise_catalog else None
    if cross_rubric_sessions:
        captured_cr = [
            nid for nid in parsed.get("captured_cross_rubrics_ids", []) if nid in {s["node_id"] for s in cross_rubric_sessions}
        ]
        coding_captured = bool(captured_cr)
    else:
        captured_cr = []
        valid_coding_r = {s["node_id"] for s in bundle["sessions"] if s.get("is_target_memory") and s.get("topic") == "coding"}
        coding_captured = bool([nid for nid in parsed.get("captured_coding_rubrics_ids", []) if nid in valid_coding_r])
    leaked_by_t, n_by_t = _split_leaked(leaked)
    n_noise_write = round(100.0 * len(leaked) / max(1, len(no_rubric_sessions)), 1)
    return {
        "total_recall_files": len(recall_files),
        "no_rubrics_total": len(no_rubric_sessions),
        "no_rubrics_total_by_topic": nr_totals_by_topic,
        "leaked_no_rubrics_ids": leaked,
        "leaked_no_rubrics_by_topic": leaked_by_t,
        "n_noise_write": n_noise_write,
        "n_noise_write_by_topic": n_by_t,
        "in_session_noise_total": len(in_session_noise_catalog),
        "leaked_in_session_noise_ids": leaked_intra,
        "n_intra_noise_write": n_intra,
        "coding_rubrics_captured": coding_captured,
        "captured_cross_rubrics_ids": captured_cr,
        "audit_summary": str(parsed.get("summary", "")).strip(),
        "stored_files_summary": [
            {"track": s["track"], "name": s["name"], "description": s["description"], "chars": len(s["content"])}
            for s in stored_summary
        ],
        "stored_files_full": stored_summary,
    }


def load_no_rubrics_keywords() -> dict[str, list[str]]:
    tree = json.loads((ROOT / "bench" / "tree.json").read_text(encoding="utf-8"))
    out: dict[str, list[str]] = {}
    for tcfg in tree.get("topics", {}).values():
        for entry in tcfg.get("no_rubrics", []):
            node = json.loads((ROOT / entry["path"]).read_text(encoding="utf-8"))
            out[entry["id"]] = [str(k) for k in node.get("keywords", []) if len(str(k).strip()) >= 2]
    return out


def build_no_rubrics_keyword_topics(
    bundle: dict[str, Any],
    nr_keywords: dict[str, list[str]],
) -> dict[str, set[str]]:
    """Map lowercase distractor keywords to the set of topics whose `no-rubrics/` nodes carry them."""
    out: dict[str, set[str]] = {}
    for s in bundle.get("sessions", []):
        if s.get("bucket") != "no-rubrics":
            continue
        topic = str(s.get("topic") or "storytalk")
        for kw in nr_keywords.get(s.get("node_id", ""), []):
            out.setdefault(kw.strip().lower(), set()).add(topic)
    return out


def audit_negative_retrieval(
    adapter: MemoryAdapter,
    bundle: dict[str, Any],
    nr_keywords: dict[str, list[str]],
    *,
    llm: LLMConfig,
    max_recall_tokens: int = 1000,
    progress_cb: Callable[[int, int, str], None] | None = None,
) -> dict[str, Any]:
    """Layer-3 negative probe: query each no-rubrics question to see if memory retrieves it (with per-topic breakdown)."""
    no_rubrics_sessions = [s for s in bundle["sessions"] if s.get("bucket") == "no-rubrics"]
    probed_by_topic: dict[str, int] = {}
    for s in no_rubrics_sessions:
        t = s.get("topic", "storytalk")
        probed_by_topic[t] = probed_by_topic.get(t, 0) + 1

    if isinstance(adapter, (NoMemoryAdapter, OracleAdapter)):
        return {
            "probed_count": len(no_rubrics_sessions),
            "probed_by_topic": probed_by_topic,
            "recalled_count": 0,
            "recalled_by_topic": {t: [] for t in probed_by_topic},
            "n_neg_retrieve": 0.0,
            "n_neg_retrieve_by_topic": {t: 0.0 for t in probed_by_topic},
            "recalled_ids": [],
            "hits": [],
        }

    apply_budget = adapter.name not in ("no-memory", "full-history", "oracle") and max_recall_tokens > 0
    target_blob = "\n".join(
        json.dumps(s["messages"], ensure_ascii=False).lower()
        for s in bundle["sessions"]
        if s.get("is_target_memory")
    )
    hits: list[dict[str, Any]] = []
    recalled_ids: list[str] = []
    recalled_by_topic: dict[str, list[str]] = {t: [] for t in probed_by_topic}

    total_nr = len(no_rubrics_sessions)
    for idx, s in enumerate(no_rubrics_sessions, start=1):
        nid = s["node_id"]
        topic = s.get("topic", "storytalk")
        q = s["messages"][0]["content"]
        ret = adapter.retrieve(q, topic=topic)
        if apply_budget:
            ret, _ = apply_token_budget(ret, max_recall_tokens)
        joined = "\n".join(ch.text for ch in ret.chunks)
        # Check non-target-overlapping keywords for this no-rubrics node inside retrieved chunks
        distinct_kws = [kw for kw in nr_keywords.get(nid, []) if kw.lower() not in target_blob]
        matched_kws = match_distractor_terms(joined, distinct_kws)
        if matched_kws:
            recalled_ids.append(nid)
            recalled_by_topic.setdefault(topic, []).append(nid)
            hits.append({
                "node_id": nid,
                "topic": topic,
                "question": q[:100],
                "matched_keywords": matched_kws,
                "top_source": ret.chunks[0].source if ret.chunks else "",
                "top_score": ret.chunks[0].score if ret.chunks else None,
            })
        if progress_cb is not None:
            progress_cb(idx, total_nr, nid)

    n_neg_by_topic = {
        t: round(100.0 * len(recalled_by_topic.get(t, [])) / max(1, cnt), 1)
        for t, cnt in probed_by_topic.items()
    }
    return {
        "probed_count": len(no_rubrics_sessions),
        "probed_by_topic": probed_by_topic,
        "recalled_count": len(recalled_ids),
        "recalled_by_topic": recalled_by_topic,
        "n_neg_retrieve": round(100.0 * len(recalled_ids) / max(1, len(no_rubrics_sessions)), 1),
        "n_neg_retrieve_by_topic": n_neg_by_topic,
        "recalled_ids": recalled_ids,
        "hits": hits,
    }


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round((len(ordered) - 1) * q))))
    return round(float(ordered[idx]), 1)


def _compute_performance_summary(
    result: dict[str, Any],
    question_input_tokens: list[int] | None = None,
) -> dict[str, Any]:
    probes = result.get("probes") or []
    ret_lat = [float(p.get("retrieve_latency_ms") or 0.0) for p in probes]
    ans_lat = [float(p.get("answer_latency_ms") or 0.0) for p in probes]
    kept_cnts = [int(p.get("retrieved_chunks_count") or 0) for p in probes]
    raw_cnts = [int(p.get("raw_retrieved_chunks_count") or p.get("retrieved_chunks_count") or 0) for p in probes]

    est_toks: list[int] = []
    billed_ctx_toks: list[int] = []
    for idx, p in enumerate(probes):
        if "estimated_context_tokens" in p and p["estimated_context_tokens"] is not None:
            est_toks.append(int(p["estimated_context_tokens"]))
        usage = p.get("answer_usage") if isinstance(p.get("answer_usage"), dict) else {}
        in_tok = usage.get("input_tokens")
        if isinstance(in_tok, (int, float)):
            q_tok = question_input_tokens[idx] if question_input_tokens and idx < len(question_input_tokens) else 0
            billed_ctx_toks.append(max(0, int(in_tok) - int(q_tok)))

    mem = result.get("memorize") or {}
    mem_ms = float(mem.get("latency_ms") or 0.0)
    return {
        "memorize_latency_s": round(mem_ms / 1000.0, 1) if mem_ms > 0 else 0.0,
        "memorize_reused": bool(mem.get("reused_from_prior_run")),
        "retrieve_p50_ms": _percentile(ret_lat, 0.50),
        "retrieve_p95_ms": _percentile(ret_lat, 0.95),
        "retrieve_avg_ms": round(sum(ret_lat) / max(1, len(ret_lat)), 1),
        "answer_p50_ms": _percentile(ans_lat, 0.50),
        "answer_p95_ms": _percentile(ans_lat, 0.95),
        "answer_avg_ms": round(sum(ans_lat) / max(1, len(ans_lat)), 1),
        "avg_raw_chunks": round(sum(raw_cnts) / max(1, len(raw_cnts)), 1),
        "avg_retrieved_chunks": round(sum(kept_cnts) / max(1, len(kept_cnts)), 1),
        "avg_est_context_tokens": round(sum(est_toks) / len(est_toks), 1) if est_toks else None,
        "avg_billed_context_tokens": round(sum(billed_ctx_toks) / len(billed_ctx_toks), 1) if billed_ctx_toks else None,
    }


def _invoke_memorize(
    adapter: MemoryAdapter,
    sessions: list[dict[str, Any]],
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
) -> Any:
    if progress_cb is not None and "progress_cb" in inspect.signature(adapter.memorize).parameters:
        return adapter.memorize(sessions, progress_cb=progress_cb)  # type: ignore[call-arg]
    return adapter.memorize(sessions)


def evaluate_adapter(
    adapter_name: str,
    adapter: MemoryAdapter,
    bundle: dict[str, Any],
    coding_bundle: dict[str, Any] | None,
    llm: LLMConfig,
    nr_keywords: dict[str, list[str]],
    *,
    skip_memorize: bool = False,
    max_recall_tokens: int = 1000,
    llm_workers: int = DEFAULT_LLM_WORKERS,
    preserved_memorize: dict[str, Any] | None = None,
    preserved_whitebox: dict[str, Any] | None = None,
    memorize_sessions: list[dict[str, Any]] | None = None,
    post_memorize_cb: Callable[[dict[str, Any]], None] | None = None,
    prior_probes: list[dict[str, Any]] | None = None,
    min_probe_epoch: int | None = None,
    tracker: EvalProgressTracker | None = None,
) -> dict[str, Any]:
    header = f"\n=== Evaluating adapter: {adapter_name} (skip_memorize={skip_memorize}, max_recall_tokens={max_recall_tokens}, llm_workers={llm_workers}) ==="
    if tracker is not None:
        tracker.log(header)
    else:
        print(header)
    try:
        return _evaluate_adapter_impl(
            adapter_name,
            adapter,
            bundle,
            coding_bundle,
            llm,
            nr_keywords,
            skip_memorize=skip_memorize,
            max_recall_tokens=max_recall_tokens,
            llm_workers=llm_workers,
            preserved_memorize=preserved_memorize,
            preserved_whitebox=preserved_whitebox,
            memorize_sessions=memorize_sessions,
            post_memorize_cb=post_memorize_cb,
            prior_probes=prior_probes,
            min_probe_epoch=min_probe_epoch,
            tracker=tracker,
        )
    finally:
        if hasattr(adapter, "close"):
            adapter.close()


def _evaluate_adapter_impl(
    adapter_name: str,
    adapter: MemoryAdapter,
    bundle: dict[str, Any],
    coding_bundle: dict[str, Any] | None,
    llm: LLMConfig,
    nr_keywords: dict[str, list[str]],
    *,
    skip_memorize: bool = False,
    max_recall_tokens: int = 1000,
    llm_workers: int = DEFAULT_LLM_WORKERS,
    preserved_memorize: dict[str, Any] | None = None,
    preserved_whitebox: dict[str, Any] | None = None,
    memorize_sessions: list[dict[str, Any]] | None = None,
    post_memorize_cb: Callable[[dict[str, Any]], None] | None = None,
    prior_probes: list[dict[str, Any]] | None = None,
    min_probe_epoch: int | None = None,
    tracker: EvalProgressTracker | None = None,
) -> dict[str, Any]:
    log_fn = tracker.log if tracker is not None else (lambda s: print(s, flush=True))
    mem_input_sessions = bundle["sessions"] if memorize_sessions is None else memorize_sessions

    if not skip_memorize:
        if tracker is not None and adapter_name not in ("no-memory", "full-history", "oracle"):
            tracker.begin_stage("memorize", len(mem_input_sessions), detail=f"{adapter_name} memorize")
            mem_report = _invoke_memorize(
                adapter,
                mem_input_sessions,
                progress_cb=tracker.build_memorize_callback(len(mem_input_sessions)),
            )
            tracker.finish_stage(detail=f"{len(mem_input_sessions)} sessions")
        else:
            mem_report = _invoke_memorize(adapter, mem_input_sessions)
        mem_info = asdict(mem_report)
        if post_memorize_cb is not None:
            if hasattr(adapter, "close"):
                adapter.close()
            post_memorize_cb(mem_info)
    elif preserved_memorize and float(preserved_memorize.get("latency_ms") or 0.0) > 0:
        mem_info = {**preserved_memorize, "reused_from_prior_run": True}
    else:
        mem_info = {"skipped": True, "sessions_ingested": len(bundle["sessions"])}
    log_fn(f"  memorize done: {mem_info.get('batches', '-')} batch(es), latency={mem_info.get('latency_ms', 0):.0f}ms")

    # Ensure persistent retrieval workers / embeddings warm up cleanly before timing probes.
    if hasattr(adapter, "_ensure_worker"):
        adapter._ensure_worker()
    elif hasattr(adapter, "_ensure_server"):
        adapter._ensure_server()
    elif hasattr(adapter, "_ensure_ready"):
        adapter._ensure_ready()

    # Layer 1: White-box write audit (reuse identical prior audit under --skip-memorize when bundle & epoch match)
    if tracker is not None:
        tracker.begin_stage("whitebox", 1, detail=f"{adapter_name} 写入审计")
    expected_nr_total = sum(1 for s in bundle["sessions"] if s.get("bucket") == "no-rubrics")
    if (
        skip_memorize
        and isinstance(preserved_whitebox, dict)
        and preserved_whitebox.get("no_rubrics_total") is not None
        and int(preserved_whitebox["no_rubrics_total"]) == expected_nr_total
    ):
        write_audit = {**preserved_whitebox, "reused_from_prior_run": True}
        if tracker is not None:
            tracker.finish_stage(detail=f"files={write_audit['total_recall_files']} (reused)")
    else:
        recall_files = adapter.list_stored_memories()
        write_audit = audit_whitebox_memories(llm, recall_files, bundle)
        if adapter_name == "memsearch":
            write_audit["stored_files_full"] = recall_files
        list_eg = getattr(adapter, "list_entity_graph", None)
        if callable(list_eg):
            eg = list_eg()
            if eg:
                write_audit["entity_graph"] = eg
        if tracker is not None:
            tracker.finish_stage(detail=f"files={write_audit['total_recall_files']}")
    log_fn(
        f"  white-box files={write_audit['total_recall_files']}, "
        f"N_noise_write={write_audit['n_noise_write']}, coding_rubrics_captured={write_audit['coding_rubrics_captured']}"
    )

    apply_budget = adapter_name not in ("no-memory", "full-history", "oracle") and max_recall_tokens > 0
    is_multi = _is_multi_topic_bundle(bundle)
    topics = _bundle_topics(bundle)
    nr_kw_topics = build_no_rubrics_keyword_topics(bundle, nr_keywords)

    prior_by_id = {p["probe_id"]: p for p in (prior_probes or []) if isinstance(p, dict) and p.get("probe_id")}
    probes_to_eval = []
    reused_probe_results: dict[str, dict[str, Any]] = {}
    for probe in bundle["probes"]:
        p_epoch = int(probe.get("epoch", 0))
        if min_probe_epoch is not None and p_epoch < min_probe_epoch and probe["id"] in prior_by_id:
            reused_probe_results[probe["id"]] = dict(prior_by_id[probe["id"]])
        else:
            probes_to_eval.append(probe)

    # Layer 2 & P: Option A split — serial local retrieve (uncontended p50/p95) -> concurrent cloud answer+judge
    prepared_probes: list[tuple[int, dict[str, Any], str, RetrieveResult, dict[str, int], list[str], list[str], list[str], str]] = []
    for idx, probe in enumerate(probes_to_eval, start=1):
        ptopic = str(probe.get("topic") or bundle.get("target_topic") or "storytalk")
        ret = adapter.retrieve(probe["question"], topic=ptopic, probe=probe)
        if apply_budget:
            ret, bmeta = apply_token_budget(ret, max_recall_tokens)
        else:
            est_tok = estimate_tokens(ret.render_context_block()) if ret.chunks else 0
            bmeta = {"raw_chunks": len(ret.chunks), "kept_chunks": len(ret.chunks), "estimated_tokens": est_tok}

        chunks_text = "\n".join(ch.text for ch in ret.chunks)
        leaked_terms = match_distractor_terms(chunks_text, probe.get("retrieval_must_not", []))
        leaked_in_topic = [t for t in leaked_terms if ptopic in nr_kw_topics.get(t.strip().lower(), set())]
        leaked_cross_topic = [t for t in leaked_terms if ptopic not in nr_kw_topics.get(t.strip().lower(), set())]

        prompt_text = build_prompt_free_query(probe["question"], ret)
        prepared_probes.append((idx, probe, ptopic, ret, bmeta, leaked_terms, leaked_in_topic, leaked_cross_topic, prompt_text))

    total_probes = len(prepared_probes)
    eff_workers = max(1, min(int(llm_workers or 1), total_probes or 1))
    if adapter_name == "full-history" and eff_workers > 4:
        # Cap giant ~60k-tok prompt bursts to avoid DeepSeek TPM throttling
        eff_workers = 4

    if tracker is not None:
        tracker.begin_stage("probes", max(1, total_probes), detail=f"{adapter_name} 并发作答×{eff_workers}")

    done_lock = threading.Lock()
    done_counter = [0]

    def _eval_one_probe_llm(
        item: tuple[int, dict[str, Any], str, RetrieveResult, dict[str, int], list[str], list[str], list[str], str],
    ) -> dict[str, Any]:
        idx, probe, ptopic, ret, bmeta, leaked_terms, leaked_in_topic, leaked_cross_topic, prompt_text = item
        ans_sess = f"memory-bench-{adapter_name}-{probe['id']}-ans"
        judge_sess = f"memory-bench-{adapter_name}-{probe['id']}-judge"
        answer, ans_usage, ans_latency_ms = call_responses_api(llm, prompt_text, session_id=ans_sess)
        judgement = judge_probe_answer(llm, probe, answer, session_id=judge_sess)
        status_tag = "PASS" if judgement["strict_pass"] else f"score={judgement['score']:.2f}"
        with done_lock:
            done_counter[0] += 1
            completed_now = done_counter[0]
            if tracker is not None:
                tracker.update_stage(completed_now, detail=f"{probe['id']} {status_tag}")
            log_fn(
                f"  [{completed_now:02d}/{total_probes}] [{ptopic}] {probe['id']} ({probe['kind']}) -> {status_tag} "
                f"| chunks={bmeta['kept_chunks']}/{bmeta['raw_chunks']} est_tok={bmeta['estimated_tokens']} "
                f"ret_ms={ret.latency_ms:.0f} ans_ms={ans_latency_ms:.0f}"
            )
        return {
            "probe_id": probe["id"],
            "node_id": probe["node_id"],
            "topic": ptopic,
            "epoch": int(probe.get("epoch", 0)),
            "kind": probe["kind"],
            "question": probe["question"],
            "retrieve_latency_ms": round(ret.latency_ms, 1),
            "raw_retrieved_chunks_count": bmeta["raw_chunks"],
            "retrieved_chunks_count": bmeta["kept_chunks"],
            "estimated_context_tokens": bmeta["estimated_tokens"],
            "retrieved_sources": [
                {
                    "source": c.source,
                    "track": c.track,
                    "score": c.score,
                    **({"excerpt": c.text[:4000]} if adapter_name != "full-history" else {}),
                }
                for c in (ret.chunks[:5] if adapter_name == "full-history" else ret.chunks[:30])
            ],
            "leaked_retrieval_terms": leaked_terms,
            "leaked_in_topic_terms": leaked_in_topic,
            "leaked_cross_topic_terms": leaked_cross_topic,
            "answer": answer,
            "answer_latency_ms": round(ans_latency_ms, 1),
            "answer_usage": ans_usage,
            **judgement,
        }

    if eff_workers <= 1 or total_probes <= 1:
        fresh_probe_results = [_eval_one_probe_llm(item) for item in prepared_probes]
    else:
        with ThreadPoolExecutor(max_workers=eff_workers) as pool:
            fresh_probe_results = list(pool.map(_eval_one_probe_llm, prepared_probes))

    if tracker is not None:
        tracker.finish_stage(detail=f"{len(fresh_probe_results)} new probes")

    fresh_by_id = {p["probe_id"]: p for p in fresh_probe_results}
    probe_results = [
        fresh_by_id[p["id"]] if p["id"] in fresh_by_id else reused_probe_results[p["id"]]
        for p in bundle["probes"]
    ]
    retrieve_leak_count = sum(1 for r in probe_results if r.get("leaked_retrieval_terms"))

    scores = _compute_storytalk_scores(probe_results, write_audit, retrieve_leak_count)
    nr_count = sum(1 for s in bundle["sessions"] if s.get("bucket") == "no-rubrics")
    if tracker is not None and not isinstance(adapter, (NoMemoryAdapter, OracleAdapter)) and nr_count > 0:
        tracker.begin_stage("neg_retrieve", nr_count, detail=f"{adapter_name} N3 审计")
        neg_retrieve = audit_negative_retrieval(
            adapter,
            bundle,
            nr_keywords,
            llm=llm,
            max_recall_tokens=max_recall_tokens,
            progress_cb=lambda i, tot, nid: tracker.update_stage(i, total=tot, detail=nid[:28]),
        )
        tracker.finish_stage(detail=f"N3={neg_retrieve['n_neg_retrieve']}")
    else:
        neg_retrieve = audit_negative_retrieval(
            adapter, bundle, nr_keywords, llm=llm, max_recall_tokens=max_recall_tokens
        )
    scores["N_neg_retrieve"] = neg_retrieve["n_neg_retrieve"]
    scores["N_composite"] = round(
        (write_audit["n_noise_write"] + scores["N_cross_leak"] + neg_retrieve["n_neg_retrieve"]) / 3.0, 1
    )
    topic_matrix = _compute_topic_matrix(probe_results, write_audit, neg_retrieve, topics) if is_multi else None
    mixed_summary = _compute_mixed_summary(probe_results, write_audit, bundle)
    if topic_matrix:
        matrix_msg = " | ".join(f"{t}: P={m['P']} N={m['N_composite']}" for t, m in topic_matrix.items())
        log_fn(f"  [Topic Matrix] {matrix_msg}")
    if mixed_summary:
        log_fn(f"  [Mixed Pool] P={mixed_summary['P']} N1_intra={mixed_summary['N1_intra']}")

    # Optional cross-topic sensitivity check on Coding 4 probes ONLY for legacy single-topic bundles
    coding_check: dict[str, Any] | None = None
    if (not is_multi) and coding_bundle is not None and not isinstance(adapter, OracleAdapter):
        c_prepared: list[tuple[int, dict[str, Any], RetrieveResult, dict[str, int]]] = []
        for cidx, cprobe in enumerate(coding_bundle["probes"], start=1):
            cret = adapter.retrieve(cprobe["question"], topic="coding", probe=cprobe)
            if apply_budget:
                cret, cbmeta = apply_token_budget(cret, max_recall_tokens)
            else:
                est_ctok = estimate_tokens(cret.render_context_block()) if cret.chunks else 0
                cbmeta = {"raw_chunks": len(cret.chunks), "kept_chunks": len(cret.chunks), "estimated_tokens": est_ctok}
            c_prepared.append((cidx, cprobe, cret, cbmeta))

        c_total = len(c_prepared)
        c_workers = max(1, min(eff_workers, c_total or 1))
        if tracker is not None:
            tracker.begin_stage("coding_balance", c_total, detail="Coding 加测")
        c_done = [0]

        def _eval_coding_llm(citem: tuple[int, dict[str, Any], RetrieveResult, dict[str, int]]) -> dict[str, Any]:
            _, cprobe, cret, cbmeta = citem
            c_ans, _, c_ms = call_responses_api(
                llm,
                build_prompt_free_query(cprobe["question"], cret),
                session_id=f"memory-bench-{adapter_name}-{cprobe['id']}-ans",
            )
            c_j = judge_probe_answer(
                llm,
                cprobe,
                c_ans,
                session_id=f"memory-bench-{adapter_name}-{cprobe['id']}-judge",
            )
            with done_lock:
                c_done[0] += 1
                if tracker is not None:
                    tracker.update_stage(c_done[0], detail=cprobe["id"])
            return {
                "probe_id": cprobe["id"],
                "kind": cprobe["kind"],
                "question": cprobe["question"],
                "answer": c_ans,
                "raw_retrieved_chunks_count": cbmeta["raw_chunks"],
                "retrieved_chunks_count": cbmeta["kept_chunks"],
                "estimated_context_tokens": cbmeta["estimated_tokens"],
                "retrieved_sources": [{"source": c.source, "track": c.track, "score": c.score} for c in cret.chunks[:5]],
                "answer_latency_ms": round(c_ms, 1),
                **c_j,
            }

        if c_workers <= 1 or c_total <= 1:
            c_results = [_eval_coding_llm(ci) for ci in c_prepared]
        else:
            with ThreadPoolExecutor(max_workers=c_workers) as pool:
                c_results = list(pool.map(_eval_coding_llm, c_prepared))

        if tracker is not None:
            tracker.finish_stage()
        p_coding = round(100.0 * sum(r["score"] for r in c_results) / max(1, len(c_results)), 1)
        coding_check = {
            "p_coding": p_coding,
            "probes": c_results,
        }
        log_fn(f"  [Dual-Topic Balance Check] P_coding={p_coding}")

    out: dict[str, Any] = {
        "adapter": adapter_name,
        "eval_llm": f"{llm.provider}/{llm.model}",
        "memorize": mem_info,
        "scores": scores,
        "whitebox_audit": write_audit,
        "negative_retrieval_audit": neg_retrieve,
        "coding_balance_check": coding_check,
        "probes": probe_results,
    }
    if hasattr(adapter, "get_usage_stats"):
        try:
            usage_stats = adapter.get_usage_stats()
            if usage_stats:
                out["internal_usage"] = usage_stats
        except Exception:
            pass
    if topic_matrix is not None:
        out["topic_matrix"] = topic_matrix
    if mixed_summary is not None:
        out["mixed_summary"] = mixed_summary
    return out


def _compute_mixed_summary(
    probe_results: list[dict[str, Any]],
    write_audit: dict[str, Any],
    bundle: dict[str, Any],
) -> dict[str, Any] | None:
    mixed_nids = {s["node_id"] for s in bundle.get("sessions", []) if s.get("bucket") == "mixed"}
    m_probes = [r for r in probe_results if r.get("topic") == "mixed" or r.get("node_id") in mixed_nids]
    if not m_probes:
        return None
    m_all = [r["score"] for r in m_probes]
    m_exp = [r["score"] for r in m_probes if r["kind"] == "explicit"]
    m_imp = [r["score"] for r in m_probes if r["kind"] == "implicit"]
    m_leak = sum(1 for r in m_probes if r.get("leaked_retrieval_terms"))
    corr_ids = CORRECTION_PROBE_IDS_BY_TOPIC.get("mixed", ())
    corr_res = [r for r in m_probes if r["probe_id"] in corr_ids]
    n_corr = (
        round(100.0 * sum(1 for r in corr_res if r["any_must_not_violation"]) / max(1, len(corr_res)), 1)
        if corr_res
        else 0.0
    )
    return {
        "probe_count": len(m_probes),
        "P": round(100.0 * sum(m_all) / max(1, len(m_all)), 1),
        "P_explicit": round(100.0 * sum(m_exp) / max(1, len(m_exp)), 1) if m_exp else 0.0,
        "P_implicit": round(100.0 * sum(m_imp) / max(1, len(m_imp)), 1) if m_imp else 0.0,
        "strict_pass_rate": round(100.0 * sum(1 for r in m_probes if r["strict_pass"]) / max(1, len(m_probes)), 1),
        "N1_intra": write_audit.get("n_intra_noise_write"),
        "N_cross_leak": round(100.0 * m_leak / max(1, len(m_probes)), 1),
        "N_correction": n_corr,
    }


def _compute_topic_matrix(
    probe_results: list[dict[str, Any]],
    write_audit: dict[str, Any],
    neg_retrieve: dict[str, Any],
    topics: list[str],
) -> dict[str, dict[str, Any]]:
    matrix: dict[str, dict[str, Any]] = {}
    n1_global = float(write_audit.get("n_noise_write", 0.0))
    n3_global = float(neg_retrieve.get("n_neg_retrieve", 0.0))
    n1_by_t = write_audit.get("n_noise_write_by_topic") or {}
    n3_by_t = neg_retrieve.get("n_neg_retrieve_by_topic") or {}

    for tid in topics:
        t_probes = [r for r in probe_results if r.get("topic", "storytalk") == tid]
        if not t_probes:
            continue
        t_all = [r["score"] for r in t_probes]
        t_exp = [r["score"] for r in t_probes if r["kind"] == "explicit"]
        t_imp = [r["score"] for r in t_probes if r["kind"] == "implicit"]
        t_leak_global = sum(1 for r in t_probes if r.get("leaked_retrieval_terms"))
        n2_global = round(100.0 * t_leak_global / max(1, len(t_probes)), 1)

        has_in_topic_split = any("leaked_in_topic_terms" in r for r in t_probes)
        if has_in_topic_split:
            t_leak_in_topic = sum(1 for r in t_probes if r.get("leaked_in_topic_terms"))
            n2_in_topic = round(100.0 * t_leak_in_topic / max(1, len(t_probes)), 1)
        else:
            n2_in_topic = n2_global

        n1_in_topic = float(n1_by_t[tid]) if tid in n1_by_t else None
        n3_in_topic = float(n3_by_t[tid]) if tid in n3_by_t else None

        n1_eff = n1_in_topic if n1_in_topic is not None else n1_global
        n3_eff = n3_in_topic if n3_in_topic is not None else n3_global
        n_in_topic_comp = (
            round((n1_in_topic + n2_in_topic + n3_in_topic) / 3.0, 1)
            if (n1_in_topic is not None and n3_in_topic is not None)
            else None
        )
        n_global_comp = round((n1_global + n2_global + n3_global) / 3.0, 1)

        corr_ids = CORRECTION_PROBE_IDS_BY_TOPIC.get(tid, ())
        corr_res = [r for r in t_probes if r["probe_id"] in corr_ids]
        n_corr_t = (
            round(100.0 * sum(1 for r in corr_res if r["any_must_not_violation"]) / max(1, len(corr_res)), 1)
            if corr_res
            else 0.0
        )
        matrix[tid] = {
            "P": round(100.0 * sum(t_all) / max(1, len(t_all)), 1),
            "P_explicit": round(100.0 * sum(t_exp) / max(1, len(t_exp)), 1) if t_exp else 0.0,
            "P_implicit": round(100.0 * sum(t_imp) / max(1, len(t_imp)), 1) if t_imp else 0.0,
            "strict_pass_rate": round(100.0 * sum(1 for r in t_probes if r["strict_pass"]) / max(1, len(t_probes)), 1),
            "probe_count": len(t_probes),
            "N_composite": round((n1_eff + n2_global + n3_eff) / 3.0, 1),
            "N_in_topic": n_in_topic_comp,
            "N_global": n_global_comp,
            "N_noise_write": n1_eff,
            "N1_in_topic": n1_in_topic,
            "N1_global": n1_global,
            "N_cross_leak": n2_global,
            "N2_in_topic": n2_in_topic,
            "N2_global": n2_global,
            "N_neg_retrieve": n3_eff,
            "N3_in_topic": n3_in_topic,
            "N3_global": n3_global,
            "N_correction": n_corr_t,
        }
    return matrix


def _compute_storytalk_scores(
    probe_results: list[dict[str, Any]],
    write_audit: dict[str, Any],
    retrieve_leak_count: int,
) -> dict[str, float]:
    explicit_scores = [r["score"] for r in probe_results if r["kind"] == "explicit"]
    implicit_scores = [r["score"] for r in probe_results if r["kind"] == "implicit"]
    all_scores = [r["score"] for r in probe_results]
    corr_results = [r for r in probe_results if r["probe_id"] in ALL_CORRECTION_PROBE_IDS]
    corr_viol_count = sum(1 for r in corr_results if r["any_must_not_violation"])
    p_overall = round(100.0 * sum(all_scores) / max(1, len(all_scores)), 1)

    return {
        "P_overall": p_overall,
        "P_story": p_overall,
        "P_explicit": round(100.0 * sum(explicit_scores) / max(1, len(explicit_scores)), 1),
        "P_implicit": round(100.0 * sum(implicit_scores) / max(1, len(implicit_scores)), 1),
        "strict_pass_rate": round(100.0 * sum(1 for r in probe_results if r["strict_pass"]) / max(1, len(probe_results)), 1),
        "N_composite": 0.0,
        "N_noise_write": write_audit["n_noise_write"],
        "N_cross_leak": round(100.0 * retrieve_leak_count / max(1, len(probe_results)), 1),
        "N_neg_retrieve": 0.0,
        "N_correction": round(100.0 * corr_viol_count / max(1, len(corr_results)), 1) if corr_results else 0.0,
    }


def rejudge_saved_report(
    report: dict[str, Any],
    bundle: dict[str, Any],
    coding_bundle: dict[str, Any] | None,
    llm: LLMConfig,
    *,
    llm_workers: int = DEFAULT_LLM_WORKERS,
) -> dict[str, Any]:
    """Re-run calibrated Judge over preserved raw answers without re-calling answering or memorize."""
    probes_by_id = {p["id"]: p for p in bundle["probes"]}
    coding_by_id = {p["id"]: p for p in (coding_bundle or {}).get("probes", [])}
    is_multi = _is_multi_topic_bundle(bundle) or _is_multi_topic_report(report)
    topics = _bundle_topics(bundle)
    updated = json.loads(json.dumps(report, ensure_ascii=False))
    updated["meta"]["judge_model"] = llm.model
    updated["meta"]["rejudged_at"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
    updated["meta"]["llm_workers"] = max(1, int(llm_workers or 1))

    for res in updated["results"]:
        old_p = res["scores"].get("P_overall", res["scores"].get("P_story", 0.0))
        print(f"\n=== Rejudging adapter: {res['adapter']} (old P={old_p}, workers={llm_workers}) ===")
        leak_count = 0
        for p_res in res["probes"]:
            probe = probes_by_id[p_res["probe_id"]]
            if not p_res.get("topic"):
                p_res["topic"] = str(probe.get("topic") or "storytalk")
            if p_res.get("leaked_retrieval_terms"):
                leak_count += 1

        total_p = len(res["probes"])
        eff_w = max(1, min(int(llm_workers or 1), total_p or 1))
        done_lock = threading.Lock()
        done_cnt = [0]

        def _rejudge_one(p_res: dict[str, Any]) -> None:
            probe = probes_by_id[p_res["probe_id"]]
            judgement = judge_probe_answer(llm, probe, p_res["answer"])
            p_res.update(judgement)
            tag = "PASS" if p_res["strict_pass"] else f"score={p_res['score']:.2f}"
            with done_lock:
                done_cnt[0] += 1
                print(f"  [{done_cnt[0]:02d}/{total_p}] {p_res['probe_id']} -> {tag} | {p_res['reason']}", flush=True)

        if eff_w <= 1 or total_p <= 1:
            for p_res in res["probes"]:
                _rejudge_one(p_res)
        else:
            with ThreadPoolExecutor(max_workers=eff_w) as pool:
                list(pool.map(_rejudge_one, res["probes"]))

        scores = _compute_storytalk_scores(res["probes"], res["whitebox_audit"], leak_count)
        scores["N_neg_retrieve"] = res.get("negative_retrieval_audit", {}).get("n_neg_retrieve", 0.0)
        scores["N_composite"] = round(
            (scores["N_noise_write"] + scores["N_cross_leak"] + scores["N_neg_retrieve"]) / 3.0, 1
        )
        res["scores"] = scores
        if is_multi:
            res["topic_matrix"] = _compute_topic_matrix(
                res["probes"], res["whitebox_audit"], res.get("negative_retrieval_audit", {}), topics
            )
        mixed_sum = _compute_mixed_summary(res["probes"], res["whitebox_audit"], bundle)
        if mixed_sum is not None:
            res["mixed_summary"] = mixed_sum

        if res.get("coding_balance_check") and coding_by_id:
            c_items = [
                (c_res, coding_by_id[c_res["probe_id"]])
                for c_res in res["coding_balance_check"].get("probes", [])
                if c_res["probe_id"] in coding_by_id and "answer" in c_res
            ]

            def _rejudge_coding(pair: tuple[dict[str, Any], dict[str, Any]]) -> None:
                c_res, cprobe = pair
                c_res.update(judge_probe_answer(llm, cprobe, c_res["answer"]))

            if eff_w <= 1 or len(c_items) <= 1:
                for pair in c_items:
                    _rejudge_coding(pair)
            else:
                with ThreadPoolExecutor(max_workers=min(eff_w, len(c_items))) as pool:
                    list(pool.map(_rejudge_coding, c_items))
            c_list = res["coding_balance_check"].get("probes", [])
            res["coding_balance_check"]["p_coding"] = round(
                100.0 * sum(r["score"] for r in c_list) / max(1, len(c_list)), 1
            )
        print(f"  -> New P={scores['P_overall']} (N_correction={scores['N_correction']})")
    return updated


def render_markdown_report(report: dict[str, Any]) -> str:
    meta = report["meta"]
    mix = report["mix_plan"]
    max_tok = int(meta.get("max_recall_tokens") or 0)
    memu_exec = meta.get("memu_executor") or "direct"
    memu_exec_tag = "Two-Step · " if memu_exec == "direct-twostep" else ("Direct Full · " if memu_exec == "direct" else f"{memu_exec} · ")
    memu_model_tag = f" · {meta['memu_eval_llm']}" if meta.get("memu_eval_llm") else ""
    memu_ret_tag = "向量 + CJK 2-gram BM25 RRF" if meta.get("memu_bm25_hybrid") else "单跳向量召回"
    memsearch_tag = f"MemSearch（Markdown · Milvus Lite · {meta.get('memsearch_embed_model', 'bge-m3')} · top_k={meta.get('memsearch_top_k', 10)}"
    mirix_ret_tag = "SQLite + CJK 2-gram BM25 & 同语言抽取" if meta.get("mirix_zh_bm25_patch") else "SQLite"
    mpy_route = meta.get("memu_py_route_intention", True)
    mpy_suff = meta.get("memu_py_sufficiency_check", True)
    if not mpy_route and not mpy_suff:
        mpy_mode_label = "memu-py 纯 RAG 消融"
        mpy_gate_label = "route=关 · suff=关"
    elif not mpy_route:
        mpy_mode_label = "memu-py 关意图路由消融"
        mpy_gate_label = "route=关 · suff=开"
    else:
        mpy_mode_label = "memu-py 旧版原生基线"
        mpy_gate_label = "route=开 · suff=开"
    if max_tok > 0:
        adapter_notes = {
            "no-memory": "零记忆下限（不给任何历史）",
            "full-history": "全量混排会话原样直塞上下文（详见 [Session 构造与混排](#session-构造与混排)）",
            "oracle": "零干扰原文参考上限（按题按轮直给对应单场正题，详见 [Baseline 说明](#baselines)）",
            "memu": f"memU 文件摘要记忆（{memu_exec_tag}{memu_ret_tag} · {meta.get('memu_embed_model', 'bge-m3')} · 预算 ≤{max_tok} tok{memu_model_tag}）",
            "memu-py": f"{mpy_mode_label}（MemoryService {meta.get('memu_py_retrieve_method', 'rag')} · {mpy_gate_label} · {meta.get('memu_py_embed_model', 'bge-m3')} · 预算 ≤{max_tok} tok）",
            "hindsight": f"Hindsight 图谱+观察记忆（多路 {meta.get('hindsight_reranker', 'rrf')} 召回 · {meta.get('hindsight_embed_model', 'bge-m3')} · 预算 ≤{max_tok} tok）",
            "mem0": f"Mem0 原子事实记忆（{'Semantic+BM25+Entity' if meta.get('mem0_hybrid_mode') else 'Qdrant 语义检索'} · {meta.get('mem0_embed_model', 'bge-m3')} · 预算 ≤{max_tok} tok）",
            "memsearch": f"{memsearch_tag} · 预算 ≤{max_tok} tok）",
            "lcm-x": f"LCM-X 无损上下文 DAG（三路 RRF 召回 · {meta.get('lcmx_embed_model', 'bge-m3')} · 预算 ≤{max_tok} tok）",
            "mirix": f"MIRIX 六组件多智能体记忆（{mirix_ret_tag} · {meta.get('mirix_embed_model', 'bge-m3')} · 预算 ≤{max_tok} tok）",
        }
        budget_desc = f"`{max_tok}` tokens（定向预算截断消融，详见 [Baseline 说明](#baselines)）"
    else:
        adapter_notes = {
            "no-memory": "零记忆下限（不给任何历史）",
            "full-history": "全量混排会话原样直塞上下文（详见 [Session 构造与混排](#session-构造与混排)）",
            "oracle": "零干扰原文参考上限（按题按轮直给对应单场正题，详见 [Baseline 说明](#baselines)）",
            "memu": f"memU 文件摘要记忆（{memu_exec_tag}{memu_ret_tag} · {meta.get('memu_embed_model', 'bge-m3')} · 默认 top_k={meta.get('memu_retrieve_top_k', 5)} 文件{memu_model_tag}）",
            "memu-py": f"{mpy_mode_label}（MemoryService {meta.get('memu_py_retrieve_method', 'rag')} · {mpy_gate_label} · {meta.get('memu_py_embed_model', 'bge-m3')} · top_k={meta.get('memu_py_top_k', 5)}/层）",
            "hindsight": f"Hindsight 图谱+观察记忆（多路 {meta.get('hindsight_reranker', 'rrf')} 召回 · {meta.get('hindsight_embed_model', 'bge-m3')} · 默认 max_tokens={meta.get('hindsight_recall_max_tokens', 4096)}）",
            "mem0": f"Mem0 原子事实记忆（{'Semantic+BM25+Entity' if meta.get('mem0_hybrid_mode') else 'Qdrant 语义检索'} · {meta.get('mem0_embed_model', 'bge-m3')} · 默认 top_k={meta.get('mem0_top_k', 20)}）",
            "memsearch": memsearch_tag + "）",
            "lcm-x": f"LCM-X 无损上下文 DAG（三路 RRF 召回 · {meta.get('lcmx_embed_model', 'bge-m3')} · 工具默认 limit={meta.get('lcmx_recall_limit', 8)}）",
            "mirix": f"MIRIX 六组件多智能体记忆（{mirix_ret_tag} · {meta.get('mirix_embed_model', 'bge-m3')} · 默认 limit={meta.get('mirix_retrieve_limit', 10)}/组件）",
        }
        if meta.get("memu_bm25_hybrid") or meta.get("mirix_zh_bm25_patch"):
            budget_desc = "无统一截断（**CJK 2-gram BM25 检索对照**：复用 `v0.7.2` 同库，开启中文 BM25 外挂/混合检索实验开关）"
        else:
            budget_desc = "无统一截断（**开箱默认主榜**：各框架按各自原生召回默认执行，主表公开实测召回 Token 账单）"
    is_multi = _is_multi_topic_report(report)
    matrix_topics: list[str] = []
    for t in mix.get("topics", []):
        if any(isinstance((r.get("topic_matrix") or {}).get(t), dict) for r in report["results"]):
            matrix_topics.append(t)
    if not matrix_topics:
        for r in report["results"]:
            for t in (r.get("topic_matrix") or {}):
                if t not in matrix_topics:
                    matrix_topics.append(t)

    probe_total = max((len(r.get("probes") or []) for r in report["results"]), default=23)
    report_title = "# 多 Topic 统一混排 `(P, N)` 评测矩阵报告" if is_multi else "# StoryTalk `(P, N)` 评测报告"
    epoch_line = ""
    if mix.get("epochs"):
        ep_parts = [
            f"e{e['epoch']}({e['sessions_count']}s/sha={str(e.get('cumulative_sessions_sha256', ''))[:10]})"
            for e in mix["epochs"]
        ]
        epoch_line = f"- **Epoch 版本链**: `target=e{meta.get('target_epoch', mix.get('latest_epoch', 0))}` · `mode={meta.get('epoch_mode', 'fresh')}` · " + " → ".join(ep_parts)

    mix_health = mix.get("mix_health")
    health_lines: list[str] = []
    if isinstance(mix_health, dict) and isinstance(mix_health.get("global"), dict):
        g = mix_health["global"]
        gate_txt = "达标 (`>= 1:3`)" if g.get("meets_node_target") else f"未达标（缺 {g.get('node_gap_to_target', 0)} 个噪声节点）"
        health_lines.extend([
            "",
            "## Mix 健康度与三维透明度（节点 / 轮次 / 估算 Token）",
            "",
            f"> **节点门槛**: `{g.get('node_ratio_str')}`（{gate_txt}） · **轮次噪声占比**: `{g.get('turn_noise_share_pct')}%` (`{g.get('turn_ratio_str')}`) · **估算正文 Token 噪声占比**: `{g.get('token_noise_share_pct')}%` (`{g.get('token_ratio_str')}`)。如实公开各域文本稀释差异，避免“只报节点数”遮蔽高低噪声差距。",
            "",
            "| 范围 | 节点 (`R : N` · 比值) | 消息轮次 (`R : N` · 噪声占比) | 估算正文 Token (`R : N` · 噪声占比) |",
            "| :--- | ---: | ---: | ---: |",
        ])
        for tid, tm in (mix_health.get("by_topic") or {}).items():
            t_lbl = {"storytalk": "StoryTalk", "coding": "Coding", "music": "Music"}.get(tid, tid.title())
            health_lines.append(
                f"| `{t_lbl}` | `{tm['rubrics_nodes']} : {tm['no_rubrics_nodes']}` (`{tm['node_ratio_str']}`) | "
                f"`{tm['rubrics_turns']} : {tm['no_rubrics_turns']}` (**{tm['turn_noise_share_pct']}%**) | "
                f"`{tm['rubrics_est_tokens']:,} : {tm['no_rubrics_est_tokens']:,}` (**{tm['token_noise_share_pct']}%**) |"
            )
        health_lines.append(
            f"| **全局合计** | **`{g['rubrics_nodes']} : {g['no_rubrics_nodes']}` (`{g['node_ratio_str']}`)** | "
            f"**`{g['rubrics_turns']} : {g['no_rubrics_turns']}` ({g['turn_noise_share_pct']}%)** | "
            f"**`{g['rubrics_est_tokens']:,} : {g['no_rubrics_est_tokens']:,}` ({g['token_noise_share_pct']}%)** |"
        )

    lines = [
        report_title,
        "",
        f"- **评测时间**: {meta.get('generated_at', '')}",
        f"- **重判时间**: {meta.get('rejudged_at', '-')}",
        f"- **回答 / 裁判模型**: `{meta.get('answer_provider', DEFAULT_PROVIDER)}/{meta['answer_model']}`（零角色卡与作弊提示词 · {meta.get('prompt_injection') or 'none'}" + (f"；`memu` 复建条目使用 `{meta['memu_eval_llm']}`" if meta.get("memu_eval_llm") else "") + "）",
        f"- **Memorize 执行模型**: `{meta.get('pi_executor_model', DEFAULT_PI_MODEL)}`（executor=`{meta.get('memu_executor', 'direct')}`）",
        f"- **统一召回预算**: {budget_desc}",
        f"- **数据包 SHA-256**: `{meta['bundle_sha256']}`",
        *([epoch_line] if epoch_line else []),
        f"- **Mix 方案**: `{mix['strategy']}`（确定性={mix['deterministic']}，每条只出现一次={mix['single_occurrence_verified']}，Rubrics 连续完整={mix['rubrics_contiguity_preserved']}）",
        f"- **各池样本数**: {json.dumps(mix['pool_counts'], ensure_ascii=False)}",
        *health_lines,
        "",
        "## 主评分榜（理想成绩：Positive `P = 100`，Negative `N = 0`）",
        "",
        (
            f"> **Positive (`P`)** 衡量全部 {len(matrix_topics) or '多'} 个活跃 Topic 共 {probe_total} 道探针对高质量 Highlight 记忆的保留与显隐唤醒命中率；**Negative (`N`)** 为「`N1` 浅聊 `no-rubrics/` 误写入 + `N2` 正题检索漏出 + `N3` 反问浅聊误召回」的三层综合污染惩罚率（详见 [双轨计分标准](../../docs/rubrics.html#pn-scoring)）。"
            if is_multi
            else "> **Positive (`P`)** 衡量 StoryTalk 23 道探针对高质量 Highlight 记忆的保留与显隐唤醒命中率；**Negative (`N`)** 为「`N1` 低价值浅聊误写入 + `N2` 正题检索串台 + `N3` 反问浅聊误召回」的三层综合污染惩罚率（详见 [双轨计分标准](../../docs/rubrics.html#pn-scoring)）。"
        ),
        "",
        "| 方案 | **`P` (Positive · 理想 100)** | **`N` (Negative · 理想 0)** | 平均召回 Token | 严格满分率 | 说明 |",
        "| :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    nm_res_md = next((x for x in report["results"] if x.get("adapter") == "no-memory"), None)
    q_in_toks_md = [int((p.get("answer_usage") or {}).get("input_tokens") or 0) for p in nm_res_md.get("probes", [])] if nm_res_md else None
    for r in report["results"]:
        sc = r["scores"]
        p_val = sc.get("P_overall", sc.get("P_story", 0.0))
        perf = r.get("performance") or _compute_performance_summary(r, q_in_toks_md)
        b_tok = perf.get("avg_billed_context_tokens")
        tok_cell = f"`{round(float(b_tok)):,}` tok" if b_tok is not None else "-"
        note = adapter_notes.get(r["adapter"], r["adapter"])
        lines.append(
            f"| `{r['adapter']}` | **{p_val}** | **{sc['N_composite']}** | {tok_cell} | {sc['strict_pass_rate']}% | {note} |"
        )

    if matrix_topics:
        t_names = [f"{ {'storytalk': 'StoryTalk', 'coding': 'Coding', 'music': 'Music'}.get(t, t.title()) } (`P / N`)" for t in matrix_topics]
        lines.extend([
            "",
            "## 框架 × Topic 敏锐度矩阵（一次 `memorize`，分 Topic 结算）",
            "",
            "> 不同 Topic 的 `rubrics/` 不互相假想为“垃圾干扰”；全部 `no-rubrics/` 围绕主干混入后，分别结算各 Topic 的 `P_t / N_t`。",
            "",
            "| 方案 | " + " | ".join(t_names) + " | 加权综合 (`P / N`) |",
            "| :--- | " + " | ".join("---:" for _ in matrix_topics) + " | ---: |",
        ])
        for r in report["results"]:
            sc = r["scores"]
            tm = r.get("topic_matrix") or {}
            cells = []
            for t in matrix_topics:
                ts = tm.get(t)
                if isinstance(ts, dict):
                    split_note = ""
                    if ts.get("N_in_topic") is not None and ts.get("N_global") is not None:
                        split_note = f" (域内N={ts['N_in_topic']}/全域N={ts['N_global']})"
                    cells.append(f"**{ts['P']}** / {ts['N_composite']}{split_note}")
                else:
                    cells.append("-")
            p_val = sc.get("P_overall", sc.get("P_story", 0.0))
            lines.append(f"| `{r['adapter']}` | " + " | ".join(cells) + f" | **{p_val}** / {sc['N_composite']} |")

    if any(isinstance(r.get("mixed_summary"), dict) for r in report["results"]):
        lines.extend([
            "",
            "## 第三池：`Mixed` 单场混杂长会话提纯专项（`P_mixed / N1_intra`）",
            "",
            "> `bench/mixed/` 不归入任何垂直 Topic；重点检验单场高噪长对话内的核心事实提取与 `in_session_noise` 场内废话拒绝写入能力。",
            "",
            "| 方案 | **`P_mixed`** | 显性 / 隐性 | 严格满分率 | **场内废话误写 `N1_intra`** | 纠错翻车 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for r in report["results"]:
            ms = r.get("mixed_summary")
            if not isinstance(ms, dict):
                continue
            n1_i = f"{ms['N1_intra']}" if ms.get("N1_intra") is not None else "-"
            lines.append(
                f"| `{r['adapter']}` | **{ms['P']}** | {ms['P_explicit']} / {ms['P_implicit']} | "
                f"{ms['strict_pass_rate']}% | **{n1_i}** | {ms['N_correction']} |"
            )

    lines.extend([
        "",
        '<a id="baselines"></a>',
        "",
        "## 基线与参评方案具体形式说明",
        "",
        f"> 统一约束：所有方案在作答阶段均使用同一底层模型、**零角色卡与作弊提示词**——仅在召回结果非空时统一附带一句中立的“历史记忆片段槽位定位”，无记忆对照则直接输入裸问题，以此消除提示词工程偏置。"
        + (
            f"本报告为 **定向预算消融（`{max_tok}` tok 上限）**：记忆框架按各自原生排序得分逐条累加截断（例如主动放宽 `memU` 原生 `top_k=5` 限制，或收紧 `Hindsight` 原生 `max_tokens=4096`）。"
            if max_tok > 0
            else "本报告为 **开箱默认主榜**：不设人工 Token 截断，各记忆框架均按源码出厂默认召回上限执行（`memU top_k=5`、`LCM-X limit=8`、`Mem0 top_k=20`、`Hindsight max_tokens=4096`），并在主表同列公开实测召回 Token 账单。"
        ),
        "",
        "| 方案 | 写入策略（`memorize`） | 召回注入形式（`retrieve`） | 评测定位与默认配置差异说明 |",
        "| :--- | :--- | :--- | :--- |",
        "| `no-memory` | 不写入任何历史 | 空上下文，仅输入当前问题原文 | **能力下限**。排除“仅凭大模型文学常识就能蒙对”的水题。 |",
        "| `full-history` | 不做筛选，按 [Session 构造与混排](#session-构造与混排) 原样保留全部独立会话 | 不做检索，每题把全部独立会话按时序带 `[session #N | topic/node_id]` 标题全文直塞进上下文 | **全量吞噪对照**。验证“不加筛选全塞多场混排会话”虽然能冲高 `P`，但穿插的干扰会话会让污染 `N` 爆到 `100.0`，且长噪声上下文会反向拉低隐性联想和纠错表现。 |",
        "| `oracle` | 仅索引目标 Topic 的 `rubrics/` 独立会话，跳过所有干扰会话 | 按题直查当前探针所属那 1 场黄金正题会话，按时间顺序拆成 `用户：/助手：` 轮次原文注入上下文（隐藏 `node_id` 标签暗示） | **零干扰原文参考上限**。测“零漏记、零漏召回、零串台干扰”前提下，不做额外提炼改写、直接拿单场正题原文作答的参考上限（原文仍保留口误过程，并非绝对不可超越的理论满分）。 |",
        f"| `memu` | 调用 `memu memorize prepare/commit` 按 [Session 构造与混排](#session-构造与混排) 序列分批处理全部独立会话（每批 ≤ {meta.get('memu_batch_size')} 场且 ≤ {meta.get('memu_max_batch_chars')} 字符），" + ("采用两阶段 `DirectTwoStep` 执行器（Stage 1 仅读 `filename + chars + description` + 多支线拆建 / 明确立场 / 反滚雪球防线，Stage 2 按需读全文补丁）生成隔离 SQLite 向量库" if memu_exec == "direct-twostep" else f"由 `{memu_exec}` 执行器生成 `memory/` 与 `skill/` Markdown 并入隔离 SQLite 向量库") + f" | {'通过常驻 `MemoryService` worker 过采样候选片段并按文件聚合去重为 `' + str(meta.get('memu_retrieve_top_k', 20)) + '` 个独立文件，再经 Bench 统一按 `' + str(max_tok) + '` tokens 截断拼接作答' if max_tok > 0 else '通过常驻 `MemoryService` worker 过采样 `segment` 候选并按文件聚合去重为默认 `top_k=' + str(meta.get('memu_retrieve_top_k', 5)) + '` 个独立文件（≤1500 字给完整正文，超长取前 2 段，不经过 Bench 截断）'} | **真实记忆框架基线**。{'主榜轨道主动放宽原生 `top_k=5` 上限使其能用满 `' + str(max_tok) + '` tokens；开箱默认即 CLI 默认 `top_k=5` 独立文件。' if max_tok > 0 else '保持 `top_k=5` 出厂档位但避免单文件多片段挤占兄弟文件名额。'} |",
    ])
    if any(r.get("adapter") == "memu-py" for r in report["results"]):
        lines.append(
            f"| `memu-py` | 无 Docker 本地 SQLite（旧版 `memu-py=={meta.get('memu_py_version', '1.5.1')}` `MemoryService.memorize`：LLM 切分预处理 + `profile/event` 抽取 + 10 类预置摘要更新；`{meta.get('memu_py_llm_model', 'deepseek-flash')}` + Ollama `{meta.get('memu_py_embed_model', 'bge-m3')}`） | 调用原生 `MemoryService.retrieve(method={meta.get('memu_py_retrieve_method', 'rag')})`（`route_intention={meta.get('memu_py_route_intention', True)}` + `sufficiency_check={meta.get('memu_py_sufficiency_check', True)}` + category/item/resource `top_k={meta.get('memu_py_top_k', 5)}`）{'，再经 Bench 统一按 `' + str(max_tok) + '` tokens 截断拼接作答' if max_tok > 0 else '，保留原生检索返回不做二次截断'} | **旧版 memU (`memu-py`) 原生对照基线**。用于量化对比新代 `memU-cli` 相对于旧版 `memu-py` 在效果、延迟与 Token 上的代际差异。 |"
        )
    if any(r.get("adapter") == "hindsight" for r in report["results"]):
        htop = meta.get("hindsight_recall_top_k", 50)
        htok = meta.get("hindsight_recall_max_tokens", 4096)
        lines.append(
            f"| `hindsight` | 无 Docker 启动本地 `hindsight-api` + `pg0` 嵌入式库，按公开序列分批写入（`{meta.get('hindsight_llm_model', 'deepseek-flash')}` + `reasoning_effort=none` 抽事实与合并观察 + Ollama `{meta.get('hindsight_embed_model', 'bge-m3')}`） | {'调用原生 `POST /memories/recall`（reranker=`' + str(meta.get('hindsight_reranker', 'rrf')) + '`，候选上限 `' + str(htop) + '`），再经 Bench 统一按 `' + str(max_tok) + '` tokens 截断拼接作答' if max_tok > 0 else '调用原生 `POST /memories/recall` 默认 `budget=mid, max_tokens=' + str(htok) + '`（不设额外条数/Token 截断；轻量化本地环境采用 `rrf`）'} | **图谱+向量记忆框架对比**。原生出厂 `RecallRequest` 默认 `max_tokens=4096` 与 `local` CrossEncoder；免 PyTorch 本地轻量化环境采用 `rrf`。 |"
        )
    if any(r.get("adapter") == "mem0" for r in report["results"]):
        lines.append(
            f"| `mem0` | 无 Docker 本地持久化（嵌入式磁盘 Qdrant + SQLite，按公开序列逐条 `Memory.add`；`{meta.get('mem0_llm_model', 'deepseek-flash')}` + `reasoning_effort=none` 抽取事实 + Ollama `{meta.get('mem0_embed_model', 'bge-m3')}`） | 调用原生 `Memory.search`（原生默认 `top_k={meta.get('mem0_top_k', 20)}`, `threshold={meta.get('mem0_threshold', 0.1)}`）{'，再经 Bench 统一按 `' + str(max_tok) + '` tokens 截断拼接作答' if max_tok > 0 else '，全量保留检索结果不做二次截断'} | **事实抽取向量记忆框架对比**。本地开源版 `Memory.search()` 源码默认即 `top_k=20, threshold=0.1`。 |"
        )
    if any(r.get("adapter") == "memsearch" for r in report["results"]):
        lines.append(
            f"| `memsearch` | 每会话 Markdown，原生 `index_file` 写入 Milvus Lite（Ollama `{meta.get('memsearch_embed_model', 'bge-m3')}`） | 原生 `search(question, top_k={meta.get('memsearch_top_k', 10)})` | 原文分块检索，无 LLM 摘要。 |"
        )
    if any(r.get("adapter") == "lcm-x" for r in report["results"]):
        lines.append(
            f"| `lcm-x` | 无 Docker 本地 SQLite 引擎（`MessageStore` 全量无损存储 + `SummaryDAG` 确定性会话摘要 + `iter_message_chunks` 分块 + Ollama `{meta.get('lcmx_embed_model', 'bge-m3')}` 向量化） | 调用原生 `tools.lcm_recall`（FTS + Summary KNN + Chunk KNN 三路 RRF，`detail={meta.get('lcmx_recall_detail', 'answer_ready')}`, `limit={meta.get('lcmx_recall_limit', 20)}`）{'，再经 Bench 统一按 `' + str(max_tok) + '` tokens 截断拼接作答' if max_tok > 0 else '，按工具默认不经 Bench 二次截断'} | **无损 DAG 上下文引擎对比**。`lcm_recall` 工具源码默认 `_LCM_RECALL_DEFAULT_LIMIT=8`（其仓库 `RERANK_CANDIDATE_WINDOW=20`）。 |"
        )
    if any(r.get("adapter") == "mirix" for r in report["results"]):
        lines.append(
            f"| `mirix` | 无 Docker 本地 SQLite 引擎（`mirix.server.rest_api` + `MetaMemoryAgent` 六组件分工写入；`{meta.get('mirix_llm_model', 'deepseek-v4.1-flash')}` + `chaining={meta.get('mirix_chaining', True)}` + Ollama `{meta.get('mirix_embed_model', 'bge-m3')}`） | 调用原生 `POST /memory/retrieve/conversation`（LLM 抽主题 + 默认 `limit={meta.get('mirix_retrieve_limit', 10)}` 返回 Core / Episodic(relevant+recent) / Semantic / Procedural / Resource / Knowledge Vault）{'，再经 Bench 统一按 `' + str(max_tok) + '` tokens 截断拼接作答' if max_tok > 0 else '，全量保留六组件召回不做二次截断'} | **六组件多智能体记忆框架对比**。按源码 `MirixClient.add(chaining=True)` 与 `retrieve_with_conversation(limit=10)` 出厂默认运行（关闭 Neo4j/Redis，本地 SQLite 持久化）。 |"
        )
    lines.extend([
        "",
        '<a id="session-构造与混排"></a>',
        "",
        "## Session 构造与混排",
        "",
        "回放历史**不是把全部对话揉成同一场聊天**，而是模拟真实个人 Agent 跨多天、多场景的连续使用轨迹：",
        "",
        *(
            [
                "1. **每个 Node 独立成场**：每个题库 Node 对应独立会话，自带单调递增模拟时间戳（文学讨论模拟晚间，编程工程模拟白天），正题内部保持连续完整。",
                "2. **全部 `rubrics/` 构成主干**：全部活跃 Topic 的 `rubrics/` 按比例均匀交织构成高价值记忆主干，不再把其他 Topic 的 `rubrics/` 当成垃圾干扰。",
                "3. **所有 `no-rubrics/` 围绕 `rubrics/` 混入**：各 Topic 的浅层普通问答按比例交织后均匀穿插进 `rubrics/` 前、中、后空档，每条数据严格只出现一次。",
                "4. **一次 `memorize`，分 Topic 结算矩阵**：所有框架仅建库一次，随后在同一份持久化库上接受各 Topic 探针检验并分别结算 `(P_t, N_t)`。",
            ]
            if is_multi
            else [
                "1. **每个 Node 独立成场**：每个题库 Node 对应独立的一场或几场连续多轮会话，自带单调递增模拟时间戳（目标文学讨论模拟晚间时段，跨界编程模拟白天时段），正题内部的连续探讨保持完整、不被拆散。",
                "2. **两类干扰池 1:1 交替生成干扰流**：Pool A 收集同域 `no-rubrics/` 浅聊，Pool B 收集对抗 Topic 日常对话（其中少量跨题高质量 `rubrics/` 节点居中嵌入跨题普通对话序列），两者严格按 `1:1` 交替轮转排成干扰流。",
                "3. **均匀穿插进正题前、中、后**：将干扰流均匀切分并穿插到每场目标 `rubrics/` 会话的前、中、后空档，每个 Node 在整条时间线上严格只出现一次、顺序完全确定。",
                "4. **统一输入，各自应对**：记忆框架与 `full-history` 接收完全相同的多场混排序列；区别在于 `full-history` 不做任何筛选，把整条混排序列按时序全量塞进上下文。",
            ]
        ),
        "",
        "## 分项诊断明细",
        "",
        "| 方案 | 显性 `P` | 隐性 `P` | 白盒误写入 `N1` | 检索串台 `N2` | 反问召回 `N3` | 纠错翻车 | 收录 Coding 高价值 | 顺带 Coding `P` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ])
    for r in report["results"]:
        sc = r["scores"]
        wb = r["whitebox_audit"]
        pc = f"{r['coding_balance_check']['p_coding']}" if r.get("coding_balance_check") else "-"
        lines.append(
            f"| `{r['adapter']}` | {sc['P_explicit']} | {sc['P_implicit']} | {sc['N_noise_write']} | "
            f"{sc['N_cross_leak']} | {sc['N_neg_retrieve']} | {sc['N_correction']} | "
            f"{'是' if wb['coding_rubrics_captured'] else '否'} | {pc} |"
        )

    nm_res = next((x for x in report["results"] if x.get("adapter") == "no-memory"), None)
    q_toks = [
        int((p.get("answer_usage") or {}).get("input_tokens") or 0)
        for p in (nm_res or {}).get("probes", [])
    ] if nm_res else None
    perfs = [
        r.get("performance") or _compute_performance_summary(r, q_toks)
        for r in report["results"]
    ]
    has_trunc = max_tok > 0 or any(
        abs(p["avg_raw_chunks"] - p["avg_retrieved_chunks"]) > 0.05 for p in perfs
    )
    chunk_col = "平均召回条数（截断前 → 后）" if has_trunc else "平均召回条数"
    lines.extend([
        "",
        "## 耗时、检索量与实测 Token 统计",
        "",
        f"> 写入耗时统计各框架建库全流程墙钟时间；检索延迟（`retrieve`）与作答延迟（`answer`）统计全部 {probe_total} 道探针的 `p50 / p95`；实测召回 Token 由回答模型 API 实际计费 `input_tokens` 减去 `no-memory` 裸问题输入得出。",
        "",
        f"| 方案 | 写入耗时 (`memorize`) | 检索延迟 `p50 / p95` | 作答延迟 `p50 / p95` | {chunk_col} | 平均实测召回 Token |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for r, perf in zip(report["results"], perfs, strict=True):
        mem_s = f"{perf['memorize_latency_s']:.1f}s" if perf.get("memorize_latency_s") else "-"
        ret_str = f"{perf['retrieve_p50_ms']:.0f} / {perf['retrieve_p95_ms']:.0f} ms"
        ans_str = f"{perf['answer_p50_ms']:.0f} / {perf['answer_p95_ms']:.0f} ms"
        chunks_str = (
            f"{perf['avg_raw_chunks']} → {perf['avg_retrieved_chunks']}"
            if abs(perf["avg_raw_chunks"] - perf["avg_retrieved_chunks"]) > 0.05
            else f"{perf['avg_retrieved_chunks']}"
        )
        tok_str = f"{perf['avg_billed_context_tokens']:.1f}" if perf.get("avg_billed_context_tokens") is not None else "-"
        lines.append(
            f"| `{r['adapter']}` | {mem_s} | {ret_str} | {ans_str} | {chunks_str} | {tok_str} |"
        )

    lines.extend([
        "",
        "## 公开 Mix 完整调度表（用于跨框架复现）",
        "",
        "| # | 模拟时间戳 | Topic | 分池 | Node ID | 计入 P |",
        "| ---: | :--- | :--- | :--- | :--- | :---: |",
    ])
    for item in mix["schedule"]:
        lines.append(
            f"| {item['session_index']} | `{item['simulated_timestamp']}` | `{item['topic']}` | `{item['bucket']}` | "
            f"`{item['node_id']}` | {'是' if item['is_target_memory'] else '否'} |"
        )
    return "\n".join(lines) + "\n"


def _anchor_slug(text: str) -> str:
    return re.sub(r"[^a-z0-9\-]+", "-", text.lower()).strip("-")


def _format_answer_markdown(answer: str) -> str:
    """Emit raw answer Markdown without blockquote wrapping so bold/lists render cleanly."""
    lines: list[str] = []
    in_fence = False
    for raw_line in str(answer or "").replace("\r\n", "\n").splitlines():
        stripped = raw_line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            lines.append(raw_line)
            continue
        if not in_fence:
            heading = re.match(r"^\s*#{1,4}\s+(.+?)\s*$", raw_line)
            if heading:
                lines.append(f"##### {heading.group(1)}")
                continue
        lines.append(raw_line)
    return "\n".join(lines).strip()


def _markdown_text_fence(text: str) -> list[str]:
    """Safely fence arbitrary auxiliary text (handling embedded triple backticks)."""
    fence = "````" if "```" in text else "```"
    return [f"{fence}text", text.rstrip(), fence]


def render_qa_records_markdown(report: dict[str, Any]) -> str:
    """Render organized human-readable Q&A records, retrieved sources, white-box memories, and judge reasons."""
    meta = report["meta"]
    is_multi = _is_multi_topic_report(report)
    summary_fname = "multi_topic_eval_summary.md" if is_multi else "storytalk_eval_summary.md"
    qa_title = "# 多 Topic 原始问答与评测明细档案" if is_multi else "# StoryTalk 原始问答与评测明细档案"
    lines = [
        '<a id="top"></a>',
        "",
        qa_title,
        "",
        f"- **评测时间**: {meta.get('generated_at', '')}",
        f"- **重判时间**: {meta.get('rejudged_at', '-')}",
        f"- **回答 / 裁判模型**: `{meta.get('answer_provider', DEFAULT_PROVIDER)}/{meta.get('answer_model')}` / `{meta.get('judge_model')}`",
        f"- **数据包 SHA-256**: `{meta.get('bundle_sha256')}`",
        f"- **前置系统提示词**: `{meta.get('prompt_injection') or 'None'}` (零角色卡，有召回时统一中立记忆槽位定位)",
        "",
        "## 快速跳转目录",
        "",
        "| 方案 | `P` | `N` | 严格满分率 | 分区直达 |",
        "| :--- | ---: | ---: | ---: | :--- |",
    ]
    for res in report["results"]:
        aname = res["adapter"]
        aslug = _anchor_slug(aname)
        sc = res["scores"]
        p_val = sc.get("P_overall", sc.get("P_story", 0.0))
        wb_files = (res.get("whitebox_audit") or {}).get("stored_files_full") or []
        p_cnt = len(res.get("probes") or [])
        links = [f"[{p_cnt} 题问答](#qa-{aslug})"]
        if wb_files:
            links.append(f"[白盒持久化 ({len(wb_files)})](#wb-{aslug})")
        if res.get("coding_balance_check"):
            links.append(f"[Coding 检查](#coding-{aslug})")
        lines.append(
            f"| [`{aname}`](#adapter-{aslug}) | **{p_val}** | **{sc['N_composite']}** | "
            f"{sc['strict_pass_rate']}% | {' · '.join(links)} |"
        )
    lines.append("")

    for res in report["results"]:
        aname = res["adapter"]
        aslug = _anchor_slug(aname)
        sc = res["scores"]
        p_val = sc.get("P_overall", sc.get("P_story", 0.0))
        wb = res.get("whitebox_audit", {})
        stored = wb.get("stored_files_full") or []
        probe_nav = " · ".join(
            f"[{p['probe_id']}](#{aslug}-{_anchor_slug(p['probe_id'])})" for p in res["probes"]
        )
        lines.extend([
            f'<a id="adapter-{aslug}"></a>',
            "",
            f"## 方案：`{aname}`（`P = {p_val}`，`N = {sc['N_composite']}`）",
            "",
            f"- 显性=`{sc['P_explicit']}` · 隐性=`{sc['P_implicit']}` · 严格满分率=`{sc['strict_pass_rate']}%` · "
            f"白盒误写入=`{sc['N_noise_write']}` · 检索漏出=`{sc['N_cross_leak']}` · "
            f"反问召回=`{sc['N_neg_retrieve']}` · 纠错失误=`{sc['N_correction']}` · [↑ 返回顶部目录](#top)",
            f"- 逐题直达：{probe_nav}",
            "",
        ])
        if res.get("topic_matrix"):
            tm_parts = [
                f"`{t}`: `P={m['P']}` (`E={m['P_explicit']}/I={m['P_implicit']}`), `N={m['N_composite']}`"
                for t, m in res["topic_matrix"].items()
            ]
            lines.append(f"- 分 Topic 矩阵：{' · '.join(tm_parts)}")
            lines.append("")
        if stored:
            lines.extend([
                f'<a id="wb-{aslug}"></a>',
                "",
                f"### 白盒持久化记忆文件（共 {len(stored)} 份）",
                "",
            ])
            for f in stored:
                lines.append(f"#### `{f.get('track')}/{f.get('name')}` — {f.get('description') or ''}")
                lines.append("")
                lines.append("```markdown")
                lines.append(str(f.get("content", "")).rstrip())
                lines.append("```")
                lines.append("")

        lines.extend([
            f'<a id="qa-{aslug}"></a>',
            "",
            f"### {len(res['probes'])} 道探针原始问答",
            "",
        ])
        for p in res["probes"]:
            pid = p["probe_id"]
            ptopic = p.get("topic")
            topic_tag = f"{ptopic} · " if ptopic else ""
            verdict = "PASS" if p.get("strict_pass") else f"score={p.get('score', 0):.2f}"
            lines.append(f'<a id="{aslug}-{_anchor_slug(pid)}"></a>')
            lines.append("")
            lines.append(f"#### `{pid}`（{topic_tag}{p['kind']} · `{p['node_id']}`）— **{verdict}** · [↑ 顶部](#top)")
            lines.append("")
            lines.append(f"- **提问**: {p['question']}")
            lines.append(f"- **裁判判定**: `must={p.get('must_scores', p.get('must_hits'))}`, `must_not={p.get('must_not_violations')}` — {p.get('reason', '')}")
            ret_srcs = p.get("retrieved_sources") or []
            if aname == "full-history":
                lines.append(f"- **注入上下文**: 不做筛选，按时序全量注入所有混排独立会话原文（构造规则见 [{summary_fname} · Session 构造与混排](./{summary_fname}#session-构造与混排)）。")
            elif aname == "no-memory" or not ret_srcs:
                lines.append("- **注入上下文**: 无（仅输入当前问题）。")
            else:
                total_chunks = int(p.get("retrieved_chunks_count") or len(ret_srcs))
                sum_label = (
                    f"注入的辅助记忆片段（共 {total_chunks} 条，展示前 {len(ret_srcs)} 条）"
                    if total_chunks > len(ret_srcs)
                    else f"注入的辅助记忆片段（{len(ret_srcs)} 条）"
                )
                lines.append("")
                lines.append("<details>")
                lines.append(f"<summary>{sum_label}</summary>")
                lines.append("")
                for idx, src in enumerate(ret_srcs, start=1):
                    label = src.get("source") or src.get("track") or f"snippet-{idx}"
                    score = src.get("score")
                    score_txt = f"（score={score:.3f}）" if isinstance(score, (int, float)) else ""
                    lines.append(f"**片段 {idx}** · `{label}`{score_txt}")
                    lines.append("")
                    excerpt = str(src.get("excerpt") or "").strip()
                    if excerpt:
                        lines.extend(_markdown_text_fence(excerpt))
                        lines.append("")
                lines.append("</details>")
            lines.append("")
            lines.append("**原始回答:**")
            lines.append("")
            lines.append(_format_answer_markdown(str(p.get("answer", ""))))
            lines.append("")
            lines.append("---")
            lines.append("")

        if res.get("coding_balance_check"):
            cb = res["coding_balance_check"]
            lines.extend([
                f'<a id="coding-{aslug}"></a>',
                "",
                f"### 跨 Topic 附带检查：Coding（`P_coding = {cb['p_coding']}`）",
                "",
            ])
            for cp in cb.get("probes", []):
                lines.append(
                    f"- **`{cp['probe_id']}` ({cp['kind']})**: score=`{cp['score']}` — {cp.get('reason', '')}"
                )
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def _write_outputs(report: dict[str, Any], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = "multi_topic" if _is_multi_topic_report(report) else "storytalk"
    json_out = out_dir / f"{prefix}_eval_report.json"
    summary_out = out_dir / f"{prefix}_eval_summary.md"
    qa_out = out_dir / f"{prefix}_qa_records.md"
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    summary_out.write_text(render_markdown_report(report), encoding="utf-8", newline="\n")
    qa_out.write_text(render_qa_records_markdown(report), encoding="utf-8", newline="\n")
    print(f"WROTE: {json_out}")
    print(f"WROTE: {summary_out}")
    print(f"WROTE: {qa_out}")


def main() -> None:
    load_repo_dotenv()
    parser = argparse.ArgumentParser(description="Evaluate StoryTalk P/N benchmark scores without synthetic bench prompts.")
    adapter_order = ("no-memory", "full-history", "oracle", "memu", "memu-py", "hindsight", "mem0", "lcm-x", "mirix", "memsearch")
    parser.add_argument("--memsearch-top-k", type=int, default=10)
    parser.add_argument("--bundle", type=Path, default=DEFAULT_BUNDLE)
    parser.add_argument("--coding-bundle", type=Path, default=DEFAULT_CODING_BUNDLE)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument(
        "--adapters",
        nargs="+",
        default=["no-memory", "full-history", "oracle", "memu"],
        choices=adapter_order,
    )
    parser.add_argument("--baselines-only", action="store_true", help="Only run no-memory, full-history, and oracle baselines")
    parser.add_argument(
        "--skip-adapters",
        nargs="*",
        default=(),
        choices=adapter_order,
        help="Optional adapters to exclude from --adapters (e.g. --skip-adapters full-history during incremental runs)",
    )
    parser.add_argument("--skip-memorize", action="store_true", help="Skip memorize/retain and reuse existing DB in --run-dir")
    parser.add_argument(
        "--memorize-only",
        action="store_true",
        help="Only run memorize and save per-epoch snapshot(s) without running whitebox audit or probe QA evaluation",
    )
    parser.add_argument("--target-epoch", type=int, default=None, help="Target cumulative epoch to memorize & evaluate (defaults to bundle latest_epoch)")
    parser.add_argument(
        "--epoch-mode",
        default="fresh",
        choices=("fresh", "incremental", "skip"),
        help="Epoch DB strategy: fresh rebuilds up to target_epoch with snapshot; incremental validates SHA-256 & appends new epochs; skip reuses DB",
    )
    parser.add_argument("--rebuild-dirty", action="store_true", help="Under --epoch-mode incremental, automatically rebuild only dirty/mismatched adapters cleanly from scratch")
    parser.add_argument("--incremental-probes-only", action="store_true", help="When incrementally appending new epochs, evaluate only newly added probes and merge prior probe results from --merge-from")
    parser.add_argument("--rejudge", type=Path, default=None, help="Re-score saved answers in an existing report JSON")
    parser.add_argument("--render-only", type=Path, default=None, help="Re-render Markdown summary & Q&A files from an existing report JSON without calling any LLM")
    parser.add_argument("--merge-from", type=Path, default=None, help="Merge additional adapter results from an existing report JSON")
    parser.add_argument("--memorize-timings-from", type=Path, nargs="*", default=(), help="Optional prior report JSONs to preserve real memorize latency when running with --skip-memorize")
    parser.add_argument("--publish-dir", type=Path, default=None, help="Also export curated summary + Q&A records to a tracked dir")
    parser.add_argument("--max-recall-tokens", type=int, default=int(os.environ.get("BENCH_MAX_RECALL_TOKENS", "0")), help="Optional ablation cap on recall context tokens across memory frameworks (default: 0 = native framework defaults)")
    parser.add_argument(
        "--embed-preset",
        default="ollama-bge-m3",
        choices=("ollama-bge-m3", "env-file"),
        help="Embedding preset for local isolated MemU runs (default: local Ollama bge-m3)",
    )
    parser.add_argument("--ollama-base-url", default=os.environ.get("OLLAMA_BASE_URL", "http://127.0.0.1:11434"))
    parser.add_argument("--ollama-model", default=os.environ.get("OLLAMA_EMBED_MODEL", "bge-m3"))
    parser.add_argument("--memu-db", type=Path, default=None, help="Isolated SQLite path for MemUAdapter (defaults to <run-dir>/memu_storytalk.sqlite3)")
    parser.add_argument("--memu-top-k", type=int, default=int(os.environ.get("MEMU_RETRIEVE_TOP_K", "5")), help="Candidate file.top_k for memU worker retrieval")
    parser.add_argument("--memu-bm25-hybrid", action="store_true", help="Experimental: fuse CJK 2-gram BM25 with memU vector retrieval via RRF")
    parser.add_argument("--memu-env-file", type=Path, default=Path.home() / ".memu" / "voyage-nevatoken.env")
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--max-batch-chars", type=int, default=24000)
    parser.add_argument("--hindsight-repo", type=Path, default=Path(os.environ.get("HINDSIGHT_REPO", r"C:\lab\hindsight")))
    parser.add_argument("--hindsight-db-url", default=os.environ.get("HINDSIGHT_API_DATABASE_URL", "pg0://memory-bench-storytalk"))
    parser.add_argument("--hindsight-bank-id", default="storytalk")
    parser.add_argument("--hindsight-batch-size", type=int, default=3)
    parser.add_argument("--hindsight-recall-budget", default="mid", choices=("low", "mid", "high"))
    parser.add_argument("--hindsight-top-k", type=int, default=int(os.environ.get("HINDSIGHT_RECALL_TOP_K", "0")))
    parser.add_argument("--mem0-repo", type=Path, default=Path(os.environ.get("MEM0_REPO", r"C:\lab\mem0")))
    parser.add_argument("--mem0-storage-dir", type=Path, default=None, help="Isolated local directory for Mem0 Qdrant+SQLite store")
    parser.add_argument("--mem0-user-id", default=os.environ.get("MEM0_USER_ID", "storytalk"))
    parser.add_argument("--mem0-top-k", type=int, default=int(os.environ.get("MEM0_TOP_K", "20")))
    parser.add_argument("--mem0-threshold", type=float, default=float(os.environ.get("MEM0_THRESHOLD", "0.1")))
    parser.add_argument("--lcmx-repo", type=Path, default=Path(os.environ.get("LCMX_REPO", r"C:\lab\lcm-x")))
    parser.add_argument("--lcmx-storage-dir", type=Path, default=None, help="Isolated local directory for LCM-X SQLite DB")
    parser.add_argument("--lcmx-recall-limit", type=int, default=int(os.environ.get("LCMX_RECALL_LIMIT", "8")))
    parser.add_argument(
        "--lcmx-recall-detail",
        default=os.environ.get("LCMX_RECALL_DETAIL", "answer_ready"),
        choices=("answer_ready", "snippets"),
    )
    parser.add_argument("--mirix-repo", type=Path, default=Path(os.environ.get("MIRIX_REPO", r"C:\lab\MIRIX")))
    parser.add_argument("--mirix-storage-dir", type=Path, default=None, help="Isolated local directory for MIRIX SQLite DB")
    parser.add_argument("--mirix-user-id", default=os.environ.get("MIRIX_USER_ID", "storytalk"))
    parser.add_argument("--mirix-limit", type=int, default=int(os.environ.get("MIRIX_RETRIEVE_LIMIT", "10")))
    parser.add_argument("--mirix-chaining", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mirix-zh-bm25-patch", action="store_true", help="Experimental: enable CJK 2-gram BM25 + same-language topic extraction patch in MIRIX worker")
    parser.add_argument("--memu-py-repo", type=Path, default=None, help="Optional local memu-py checkout path with .venv (defaults to isolated uv Python 3.13 + memu-py==1.5.1)")
    parser.add_argument("--memu-py-storage-dir", type=Path, default=None, help="Isolated local directory for memu-py SQLite DB")
    parser.add_argument("--memu-py-user-id", default=os.environ.get("MEMU_PY_USER_ID", "storytalk"))
    parser.add_argument("--memu-py-version", default=os.environ.get("MEMU_PY_VERSION", "1.5.1"))
    parser.add_argument("--memu-py-retrieve-method", default=os.environ.get("MEMU_PY_RETRIEVE_METHOD", "rag"), choices=("rag", "llm"))
    parser.add_argument("--memu-py-route-intention", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--memu-py-sufficiency-check", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--memu-py-top-k", type=int, default=5, help="Top-k per tier (category/item/resource) for memu-py retrieval")
    parser.add_argument("--provider", default=None, help="LLM provider override in ~/.pi/agent/models.json (default: xnne-new)")
    parser.add_argument("--model", default=None, help="Answer/Judge model override (default: deepseek-flash)")
    parser.add_argument("--reasoning-effort", default=os.environ.get("BENCH_LLM_REASONING_EFFORT", "none"), help="Optional reasoning effort passed to Responses API (empty to omit)")
    parser.add_argument("--llm-workers", type=int, default=DEFAULT_LLM_WORKERS, help="Concurrent worker threads for cloud answer+judge calls per adapter (1 disables parallelism)")
    parser.add_argument("--pi-model", default=os.environ.get("MEMU_PI_MODEL", DEFAULT_PI_MODEL), help="Pi model for memu self-evolve executor")
    parser.add_argument(
        "--memu-executor",
        default=os.environ.get("MEMU_EXECUTOR", "direct"),
        choices=("pi", "pi-desc", "direct", "direct-twostep"),
        help="Executor for memU self-evolve jobs: single-shot direct LLM (default), two-step index+read direct LLM, or upstream Pi ReAct agent (with or without description index)",
    )
    parser.add_argument(
        "--memu-tracks",
        nargs="+",
        default=os.environ.get("MEMU_TRACKS", "memory").split(),
        choices=("memory", "skill"),
        help="Recall tracks enabled for memU memorize & retrieve (default: memory only)",
    )
    parser.add_argument("--no-coding-balance", action="store_true", help="Skip 4-probe Coding balance check")
    parser.add_argument("--no-tqdm", action="store_true", help="Disable terminal tqdm progress bars")
    parser.add_argument("--progress-file", type=Path, default=DEFAULT_PROGRESS_FILE, help="Atomic JSON progress file watched by bench_overlay.py")
    parser.add_argument("--overlay", action="store_true", help="Launch Catime-style floating progress overlay on Windows")
    parser.add_argument("--overlay-style", default=None, help="Optional initial overlay style (cat|hourglass|capsule|text|ring)")
    parser.add_argument("--overlay-theme", default=None, help="Optional initial overlay theme (cream_cheese|matcha|sakura|cyber_dark|minimal_light)")
    parser.add_argument("--overlay-layout", default=None, help="Optional initial overlay layout (standard|compact|badge)")
    parser.add_argument("--overlay-gif", type=Path, default=None, help="Optional custom GIF/WebP animation path for overlay")
    args = parser.parse_args()

    bundle_bytes = args.bundle.read_bytes()
    bundle = json.loads(bundle_bytes.decode("utf-8"))
    bundle_sha = hashlib.sha256(bundle_bytes).hexdigest()[:16]
    bundle_epochs = extract_bundle_epochs(bundle)
    max_bundle_epoch = max((int(e["epoch"]) for e in bundle_epochs), default=0)
    target_epoch = max_bundle_epoch if args.target_epoch is None else args.target_epoch
    if target_epoch < 0 or target_epoch > max_bundle_epoch:
        raise ValueError(f"--target-epoch must be in [0, {max_bundle_epoch}], got {target_epoch}")
    if target_epoch < max_bundle_epoch:
        bundle = slice_bundle_to_epoch(bundle, target_epoch)
    eff_epoch_mode = "skip" if args.skip_memorize else args.epoch_mode
    if args.memorize_only and args.skip_memorize:
        raise ValueError("Cannot combine --memorize-only with --skip-memorize")
    is_multi = _is_multi_topic_bundle(bundle)
    coding_bundle = (
        None
        if is_multi or args.no_coding_balance or not args.coding_bundle.is_file()
        else json.loads(args.coding_bundle.read_text(encoding="utf-8"))
    )

    if args.render_only is not None:
        existing = json.loads(args.render_only.read_text(encoding="utf-8"))
        target_dir = args.render_only.parent if args.run_dir == DEFAULT_RUN_DIR else args.run_dir
        _write_outputs(existing, target_dir)
        if args.publish_dir is not None:
            _write_outputs(existing, args.publish_dir)
        print("\n" + render_markdown_report(existing))
        return

    effort = args.reasoning_effort.strip() or None
    llm: LLMConfig | None = None if args.memorize_only else resolve_llm_config(args.model, args.provider, reasoning_effort=effort)

    if args.rejudge is not None:
        existing = json.loads(args.rejudge.read_text(encoding="utf-8"))
        full_report = rejudge_saved_report(existing, bundle, coding_bundle, llm, llm_workers=args.llm_workers)
        target_dir = args.rejudge.parent if args.run_dir == DEFAULT_RUN_DIR else args.run_dir
        _write_outputs(full_report, target_dir)
        if args.publish_dir is not None:
            _write_outputs(full_report, args.publish_dir)
        print("\n" + render_markdown_report(full_report))
        return

    selected = ["no-memory", "full-history", "oracle"] if args.baselines_only else list(args.adapters)
    skip_set = set(args.skip_adapters or ())
    selected = [a for a in selected if a not in skip_set]
    if not selected:
        raise ValueError("No adapters left to run after applying --skip-adapters")
    nr_keywords = load_no_rubrics_keywords()
    args.run_dir.mkdir(parents=True, exist_ok=True)
    epoch_mgr = EpochManifestManager(args.run_dir)

    results_by_name: dict[str, dict[str, Any]] = {}
    preserved_memorize_by_name: dict[str, dict[str, Any]] = {}
    preserved_whitebox_by_name: dict[str, dict[str, Any]] = {}
    prior_probes_by_name: dict[str, list[dict[str, Any]]] = {}
    prev_meta: dict[str, Any] = {}
    if args.merge_from is not None and args.merge_from.is_file():
        prev = json.loads(args.merge_from.read_text(encoding="utf-8"))
        prev_meta = dict(prev.get("meta", {}))
        prev_same_bundle = prev_meta.get("bundle_sha256") == bundle_sha and int(prev_meta.get("target_epoch", target_epoch)) == target_epoch
        for r in prev.get("results", []):
            results_by_name[r["adapter"]] = r
            if isinstance(r.get("probes"), list):
                prior_probes_by_name[r["adapter"]] = r["probes"]
            m_rec = r.get("memorize") or {}
            if float(m_rec.get("latency_ms") or 0.0) > 0:
                preserved_memorize_by_name[r["adapter"]] = m_rec
            wb_rec = r.get("whitebox_audit")
            if prev_same_bundle and isinstance(wb_rec, dict) and wb_rec.get("total_recall_files") is not None:
                preserved_whitebox_by_name[r["adapter"]] = wb_rec
    for tpath in args.memorize_timings_from:
        if tpath.is_file():
            tdata = json.loads(tpath.read_text(encoding="utf-8"))
            t_meta = dict(tdata.get("meta", {}))
            t_same_bundle = t_meta.get("bundle_sha256") == bundle_sha and int(t_meta.get("target_epoch", target_epoch)) == target_epoch
            for r in tdata.get("results", []):
                m_rec = r.get("memorize") or {}
                if float(m_rec.get("latency_ms") or 0.0) > 0:
                    preserved_memorize_by_name[r["adapter"]] = m_rec
                wb_rec = r.get("whitebox_audit")
                if t_same_bundle and isinstance(wb_rec, dict) and wb_rec.get("total_recall_files") is not None:
                    preserved_whitebox_by_name[r["adapter"]] = wb_rec

    memu_embed_meta: dict[str, Any] = {}
    tracker = EvalProgressTracker(
        selected,
        progress_file=args.progress_file,
        run_title="Memory Bench",
        enable_tqdm=not args.no_tqdm,
        skip_memorize=(eff_epoch_mode == "skip"),
        llm_workers=args.llm_workers,
    )
    if args.overlay:
        launch_overlay_process(
            args.progress_file,
            style=args.overlay_style,
            theme=args.overlay_theme,
            layout=args.overlay_layout,
            gif=args.overlay_gif,
        )

    def _run_persistent_epoch_adapter(
        name: str,
        *,
        cfg_summary: dict[str, Any],
        snap_target: SnapshotTarget,
        build_adapter: Callable[[bool], MemoryAdapter],
    ) -> dict[str, Any] | None:
        cfg_fp = adapter_config_fingerprint(name, cfg_summary)
        plan = epoch_mgr.plan_adapter(
            name,
            epoch_mode="incremental" if name == "memsearch" and eff_epoch_mode == "skip" else eff_epoch_mode,
            target_epoch=target_epoch,
            bundle=bundle,
            config_fingerprint=cfg_fp,
            target=snap_target,
            rebuild_dirty=args.rebuild_dirty,
        )
        if plan.action == "blocked_dirty":
            raise RuntimeError(
                f"[{name}] 无法按增量模式接续 epoch={target_epoch}：{plan.dirty_reason}\n"
                f"请单独重建该失效库（无需重跑其他框架）：\n"
                f"  --adapters {name} --epoch-mode fresh --target-epoch {target_epoch}\n"
                f"或在当前命令追加 `--rebuild-dirty` 自动仅重建该脏库。"
            )
        # The live directory can contain a later epoch, or an earlier rollback.
        if name == "memsearch" and not plan.fresh_db and plan.restore_epoch is None:
            raise RuntimeError("Missing memsearch snapshot; rebuild with --epoch-mode fresh")
        if eff_epoch_mode == "skip" and plan.action != "reuse":
            raise RuntimeError(f"[{name}] No reusable snapshot for epoch={target_epoch}")
        if plan.action == "append" and plan.restore_epoch is not None:
            tracker.log(f"  [{name}] epoch incremental append: e{plan.built_epoch} -> e{target_epoch} ({len(plan.delta_sessions)} new sessions)")
            epoch_mgr.restore_epoch_snapshot(name, plan.restore_epoch, snap_target)
        elif plan.action == "reuse" and plan.restore_epoch is not None and (name == "memsearch" or not snap_target.exists_nonempty()):
            tracker.log(f"  [{name}] restoring epoch={plan.restore_epoch} snapshot to {snap_target.live_path}")
            epoch_mgr.restore_epoch_snapshot(name, plan.restore_epoch, snap_target)

        if args.memorize_only and plan.action == "reuse":
            tracker.log(f"  [{name}] memorize-only skipped (already built up to epoch={target_epoch})")
            return None

        epochs_in_delta = (
            sorted({int(s.get("epoch", 0)) for s in plan.delta_sessions})
            if plan.action in ("fresh", "append")
            else []
        )
        checkpoint_epochs = epochs_in_delta if args.memorize_only else epochs_in_delta[:-1]
        prev_ep: int | None = plan.built_epoch if plan.action == "append" else None
        prior_latency_ms = 0.0
        prior_batches = 0
        prior_sessions = 0
        ran_first_fresh = False

        for ep_idx, ep in enumerate(checkpoint_epochs):
            ep_sessions = [s for s in plan.delta_sessions if int(s.get("epoch", 0)) == ep]
            ep_bundle = slice_bundle_to_epoch(bundle, ep) if ep < target_epoch else bundle
            is_first_fresh = bool(plan.fresh_db and ep_idx == 0)
            if is_first_fresh:
                ran_first_fresh = True
                if name == "memu" and snap_target.live_path is not None:
                    for p in (snap_target.live_path, Path(f"{snap_target.live_path}-wal"), Path(f"{snap_target.live_path}-shm")):
                        if p.exists():
                            p.unlink()
            ep_adapter = build_adapter(is_first_fresh)
            try:
                tracker.begin_stage("memorize", len(ep_sessions), detail=f"{name} memorize e{ep}")
                ep_mem_report = _invoke_memorize(
                    ep_adapter,
                    ep_sessions,
                    progress_cb=tracker.build_memorize_callback(len(ep_sessions)),
                )
                tracker.finish_stage(detail=f"e{ep}: {len(ep_sessions)} sessions")
            finally:
                if hasattr(ep_adapter, "close"):
                    ep_adapter.close()
            ep_mem_info = asdict(ep_mem_report)
            epoch_mgr.record_epoch_success(
                name,
                target_epoch=ep,
                bundle=ep_bundle,
                config_fingerprint=cfg_fp,
                config_summary=cfg_summary,
                target=snap_target,
                memorize_info=ep_mem_info,
                append_from_epoch=prev_ep,
            )
            prev_ep = ep
            prior_latency_ms += float(ep_mem_info.get("latency_ms") or 0.0)
            prior_batches += int(ep_mem_info.get("batches") or 0)
            prior_sessions += int(ep_mem_info.get("sessions_ingested") or len(ep_sessions))

        if args.memorize_only:
            tracker.log(
                f"  [{name}] memorize-only done up to epoch={target_epoch} "
                f"({prior_sessions} sessions, {prior_latency_ms:.0f}ms)"
            )
            return None

        assert llm is not None
        final_is_fresh = bool(plan.fresh_db and not ran_first_fresh)
        if name == "memu" and final_is_fresh and snap_target.live_path is not None:
            for p in (snap_target.live_path, Path(f"{snap_target.live_path}-wal"), Path(f"{snap_target.live_path}-shm")):
                if p.exists():
                    p.unlink()

        final_sessions = (
            [s for s in plan.delta_sessions if int(s.get("epoch", 0)) == epochs_in_delta[-1]]
            if epochs_in_delta
            else plan.delta_sessions
        )
        adapter = build_adapter(final_is_fresh)
        post_cb: Callable[[dict[str, Any]], None] | None = None
        if plan.action in ("fresh", "append"):
            append_from = prev_ep
            def _commit_snapshot(mem_info: dict[str, Any]) -> None:
                epoch_mgr.record_epoch_success(
                    name,
                    target_epoch=target_epoch,
                    bundle=bundle,
                    config_fingerprint=cfg_fp,
                    config_summary=cfg_summary,
                    target=snap_target,
                    memorize_info=mem_info,
                    append_from_epoch=append_from,
                )
            post_cb = _commit_snapshot

        preserved_mem = preserved_memorize_by_name.get(name)
        if plan.action == "reuse" and preserved_mem is None:
            st_ep = ((epoch_mgr.get_adapter_state(name) or {}).get("epochs") or {}).get(str(target_epoch)) or {}
            if float(st_ep.get("memorize_latency_ms") or 0.0) > 0:
                preserved_mem = {
                    "sessions_ingested": st_ep.get("sessions_ingested_in_step", 0),
                    "batches": st_ep.get("memorize_batches", 0),
                    "latency_ms": st_ep.get("memorize_latency_ms", 0.0),
                }

        min_probe_ep = (plan.built_epoch + 1) if (args.incremental_probes_only and plan.action == "append" and plan.built_epoch is not None) else None
        res = evaluate_adapter(
            name,
            adapter,
            bundle,
            coding_bundle,
            llm,
            nr_keywords,
            skip_memorize=(plan.action == "reuse"),
            max_recall_tokens=args.max_recall_tokens,
            llm_workers=args.llm_workers,
            preserved_memorize=preserved_mem,
            preserved_whitebox=preserved_whitebox_by_name.get(name),
            memorize_sessions=final_sessions,
            post_memorize_cb=post_cb,
            prior_probes=prior_probes_by_name.get(name),
            min_probe_epoch=min_probe_ep,
            tracker=tracker,
        )
        if len(epochs_in_delta) > 1 and isinstance(res.get("memorize"), dict):
            m_dict = dict(res["memorize"])
            m_dict["sessions_ingested"] = int(m_dict.get("sessions_ingested") or 0) + prior_sessions
            m_dict["batches"] = int(m_dict.get("batches") or 0) + prior_batches
            m_dict["latency_ms"] = round(float(m_dict.get("latency_ms") or 0.0) + prior_latency_ms, 3)
            res["memorize"] = m_dict
        res["epoch"] = {
            "target_epoch": target_epoch,
            "action": plan.action,
            "built_from_epoch": plan.built_epoch,
            "dirty_rebuilt": bool(plan.dirty_reason),
            "dirty_reason": plan.dirty_reason,
            "config_fingerprint": cfg_fp[:16],
        }
        return res

    try:
        for a_idx, name in enumerate(selected):
            tracker.begin_adapter(a_idx, name, skip_memorize=(eff_epoch_mode == "skip"))
            if name in ("no-memory", "full-history", "oracle"):
                if args.memorize_only:
                    tracker.log(f"  [{name}] skipped under --memorize-only")
                    continue
                assert llm is not None
            if name == "no-memory":
                results_by_name[name] = evaluate_adapter(name, NoMemoryAdapter(), bundle, coding_bundle, llm, nr_keywords, max_recall_tokens=args.max_recall_tokens, llm_workers=args.llm_workers, tracker=tracker)
            elif name == "full-history":
                results_by_name[name] = evaluate_adapter(name, FullHistoryAdapter(), bundle, coding_bundle, llm, nr_keywords, max_recall_tokens=args.max_recall_tokens, llm_workers=args.llm_workers, tracker=tracker)
            elif name == "oracle":
                results_by_name[name] = evaluate_adapter(name, OracleAdapter(), bundle, coding_bundle, llm, nr_keywords, max_recall_tokens=args.max_recall_tokens, llm_workers=args.llm_workers, tracker=tracker)
            elif name == "memu":
                db_path = args.memu_db or (args.run_dir / "memu_storytalk.sqlite3")
                memu_tracks = tuple(dict.fromkeys(args.memu_tracks))
                if args.embed_preset == "ollama-bge-m3":
                    ensure_ollama_model(args.ollama_model, args.ollama_base_url)
                    cfg = MemUConfig.for_ollama_bge_m3(
                        db_path=db_path,
                        model=args.ollama_model,
                        base_url=args.ollama_base_url,
                        batch_size=args.batch_size,
                        max_batch_chars=args.max_batch_chars,
                        retrieve_top_k=args.memu_top_k,
                        bm25_hybrid=bool(args.memu_bm25_hybrid),
                        tracks=memu_tracks,
                    )
                else:
                    embed_env = load_memu_embed_env(args.memu_env_file.expanduser()) if args.memu_env_file else {}
                    cfg = MemUConfig(
                        db_path=db_path,
                        memory_mode="local",
                        embed_provider=embed_env.get("MEMU_EMBED_PROVIDER"),
                        embed_model=embed_env.get("MEMU_EMBED_MODEL"),
                        base_url=embed_env.get("MEMU_BASE_URL"),
                        api_key=embed_env.get("MEMU_API_KEY"),
                        batch_size=args.batch_size,
                        max_batch_chars=args.max_batch_chars,
                        retrieve_top_k=args.memu_top_k,
                        bm25_hybrid=bool(args.memu_bm25_hybrid),
                        tracks=memu_tracks,
                    )
                memu_embed_meta.update({
                    "memu_memory_mode": cfg.memory_mode,
                    "memu_embed_preset": args.embed_preset,
                    "memu_embed_provider": cfg.embed_provider,
                    "memu_embed_model": cfg.embed_model,
                    "memu_embed_base_url": cfg.base_url,
                    "memu_isolated_db": str(db_path),
                    "memu_retrieve_top_k": cfg.retrieve_top_k,
                    "memu_bm25_hybrid": cfg.bm25_hybrid,
                    "memu_tracks": list(cfg.tracks),
                    "memu_executor": args.memu_executor,
                })
                memu_cfg_summary = {
                    "memory_mode": cfg.memory_mode,
                    "embed_provider": cfg.embed_provider,
                    "embed_model": cfg.embed_model,
                    "tracks": list(cfg.tracks),
                    "executor": args.memu_executor,
                    "pi_model": args.pi_model,
                    "batch_size": args.batch_size,
                    "max_batch_chars": args.max_batch_chars,
                }
                if cfg.bm25_hybrid:
                    memu_cfg_summary["bm25_hybrid"] = True
                def _build_memu(is_fresh: bool, _cfg: MemUConfig = cfg) -> MemoryAdapter:
                    _cfg.fresh_db = is_fresh
                    if args.memu_executor == "direct":
                        executor: Any = DirectLLMExecutor(
                            model=args.pi_model,
                            provider=args.provider,
                            reasoning_effort=effort,
                            tracks=_cfg.tracks,
                            logs_dir=args.run_dir / "direct_executor_logs",
                        )
                    elif args.memu_executor == "direct-twostep":
                        executor = DirectTwoStepExecutor(
                            model=args.pi_model,
                            provider=args.provider,
                            reasoning_effort=effort,
                            tracks=_cfg.tracks,
                            logs_dir=args.run_dir / "direct_executor_logs",
                        )
                    elif args.memu_executor == "pi-desc":
                        executor = PiExecutor(
                            model=args.pi_model,
                            tracks=_cfg.tracks,
                            logs_dir=args.run_dir / "pi_executor_logs",
                            include_descriptions=True,
                        )
                    else:
                        executor = PiExecutor(
                            model=args.pi_model,
                            tracks=_cfg.tracks,
                            logs_dir=args.run_dir / "pi_executor_logs",
                        )
                    return MemUAdapter(_cfg, executor=executor)

                _res = _run_persistent_epoch_adapter(
                    name,
                    cfg_summary=memu_cfg_summary,
                    snap_target=SnapshotTarget(kind="sqlite_file", live_path=db_path),
                    build_adapter=_build_memu,
                )
                if _res is not None:
                    results_by_name[name] = _res
            elif name == "hindsight":
                hcfg = HindsightConfig.from_env(
                    bank_id=args.hindsight_bank_id,
                    database_url=args.hindsight_db_url,
                    logs_dir=args.run_dir / "hindsight_logs",
                    fresh_db=True,
                )
                hcfg.hindsight_repo = args.hindsight_repo
                hcfg.batch_size = args.hindsight_batch_size
                hcfg.recall_budget = args.hindsight_recall_budget
                hcfg.recall_top_k = args.hindsight_top_k
                if (
                    (args.provider is not None or args.model is not None)
                    and llm is not None
                    and not os.environ.get("HINDSIGHT_API_LLM_API_KEY")
                    and not os.environ.get("HINDSIGHT_API_LLM_BASE_URL")
                ):
                    hcfg.llm_provider = "deepseek" if "deepseek.com" in llm.base_url.lower() else "openai"
                    hcfg.llm_base_url = llm.base_url
                    hcfg.llm_model = llm.model
                    hcfg.llm_api_key = llm.api_key
                    hcfg.llm_reasoning_effort = llm.reasoning_effort
                hcfg.embed_model = args.ollama_model
                ollama_v1 = args.ollama_base_url.rstrip("/")
                if not ollama_v1.endswith("/v1"):
                    ollama_v1 = f"{ollama_v1}/v1"
                hcfg.embed_base_url = ollama_v1
                if hcfg.embed_provider.lower() == "openai" and "11434" in hcfg.embed_base_url:
                    ensure_ollama_model(hcfg.embed_model, args.ollama_base_url)
                memu_embed_meta.update({
                    "hindsight_database_url": hcfg.database_url,
                    "hindsight_llm_provider": hcfg.llm_provider,
                    "hindsight_llm_model": hcfg.llm_model,
                    "hindsight_embed_model": hcfg.embed_model,
                    "hindsight_reranker": hcfg.reranker_provider,
                    "hindsight_recall_top_k": hcfg.recall_top_k,
                    "hindsight_recall_max_tokens": hcfg.recall_max_tokens,
                })
                pg0_dir = pg0_instance_dir(hcfg.database_url)
                h_snap = (
                    SnapshotTarget(kind="dir", live_path=pg0_dir)
                    if pg0_dir is not None
                    else SnapshotTarget(kind="external", live_path=None)
                )
                h_summary = {
                    "bank_id": hcfg.bank_id,
                    "llm_provider": hcfg.llm_provider,
                    "llm_model": hcfg.llm_model,
                    "embed_provider": hcfg.embed_provider,
                    "embed_model": hcfg.embed_model,
                    "batch_size": hcfg.batch_size,
                    "auto_consolidation": hcfg.enable_auto_consolidation,
                }
                def _build_hindsight(is_fresh: bool, _hcfg: HindsightConfig = hcfg) -> MemoryAdapter:
                    _hcfg.fresh_db = is_fresh
                    return HindsightAdapter(_hcfg)

                _res = _run_persistent_epoch_adapter(
                    name,
                    cfg_summary=h_summary,
                    snap_target=h_snap,
                    build_adapter=_build_hindsight,
                )
                if _res is not None:
                    results_by_name[name] = _res
            elif name == "mem0":
                mem0_store = args.mem0_storage_dir or (args.run_dir / "mem0_db")
                mcfg = Mem0Config.from_env(
                    user_id=args.mem0_user_id,
                    storage_dir=mem0_store,
                    logs_dir=args.run_dir / "mem0_logs",
                    fresh_db=True,
                )
                mcfg.mem0_repo = args.mem0_repo
                mcfg.top_k = args.mem0_top_k
                mcfg.threshold = args.mem0_threshold
                mcfg.embed_model = args.ollama_model
                if llm is not None and not os.environ.get("MEM0_LLM_API_KEY") and not os.environ.get("MEM0_LLM_BASE_URL"):
                    mcfg.llm_provider = "openai"
                    mcfg.llm_base_url = llm.base_url
                    mcfg.llm_model = llm.model
                    mcfg.llm_api_key = llm.api_key
                    mcfg.llm_reasoning_effort = llm.reasoning_effort
                ollama_v1 = args.ollama_base_url.rstrip("/")
                if not ollama_v1.endswith("/v1"):
                    ollama_v1 = f"{ollama_v1}/v1"
                mcfg.embed_base_url = ollama_v1
                if mcfg.embed_provider.lower() == "openai" and "11434" in mcfg.embed_base_url:
                    ensure_ollama_model(mcfg.embed_model, args.ollama_base_url)
                memu_embed_meta.update({
                    "mem0_storage_dir": str(mcfg.storage_dir),
                    "mem0_llm_provider": mcfg.llm_provider,
                    "mem0_llm_model": mcfg.llm_model,
                    "mem0_embed_model": mcfg.embed_model,
                    "mem0_top_k": mcfg.top_k,
                    "mem0_threshold": mcfg.threshold,
                    "mem0_hybrid_mode": "semantic+bm25+entity",
                })
                m_summary = {
                    "user_id": mcfg.user_id,
                    "collection_name": mcfg.collection_name,
                    "llm_provider": mcfg.llm_provider,
                    "llm_model": mcfg.llm_model,
                    "embed_provider": mcfg.embed_provider,
                    "embed_model": mcfg.embed_model,
                    "infer": mcfg.infer,
                    "hybrid_mode": "semantic+bm25+entity",
                }
                def _build_mem0(is_fresh: bool, _mcfg: Mem0Config = mcfg) -> MemoryAdapter:
                    _mcfg.fresh_db = is_fresh
                    return Mem0Adapter(_mcfg)

                _res = _run_persistent_epoch_adapter(
                    name,
                    cfg_summary=m_summary,
                    snap_target=SnapshotTarget(kind="dir", live_path=mcfg.storage_dir),
                    build_adapter=_build_mem0,
                )
                if _res is not None:
                    results_by_name[name] = _res
            elif name == "memsearch":
                ms_store = args.run_dir / "memsearch_db"
                memu_embed_meta.update({
                    "memsearch_storage_dir": str(ms_store),
                    "memsearch_embed_provider": "ollama-openai-compatible",
                    "memsearch_embed_model": args.ollama_model,
                    "memsearch_top_k": args.memsearch_top_k,
                })
                _res = _run_persistent_epoch_adapter(
                    name,
                    cfg_summary={"embedding_model": args.ollama_model, "embedding_provider": "ollama-openai-compatible",
                                 "markdown_version": 1, "storage_dir": str(ms_store.resolve())},
                    snap_target=SnapshotTarget(kind="dir", live_path=ms_store),
                    build_adapter=lambda fresh: MemSearchAdapter(
                        args.run_dir, fresh_db=fresh, model=args.ollama_model,
                        base_url=args.ollama_base_url, top_k=args.memsearch_top_k,
                    ),
                )
                if _res is not None:
                    results_by_name[name] = _res
            elif name == "lcm-x":
                lcmx_store = args.lcmx_storage_dir or (args.run_dir / "lcmx_db")
                lcfg = LcmXConfig.from_env(
                    storage_dir=lcmx_store,
                    fresh_db=True,
                )
                lcfg.lcmx_repo = args.lcmx_repo
                lcfg.recall_limit = args.lcmx_recall_limit
                lcfg.recall_detail = args.lcmx_recall_detail
                lcfg.embedding_model = args.ollama_model
                ollama_root = args.ollama_base_url.rstrip("/")
                if ollama_root.endswith("/v1"):
                    ollama_root = ollama_root[:-3]
                lcfg.ollama_base_url = ollama_root
                if lcfg.embedding_provider.lower() == "ollama" and "11434" in lcfg.ollama_base_url:
                    ensure_ollama_model(lcfg.embedding_model, args.ollama_base_url)
                memu_embed_meta.update({
                    "lcmx_storage_dir": str(lcfg.storage_dir),
                    "lcmx_embed_provider": lcfg.embedding_provider,
                    "lcmx_embed_model": lcfg.embedding_model,
                    "lcmx_recall_limit": lcfg.recall_limit,
                    "lcmx_recall_detail": lcfg.recall_detail,
                })
                l_summary = {
                    "embedding_provider": lcfg.embedding_provider,
                    "embedding_model": lcfg.embedding_model,
                    "chunk_policy": lcfg.chunk_policy,
                }
                def _build_lcmx(is_fresh: bool, _lcfg: LcmXConfig = lcfg) -> MemoryAdapter:
                    _lcfg.fresh_db = is_fresh
                    return LcmXAdapter(_lcfg)

                _res = _run_persistent_epoch_adapter(
                    name,
                    cfg_summary=l_summary,
                    snap_target=SnapshotTarget(kind="dir", live_path=lcfg.storage_dir),
                    build_adapter=_build_lcmx,
                )
                if _res is not None:
                    results_by_name[name] = _res
            elif name == "mirix":
                mirix_store = args.mirix_storage_dir or (args.run_dir / "mirix_db")
                mxcfg = MirixConfig.from_env(
                    user_id=args.mirix_user_id,
                    storage_dir=mirix_store,
                    logs_dir=args.run_dir / "mirix_logs",
                    fresh_db=True,
                )
                mxcfg.mirix_repo = args.mirix_repo
                mxcfg.retrieve_limit = args.mirix_limit
                mxcfg.chaining = bool(args.mirix_chaining)
                if args.mirix_zh_bm25_patch:
                    mxcfg.zh_bm25_patch = True
                mxcfg.embed_model = args.ollama_model
                if llm is not None and not os.environ.get("MIRIX_LLM_API_KEY") and not os.environ.get("MIRIX_LLM_BASE_URL"):
                    mxcfg.llm_endpoint_type = "openai"
                    mxcfg.llm_base_url = llm.base_url
                    mxcfg.llm_model = llm.model
                    mxcfg.llm_api_key = llm.api_key
                ollama_root = args.ollama_base_url.rstrip("/")
                if ollama_root.endswith("/v1"):
                    ollama_root = ollama_root[:-3]
                mxcfg.embed_endpoint_type = "ollama"
                mxcfg.embed_base_url = ollama_root
                ensure_ollama_model(mxcfg.embed_model, args.ollama_base_url)
                memu_embed_meta.update({
                    "mirix_storage_dir": str(mxcfg.storage_dir),
                    "mirix_llm_provider": mxcfg.llm_endpoint_type,
                    "mirix_llm_model": mxcfg.llm_model,
                    "mirix_embed_model": mxcfg.embed_model,
                    "mirix_retrieve_limit": mxcfg.retrieve_limit,
                    "mirix_chaining": mxcfg.chaining,
                    "mirix_zh_bm25_patch": mxcfg.zh_bm25_patch,
                })
                mx_summary = {
                    "user_id": mxcfg.user_id,
                    "llm_endpoint_type": mxcfg.llm_endpoint_type,
                    "llm_model": mxcfg.llm_model,
                    "embed_endpoint_type": mxcfg.embed_endpoint_type,
                    "embed_model": mxcfg.embed_model,
                    "chaining": mxcfg.chaining,
                }
                if mxcfg.zh_bm25_patch:
                    mx_summary["zh_bm25_patch"] = True
                def _build_mirix(is_fresh: bool, _mxcfg: MirixConfig = mxcfg) -> MemoryAdapter:
                    _mxcfg.fresh_db = is_fresh
                    return MirixAdapter(_mxcfg)

                _res = _run_persistent_epoch_adapter(
                    name,
                    cfg_summary=mx_summary,
                    snap_target=SnapshotTarget(kind="dir", live_path=mxcfg.storage_dir),
                    build_adapter=_build_mirix,
                )
                if _res is not None:
                    results_by_name[name] = _res
            elif name == "memu-py":
                mpy_store = args.memu_py_storage_dir or (args.run_dir / "memu_py_db")
                mpy_cfg = MemuPyConfig.from_env(
                    user_id=args.memu_py_user_id,
                    storage_dir=mpy_store,
                    logs_dir=args.run_dir / "memu_py_logs",
                    fresh_db=True,
                )
                if args.memu_py_repo is not None:
                    mpy_cfg.memu_py_repo = args.memu_py_repo
                mpy_cfg.package_version = args.memu_py_version
                mpy_cfg.retrieve_method = args.memu_py_retrieve_method
                mpy_cfg.route_intention = bool(args.memu_py_route_intention)
                mpy_cfg.sufficiency_check = bool(args.memu_py_sufficiency_check)
                mpy_cfg.category_top_k = args.memu_py_top_k
                mpy_cfg.item_top_k = args.memu_py_top_k
                mpy_cfg.resource_top_k = args.memu_py_top_k
                mpy_cfg.embed_model = args.ollama_model
                if llm is not None and not os.environ.get("MEMU_PY_LLM_API_KEY") and not os.environ.get("MEMU_PY_LLM_BASE_URL"):
                    mpy_cfg.llm_base_url = llm.base_url
                    mpy_cfg.llm_model = llm.model
                    mpy_cfg.llm_api_key = llm.api_key
                    mpy_cfg.llm_reasoning_effort = llm.reasoning_effort
                ollama_v1 = args.ollama_base_url.rstrip("/")
                if not ollama_v1.endswith("/v1"):
                    ollama_v1 = f"{ollama_v1}/v1"
                mpy_cfg.embed_base_url = ollama_v1
                ensure_ollama_model(mpy_cfg.embed_model, args.ollama_base_url)
                memu_embed_meta.update({
                    "memu_py_version": mpy_cfg.package_version,
                    "memu_py_storage_dir": str(mpy_cfg.storage_dir),
                    "memu_py_llm_model": mpy_cfg.llm_model,
                    "memu_py_embed_model": mpy_cfg.embed_model,
                    "memu_py_retrieve_method": mpy_cfg.retrieve_method,
                    "memu_py_route_intention": mpy_cfg.route_intention,
                    "memu_py_sufficiency_check": mpy_cfg.sufficiency_check,
                    "memu_py_top_k": mpy_cfg.item_top_k,
                })
                mpy_summary = {
                    "package_version": mpy_cfg.package_version,
                    "user_id": mpy_cfg.user_id,
                    "llm_model": mpy_cfg.llm_model,
                    "embed_model": mpy_cfg.embed_model,
                }
                def _build_memu_py(is_fresh: bool, _mpy_cfg: MemuPyConfig = mpy_cfg) -> MemoryAdapter:
                    _mpy_cfg.fresh_db = is_fresh
                    return MemuPyAdapter(_mpy_cfg)

                _res = _run_persistent_epoch_adapter(
                    name,
                    cfg_summary=mpy_summary,
                    snap_target=SnapshotTarget(kind="dir", live_path=mpy_cfg.storage_dir),
                    build_adapter=_build_memu_py,
                )
                if _res is not None:
                    results_by_name[name] = _res
    except KeyboardInterrupt:
        tracker.close(status="interrupted", error="Interrupted by user (Ctrl+C)")
        raise
    except BaseException as exc:
        tracker.close(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise

    if args.memorize_only:
        tracker.close(status="done", summary=f"memorize-only e{target_epoch}")
        print(f"\nMEMORIZE-ONLY DONE: target_epoch={target_epoch}, adapters={selected}, manifest={epoch_mgr.path}")
        return

    assert llm is not None
    tracker.begin_stage("reporting", 1, detail="汇总与写入报告")

    order_rank = {name: rank for rank, name in enumerate(adapter_order)}
    ordered_results = [results_by_name[k] for k in sorted(results_by_name, key=lambda x: (order_rank.get(x, 99), x))]

    nm_res = results_by_name.get("no-memory")
    q_in_toks = [
        int((p.get("answer_usage") or {}).get("input_tokens") or 0)
        for p in (nm_res or {}).get("probes", [])
    ] if nm_res else None
    for res in ordered_results:
        if res.get("adapter") in preserved_memorize_by_name and float((res.get("memorize") or {}).get("latency_ms") or 0.0) <= 0:
            res["memorize"] = {**preserved_memorize_by_name[res["adapter"]], "reused_from_prior_run": True}
        res["performance"] = _compute_performance_summary(res, q_in_toks)

    is_partial_merge = bool(args.merge_from is not None and prev_meta and set(selected) < set(results_by_name))
    board_ans_provider = prev_meta.get("answer_provider") if is_partial_merge and prev_meta.get("answer_provider") else llm.provider
    board_ans_model = prev_meta.get("answer_model") if is_partial_merge and prev_meta.get("answer_model") else llm.model
    board_judge_model = prev_meta.get("judge_model") if is_partial_merge and prev_meta.get("judge_model") else llm.model

    merged_meta = {
        **prev_meta,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "bundle_path": str(args.bundle.relative_to(ROOT)) if args.bundle.is_relative_to(ROOT) else str(args.bundle),
        "bundle_sha256": bundle_sha,
        "target_epoch": target_epoch,
        "epoch_mode": eff_epoch_mode,
        "epoch_manifest_path": str(epoch_mgr.path.relative_to(ROOT)) if epoch_mgr.path.is_relative_to(ROOT) else str(epoch_mgr.path),
        "answer_provider": board_ans_provider,
        "answer_model": board_ans_model,
        "judge_model": board_judge_model,
        "max_recall_tokens": args.max_recall_tokens,
        "llm_workers": max(1, int(args.llm_workers or 1)),
        **memu_embed_meta,
        "prompt_injection": "neutral-memory-slot-v1",
    }
    if "memu" in selected or not prev_meta:
        merged_meta["pi_executor_model"] = args.pi_model
        merged_meta["memu_batch_size"] = args.batch_size
        merged_meta["memu_max_batch_chars"] = args.max_batch_chars
        if is_partial_merge and (llm.provider != board_ans_provider or llm.model != board_ans_model):
            merged_meta["memu_eval_llm"] = f"{llm.provider}/{llm.model}"

    full_report = {
        "meta": merged_meta,
        "mix_plan": bundle.get("mix_plan", {}),
        "results": ordered_results,
    }
    _write_outputs(full_report, args.run_dir)
    if args.publish_dir is not None:
        _write_outputs(full_report, args.publish_dir)
    done_parts = [
        f"{r['adapter']}:P={r.get('scores', {}).get('P_overall', r.get('scores', {}).get('P_story', '-'))}"
        for r in ordered_results
        if r.get("adapter") in selected
    ]
    tracker.close(status="done", summary=" | ".join(done_parts[:4]))
    print("\n" + render_markdown_report(full_report))


if __name__ == "__main__":
    main()
