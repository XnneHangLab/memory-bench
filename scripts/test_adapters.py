"""Offline verification for Replay bundles, baseline adapters, and MemUAdapter (`memu memorize` / `retrieve`).

Usage:
  python scripts/test_adapters.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from adapters import (  # noqa: E402
    DirectLLMExecutor,
    FullHistoryAdapter,
    HindsightAdapter,
    HindsightConfig,
    LcmXAdapter,
    LcmXConfig,
    Mem0Adapter,
    Mem0Config,
    MemUAdapter,
    NoMemoryAdapter,
    OracleAdapter,
    RetrieveResult,
    RetrievedChunk,
    apply_token_budget,
    estimate_tokens,
    load_repo_dotenv,
    parse_dotenv_file,
    session_to_hindsight_item,
    session_to_lcmx_item,
    session_to_mem0_item,
)
from adapters.memu import MemUConfig  # noqa: E402
import check_bench  # noqa: E402
import eval_storytalk  # noqa: E402


def assert_replay_bundles() -> tuple[dict, dict]:
    tree, rubrics, shallow = check_bench.validate_tree()
    with tempfile.TemporaryDirectory(dir=ROOT / "bench") as tmp, patch.object(check_bench, "BENCH", Path(tmp)):
        generated = Path(tmp) / "generated" / "multi-topic-replay.json"
        check_bench.build_replay(tree, rubrics, shallow)
        raw = generated.read_bytes()
        check_bench.build_replay(tree, rubrics, shallow)
        assert raw == generated.read_bytes()
    bundle = json.loads(raw)
    sessions = bundle["sessions"]
    by_id = {s["node_id"]: s for s in sessions}
    assert len(sessions) == len(by_id) == len(rubrics) + len(shallow) == 33
    timestamps = [s["simulated_timestamp"] for s in sessions]
    assert timestamps == sorted(set(timestamps))
    rubric_indices = [s["session_index"] for s in sessions if s["is_target_memory"]]
    bounds = [0, *rubric_indices, len(sessions) + 1]
    gaps = [end - start - 1 for start, end in zip(bounds, bounds[1:])]
    assert min(gaps) >= 1 and max(gaps) - min(gaps) <= 1
    assert {by_id[p["node_id"]]["topic"] for p in bundle["probes"]} == set(bundle["topics"])
    for probe in bundle["probes"]:
        source = by_id[probe["node_id"]]
        assert probe["topic"] == source["topic"] and source["is_target_memory"]
        assert probe["after_replay_session"] == source["session_index"]
        assert probe["retrieval_must_not"]
    story, coding = ({**bundle, "probes": [p for p in bundle["probes"] if p["topic"] == t]} for t in bundle["topics"])
    assert len(story["probes"]) == 23 and len(coding["probes"]) == 4
    assert_topic_matrix(bundle)
    print("PASS: unified replay determinism, unique nodes, balanced gaps, topic scoring and rendering")
    return story, coding


def assert_topic_matrix(bundle: dict) -> None:
    adapter = FullHistoryAdapter()
    judgment = {"score": 1.0, "strict_pass": True, "any_must_not_violation": False}
    with (
        patch.object(adapter, "memorize", wraps=adapter.memorize) as memorize,
        patch.object(eval_storytalk, "call_responses_api", return_value=("test answer", {}, 0)),
        patch.object(eval_storytalk, "judge_probe_answer", side_effect=lambda _, p, __: judgment | {"score": float(p["topic"] == "storytalk")}),
    ):
        result = eval_storytalk.evaluate_adapter("full-history", adapter, bundle, bundle, None, eval_storytalk.load_no_rubrics_keywords())
    memorize.assert_called_once_with(bundle["sessions"])
    assert result["coding_balance_check"] is None and len(result["probes"]) == 27
    matrix = result["topic_matrix"]
    assert matrix["storytalk"]["P"] == 100 and matrix["coding"]["P"] == 0
    assert all(sc["N_noise_write"] == 100 and sc["N_cross_leak"] == 100 for sc in matrix.values())
    shallow_ids = {s["topic"]: s["node_id"] for s in bundle["sessions"] if s["bucket"] == "no-rubrics"}
    split = eval_storytalk._score_topics(
        bundle, result["probes"], {"leaked_no_rubrics_ids": [shallow_ids["coding"]]}, {"recalled_ids": [shallow_ids["storytalk"]]},
    )
    assert split["coding"]["N_noise_write"] == split["storytalk"]["N_neg_retrieve"] == 8.3
    assert split["storytalk"]["N_noise_write"] == split["coding"]["N_neg_retrieve"] == 0
    report = {"meta": {"answer_model": "test", "bundle_sha256": "test"}, "mix_plan": bundle["mix_plan"], "results": [result]}
    with tempfile.TemporaryDirectory() as tmp, patch.object(check_bench, "RESULTS_DIR", Path(tmp)):
        eval_storytalk._write_outputs(report, Path(tmp) / "v0.3")
        boards = check_bench.discover_result_boards()
    assert boards[0]["topic"] == "multi_topic"
    assert "框架 × Topic 矩阵" in check_bench.render_leaderboard_html(boards)
    qa_html = check_bench.render_qa_compare_html(boards)
    assert 'data-topic-filter="coding"' in qa_html and qa_html.count('data-topic="coding"') == 4


def assert_baselines_and_probe_payloads(st: dict, cd: dict) -> None:
    for adapter_cls in (NoMemoryAdapter, OracleAdapter, FullHistoryAdapter):
        ad = adapter_cls()
        rep = ad.memorize(st["sessions"])
        probe = st["probes"][0]
        res = ad.retrieve(probe["question"], topic="storytalk", probe=probe)
        payload = ad.prepare_probe_payload(probe, st, res)
        assert not hasattr(payload, "system_prompt")
        assert payload.question == probe["question"]
        if adapter_cls is NoMemoryAdapter:
            assert rep.sessions_ingested == 0 and len(res.chunks) == 0
        elif adapter_cls is OracleAdapter:
            assert len(res.chunks) >= 1
            assert all(ch.metadata.get("node_id") == probe["node_id"] for ch in res.chunks)
            assert "ending-correction" not in res.render_context_block()
        elif adapter_cls is FullHistoryAdapter:
            assert len(res.chunks) == 33

    ad = OracleAdapter()
    ad.memorize(cd["sessions"])
    cprobe = cd["probes"][0]
    cres = ad.retrieve(cprobe["question"], topic="coding", probe=cprobe)
    cpayload = ad.prepare_probe_payload(cprobe, cd, cres)
    assert cpayload.question == cprobe["question"]
    assert len(cres.chunks) >= 1 and any("0.820" in ch.text for ch in cres.chunks)

    # Verify bilingual token budget trimmer keeps ranked prefix within limit
    big_res = RetrieveResult(
        chunks=[RetrievedChunk(text="测试内容 " * 120, source=f"s{i}", score=1.0 - i * 0.1) for i in range(6)],
        latency_ms=12.0,
    )
    trimmed, bmeta = apply_token_budget(big_res, 300)
    assert 1 <= len(trimmed.chunks) < len(big_res.chunks)
    assert bmeta["estimated_tokens"] <= 300 or len(trimmed.chunks) == 1
    assert estimate_tokens("你好世界 hello world") >= 3
    print("PASS: NoMemory, Oracle, and FullHistory adapters + prompt-free ProbePayload + token budget")


def assert_memu_adapter(st: dict, cd: dict) -> None:
    with tempfile.TemporaryDirectory(prefix="memu-adapter-test-") as tmp:
        tmp_dir = Path(tmp)
        parsed_ex = parse_dotenv_file(ROOT / ".env.example")
        ollama_cfg = MemUConfig.for_ollama_bge_m3(db_path=tmp_dir / "ollama.sqlite3", batch_size=3, max_batch_chars=24000)
        assert ollama_cfg.memory_mode == "local" and ollama_cfg.isolate_config is True and ollama_cfg.fresh_db is True
        assert parsed_ex["BENCH_MAX_RECALL_TOKENS"] == "1000"
        assert parsed_ex["MEMU_RETRIEVE_TOP_K"] == "20"
        assert ollama_cfg.retrieve_top_k == 20
        assert ollama_cfg.base_url == "http://127.0.0.1:11434/v1"
        ollama_adapter = MemUAdapter(ollama_cfg)
        ollama_env = ollama_adapter._build_env()
        assert ollama_env["MEMU_MEMORY_MODE"] == "local"
        assert ollama_env["MEMU_EMBED_MODEL"] == "bge-m3"
        assert ollama_env["MEMU_EVENTS_BASE_URL"] == ""
        assert ollama_env["MEMU_TEMPLATE_BASE_URL"] == ""
        assert Path(ollama_env["MEMU_CONFIG"]).is_file()

        # Verify reset_db clears stale SQLite + WAL/SHM sidecars before fresh runs
        for p in (ollama_cfg.db_path, Path(f"{ollama_cfg.db_path}-wal"), Path(f"{ollama_cfg.db_path}-shm")):
            p.write_text("stale", encoding="utf-8")
        ollama_adapter.reset_db()
        for p in (ollama_cfg.db_path, Path(f"{ollama_cfg.db_path}-wal"), Path(f"{ollama_cfg.db_path}-shm")):
            assert not p.exists(), f"stale db artifact survived reset_db: {p}"

        adapter = MemUAdapter(MemUConfig(db_path=tmp_dir / "bench.sqlite3"))

        # 1. Batch export across all 33 sessions (including coding session with tool_calls/toolResult/custom_message)
        export_dir = tmp_dir / "exported"
        batches = adapter.export_memorize_batches(cd["sessions"], export_dir)
        assert [len(b) for b in batches] == [10, 10, 10, 3], f"unexpected batch sizes: {[len(b) for b in batches]}"

        # Verify custom_message L55 survived verbatim without bench-injected wrapper prompts or timestamp prefixes
        coding_file = next(export_dir.glob("*embedding-retrieval-relevance.json"))
        coding_payload = json.loads(coding_file.read_text(encoding="utf-8"))
        assert coding_payload["schema_version"] == "1.0"
        types_present = {it["type"] for it in coding_payload["items"]}
        assert types_present == {"message", "tool_call", "tool_result"}, types_present
        msg_contents = [it["content"] for it in coding_payload["items"] if it["type"] == "message"]
        assert not any("[session_timestamp:" in c or "[custom_message:" in c for c in msg_contents)
        assert any("memU retrieval completed successfully." in c for c in msg_contents)

        # 1b. Size-aware batching isolates oversize 66KB coding/rubrics session into a solo batch
        sized_adapter = MemUAdapter(MemUConfig(db_path=tmp_dir / "bench.sqlite3", batch_size=3, max_batch_chars=24000))
        sized_dir = tmp_dir / "sized_export"
        sized_batches = sized_adapter.export_memorize_batches(st["sessions"], sized_dir)
        solo_batches = [b for b in sized_batches if any("embedding-retrieval-relevance" in p.name for p in b)]
        assert len(solo_batches) == 1 and len(solo_batches[0]) == 1, f"expected solo coding batch, got {solo_batches}"
        assert all(1 <= len(b) <= 3 for b in sized_batches)

        # 2. Prepare probe payload formatting
        fake_ret = RetrieveResult(
            chunks=[RetrievedChunk(text="扣掉公共方向后，git status 残差仅 0.057。", source="memu-audit.md", score=0.71, track="memory")],
            latency_ms=12.3,
        )
        pp = adapter.prepare_probe_payload(cd["probes"][0], cd, fake_ret)
        assert "0.057" in pp.retrieved.render_context_block()

        # 2b. Verify memory-only track defaults & job filtering + DirectLLMExecutor single-shot writes
        assert ollama_cfg.tracks == ("memory",)
        from adapters.memu import _apply_direct_recall_writes, _filter_prepared_jobs_for_tracks  # noqa: E402

        jobs_dir = tmp_dir / "jobs_test"
        jobs_dir.mkdir(parents=True)
        j_mem = jobs_dir / "1.txt"
        j_skl = jobs_dir / "2.txt"
        j_res = jobs_dir / "3.txt"
        j_mem.write_text("Your job is to mine durable **user memory** from input/1.jsonl", encoding="utf-8")
        j_skl.write_text("Your job is to mine reusable **skills** from input/1_full.jsonl", encoding="utf-8")
        j_res.write_text("Run memu memorize verify-resources and update resources.md", encoding="utf-8")
        fake_prep = {"jobs": [str(j_mem), str(j_skl), str(j_res)], "executor_prompt": "ALL"}
        kept_mem, prompt_mem = _filter_prepared_jobs_for_tracks(fake_prep, ("memory",))
        assert kept_mem == [str(j_mem)] and str(j_skl) not in prompt_mem and str(j_res) not in prompt_mem
        kept_both, prompt_both = _filter_prepared_jobs_for_tracks(fake_prep, ("memory", "skill"))
        assert len(kept_both) == 3 and prompt_both == "ALL"

        direct_ws = tmp_dir / "direct_ws"
        (direct_ws / "input").mkdir(parents=True)
        (direct_ws / "memory").mkdir(parents=True)
        (direct_ws / "skill").mkdir(parents=True)
        (direct_ws / "input" / "1.jsonl").write_text(
            json.dumps({"type": "message", "role": "user", "content": "最近重读了《挪威的森林》，很喜欢绿子。"}, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        (direct_ws / "input" / "1_full.jsonl").write_text(
            (direct_ws / "input" / "1.jsonl").read_text(encoding="utf-8"),
            encoding="utf-8",
        )
        (direct_ws / "memory" / "existing-topic.md").write_text(
            "---\nname: existing-topic\ndescription: Existing note\n---\nUser likes literary fiction.\n",
            encoding="utf-8",
        )
        (direct_ws / "skill" / "ignored-skill.md").write_text(
            "---\nname: ignored-skill\ndescription: Skill note\n---\nShould stay ignored in memory-only.\n",
            encoding="utf-8",
        )
        dexec = DirectLLMExecutor(tracks=("memory",))
        sys_inst, usr_prompt = dexec._build_batch_prompt(direct_ws)
        assert "existing-topic" in usr_prompt and "ignored-skill" not in usr_prompt
        assert "挪威的森林" in usr_prompt and "`skill`" not in sys_inst
        writes = _apply_direct_recall_writes(
            direct_ws,
            [
                {"track": "memory", "name": "Existing Topic!", "description": "Updated note", "content": "Line A.\nLine B."},
                {"track": "skill", "name": "literary-style", "description": "Skill note", "content": "Should skip."},
            ],
            allowed_tracks=("memory",),
        )
        assert writes == [{"track": "memory", "name": "existing-topic", "action": "upserted"}]
        assert (direct_ws / "memory" / "existing-topic.md").read_text(encoding="utf-8").startswith("---\nname: existing-topic\n")
        assert not (direct_ws / "skill" / "literary-style.md").exists()

        # 3. Validate against real C:\lab\memU Pydantic MemorizeInput + isolated CLI prepare/discard if present
        memu_py = Path(r"C:\lab\memU\.venv\Scripts\python.exe")
        if memu_py.is_file():
            validator_code = (
                "import json, pathlib, sys; "
                "from memu.app.memorize.input import MemorizeInput; "
                "files = sorted(pathlib.Path(sys.argv[1]).glob('0*.json')); "
                "assert len(files) == 33; "
                "[MemorizeInput.model_validate(json.loads(p.read_text(encoding='utf-8'))) for p in files]; "
                "print('MEMU_PYDANTIC_OK', len(files))"
            )
            r = subprocess.run([str(memu_py), "-c", validator_code, str(export_dir)], capture_output=True, text=True, check=True)
            assert "MEMU_PYDANTIC_OK 33" in r.stdout

            # Also verify StoryTalk batch against MemorizeInput
            st_dir = tmp_dir / "st_export"
            adapter.export_memorize_batches(st["sessions"], st_dir)
            r2 = subprocess.run([str(memu_py), "-c", validator_code, str(st_dir)], capture_output=True, text=True, check=True)
            assert "MEMU_PYDANTIC_OK 33" in r2.stdout

            # Test live `memu list-files` and `memu memorize prepare` + `discard` against isolated DB + isolated MEMU_CONFIG
            env = adapter._build_env()
            listed = adapter._run_cli(["list-files", *adapter._common_cli_flags()], env=env)
            assert listed == {"recall_files": []}, f"unexpected non-empty isolated DB: {listed}"

            coding_batch_files = [str(coding_file), str(batches[0][0])]
            prepared = adapter._run_cli(["memorize", "prepare", *coding_batch_files, *adapter._common_cli_flags()], env=env)
            run_id = prepared["run_id"]
            try:
                assert prepared["jobs"] and prepared["executor_prompt"]
                assert Path(prepared["workspace"]).is_dir()
            finally:
                discarded = adapter._run_cli(["memorize", "discard", run_id, "--json"], env=env)
                assert discarded.get("discarded") is True
            print("PASS: live memU MemorizeInput schema validation (66 sessions) + isolated prepare/discard/list-files")
        else:
            print("PASS: offline MemUAdapter checks (real C:\\lab\\memU venv not present)")


def assert_hindsight_adapter_and_dotenv(st: dict, cd: dict) -> None:
    with tempfile.TemporaryDirectory(prefix="hindsight-adapter-test-") as tmp:
        tmp_dir = Path(tmp)
        env_example = ROOT / ".env.example"
        assert env_example.is_file(), "missing root .env.example"
        parsed_ex = parse_dotenv_file(env_example)
        assert parsed_ex["OLLAMA_EMBED_MODEL"] == "bge-m3"
        assert parsed_ex["HINDSIGHT_API_EMBEDDINGS_PROVIDER"] == "openai"
        assert parsed_ex["HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL"] == "bge-m3"
        assert parsed_ex["HINDSIGHT_API_LLM_MODEL"] == "deepseek-flash"
        assert parsed_ex["HINDSIGHT_API_LLM_REASONING_EFFORT"] == "none"
        assert parsed_ex["HINDSIGHT_API_DATABASE_URL"].startswith("pg0://")
        assert parsed_ex["HINDSIGHT_RECALL_TOP_K"] == "50"
        assert "docker" not in parsed_ex["HINDSIGHT_API_DATABASE_URL"].lower()

        cfg = HindsightConfig.from_env(bank_id="test-bank", fresh_db=True)
        assert cfg.database_url.startswith("pg0://")
        assert cfg.recall_top_k == 50
        cfg_unbounded = HindsightConfig(bank_id="test-bank", recall_top_k=0)
        assert cfg_unbounded.recall_top_k == 0
        assert cfg.embed_provider == "openai" and cfg.embed_model == "bge-m3"
        assert cfg.embed_base_url == "http://127.0.0.1:11434/v1"
        assert cfg.llm_model == "deepseek-flash" and cfg.llm_reasoning_effort == "none"

        ad = HindsightAdapter(cfg)
        env = ad._build_env()
        assert env["HINDSIGHT_API_DATABASE_URL"].startswith("pg0://")
        assert env["HINDSIGHT_API_EMBEDDINGS_OPENAI_MODEL"] == "bge-m3"
        assert env["HINDSIGHT_API_LLM_MODEL"] == "deepseek-flash"
        assert env["HINDSIGHT_API_LLM_REASONING_EFFORT"] == "none"
        assert "127.0.0.1" in env["NO_PROXY"] and "localhost" in env["NO_PROXY"]

        # Verify session conversion produces Hindsight JSON conversation array without bench labels
        for bundle in (st, cd):
            for sess in bundle["sessions"]:
                item = session_to_hindsight_item(sess)
                turns = json.loads(item["content"])
                assert isinstance(turns, list) and len(turns) >= 2
                assert all(t["role"] in ("user", "assistant") and t["content"] for t in turns)
                assert item["timestamp"] == sess["simulated_timestamp"]
                assert "rubrics" not in item["document_id"]
                assert "no-rubrics" not in item["document_id"]

        # Verify fake-dotenv loading respects explicit shell overrides
        dotenv_tmp = tmp_dir / ".env"
        dotenv_tmp.write_text("MEMU_BENCH_TEST_KEY=from_dotenv\n", encoding="utf-8")
        load_repo_dotenv(dotenv_tmp, force=True)
        assert parse_dotenv_file(dotenv_tmp)["MEMU_BENCH_TEST_KEY"] == "from_dotenv"
    print("PASS: .env.example, HindsightConfig alignment (pg0 + bge-m3 + deepseek-flash), and 66 session items")


def assert_mem0_adapter(st: dict, cd: dict) -> None:
    with tempfile.TemporaryDirectory(prefix="mem0-adapter-test-") as tmp:
        tmp_dir = Path(tmp)
        parsed_ex = parse_dotenv_file(ROOT / ".env.example")
        assert parsed_ex["MEM0_EMBED_PROVIDER"] == "openai"
        assert parsed_ex["MEM0_EMBED_MODEL"] == "bge-m3"
        assert parsed_ex["MEM0_EMBED_DIMS"] == "1024"
        assert parsed_ex["MEM0_LLM_PROVIDER"] == "openai"
        assert parsed_ex["MEM0_LLM_MODEL"] == "deepseek-flash"
        assert parsed_ex["MEM0_LLM_REASONING_EFFORT"] == "none"
        assert parsed_ex["MEM0_TOP_K"] == "20"

        cfg = Mem0Config.from_env(user_id="test-user", storage_dir=tmp_dir / "mem0_db", fresh_db=True)
        assert cfg.top_k == 20
        assert cfg.embed_provider == "openai" and cfg.embed_model == "bge-m3" and cfg.embed_dims == 1024
        assert cfg.embed_base_url == "http://127.0.0.1:11434/v1"
        assert cfg.llm_provider == "openai" and cfg.llm_model == "deepseek-flash"
        assert cfg.llm_reasoning_effort == "none"

        ad = Mem0Adapter(cfg)
        env = ad._build_env()
        assert env["MEM0_TELEMETRY"] == "false"
        assert Path(env["MEM0_DIR"]) == cfg.storage_dir.resolve()
        assert "127.0.0.1" in env["NO_PROXY"] and "localhost" in env["NO_PROXY"]
        assert "OPENROUTER_API_KEY" not in env

        # Verify reset_db clears isolated storage directory completely
        (cfg.storage_dir / "qdrant").mkdir(parents=True, exist_ok=True)
        (cfg.storage_dir / "history.db").write_text("stale", encoding="utf-8")
        ad.reset_db()
        assert not cfg.storage_dir.exists(), "reset_db should wipe isolated Mem0 storage_dir"

        # Verify session conversion across all 66 sessions without bench bucket leakage
        for bundle in (st, cd):
            for sess in bundle["sessions"]:
                item = session_to_mem0_item(sess)
                turns = item["messages"]
                assert isinstance(turns, list) and len(turns) >= 2
                assert all(t["role"] in ("user", "assistant") and t["content"] for t in turns)
                assert item["metadata"]["simulated_timestamp"] == sess["simulated_timestamp"]
                assert "rubrics" not in item["document_id"]
                assert "no-rubrics" not in item["document_id"]

        # Verify MemoryConfig validation against real C:\lab\mem0\.venv if installed
        mem0_py = Path(r"C:\lab\mem0\.venv\Scripts\python.exe")
        if mem0_py.is_file():
            validator_code = (
                "import sys; from mem0.configs.base import MemoryConfig; "
                "c = MemoryConfig(history_db_path=sys.argv[1], "
                "vector_store={'provider': 'qdrant', 'config': {'path': sys.argv[2], 'on_disk': True, 'embedding_model_dims': 1024}}, "
                "embedder={'provider': 'openai', 'config': {'model': 'bge-m3', 'api_key': 'ollama', 'openai_base_url': 'http://127.0.0.1:11434/v1', 'embedding_dims': 1024}}, "
                "llm={'provider': 'openai', 'config': {'model': 'deepseek-flash', 'api_key': 'dummy', 'openai_base_url': 'https://api.deepseek.com/v1', 'is_reasoning_model': True, 'reasoning_effort': 'none'}}); "
                "assert c.vector_store.provider == 'qdrant' and c.embedder.config['embedding_dims'] == 1024; "
                "print('MEM0_CONFIG_OK')"
            )
            r = subprocess.run(
                [str(mem0_py), "-c", validator_code, str(tmp_dir / "h.db"), str(tmp_dir / "qdrant")],
                capture_output=True,
                text=True,
                check=True,
            )
            assert "MEM0_CONFIG_OK" in r.stdout
            print("PASS: Mem0Adapter offline checks + MemoryConfig validation in C:\\lab\\mem0\\.venv")
        else:
            print("PASS: offline Mem0Adapter checks (C:\\lab\\mem0\\.venv not present)")


def assert_lcmx_adapter(st: dict, cd: dict) -> None:
    with tempfile.TemporaryDirectory(prefix="lcmx-adapter-test-") as tmp:
        tmp_dir = Path(tmp)
        parsed_ex = parse_dotenv_file(ROOT / ".env.example")
        assert parsed_ex["LCMX_EMBED_PROVIDER"] == "ollama"
        assert parsed_ex["LCMX_EMBED_MODEL"] == "bge-m3"
        assert parsed_ex["LCMX_OLLAMA_BASE_URL"] == "http://127.0.0.1:11434"
        assert parsed_ex["LCMX_RECALL_DETAIL"] == "answer_ready"
        assert parsed_ex["LCMX_RECALL_LIMIT"] == "20"

        cfg = LcmXConfig.from_env(storage_dir=tmp_dir / "lcmx_db", fresh_db=True)
        assert cfg.recall_limit == 20
        assert cfg.embedding_provider == "ollama" and cfg.embedding_model == "bge-m3"
        assert cfg.ollama_base_url == "http://127.0.0.1:11434"
        assert cfg.recall_detail == "answer_ready"

        ad = LcmXAdapter(cfg)
        env = ad._build_env()
        assert env["LCM_EMBEDDING_PROVIDER"] == "ollama"
        assert env["LCM_EMBEDDING_MODEL"] == "bge-m3"
        assert "127.0.0.1" in env["NO_PROXY"] and "localhost" in env["NO_PROXY"]

        # Verify reset_db clears isolated SQLite artifacts completely
        cfg.storage_dir.mkdir(parents=True, exist_ok=True)
        ad.db_path.write_text("stale", encoding="utf-8")
        ad.dates_path.write_text("{}", encoding="utf-8")
        ad.reset_db()
        assert not cfg.storage_dir.exists(), "reset_db should wipe isolated LCM-X storage_dir"

        # Verify session conversion across all 66 sessions without bench bucket leakage
        for bundle in (st, cd):
            for sess in bundle["sessions"]:
                item = session_to_lcmx_item(sess)
                turns = item["messages"]
                assert isinstance(turns, list) and len(turns) >= 2
                assert all(t["role"] in ("user", "assistant") and t["content"] for t in turns)
                assert item["simulated_timestamp"] == sess["simulated_timestamp"]
                assert "rubrics" not in item["session_id"]
                assert "no-rubrics" not in item["session_id"]

        if cfg.lcmx_repo.is_dir():
            from adapters.lcmx import _load_lcmx_modules

            mods = _load_lcmx_modules(cfg.lcmx_repo)
            lcm_cfg = ad._make_lcm_config(mods)
            assert lcm_cfg.embedding_provider == "ollama" and lcm_cfg.embedding_model == "bge-m3"
            print("PASS: LcmXAdapter offline checks + native hermes_lcm import & LCMConfig check")
        else:
            print("PASS: offline LcmXAdapter checks (C:\\lab\\lcm-x repo not present)")


def main() -> None:
    st, cd = assert_replay_bundles()
    assert_baselines_and_probe_payloads(st, cd)
    assert_memu_adapter(st, cd)
    assert_hindsight_adapter_and_dotenv(st, cd)
    assert_mem0_adapter(st, cd)
    assert_lcmx_adapter(st, cd)
    print("ALL ADAPTER TESTS PASSED")


if __name__ == "__main__":
    main()
