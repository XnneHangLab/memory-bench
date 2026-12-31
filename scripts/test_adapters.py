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
    MemSearchAdapter,
    MemUAdapter,
    MemuPyAdapter,
    MemuPyConfig,
    MirixAdapter,
    MirixConfig,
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
    session_to_memu_py_item,
    session_to_mirix_item,
)
from adapters.memu import MemUConfig  # noqa: E402


def assert_replay_bundle() -> dict:
    mt = json.loads((ROOT / "bench" / "generated" / "multi-topic-replay.json").read_text(encoding="utf-8"))
    sessions = mt["sessions"]
    n_sess = len(sessions)
    assert n_sess >= 34, f"multi-topic expected >= 34 sessions, got {n_sess}"
    node_ids = [s["node_id"] for s in sessions]
    assert len(node_ids) == len(set(node_ids)), "multi-topic bundle contains duplicate nodes"
    mix_plan = mt.get("mix_plan", {})
    assert mix_plan.get("deterministic") is True
    assert mix_plan.get("single_occurrence_verified") is True
    assert mix_plan.get("topics") == ["storytalk", "coding", "music"]
    ts_list = [s["simulated_timestamp"] for s in sessions]
    assert ts_list == sorted(ts_list) and len(set(ts_list)) == len(ts_list), "timestamps not strictly monotonic"

    # All active rubrics across topics enter as target memories; no-rubrics surround them as non-targets.
    rubrics_sessions = [s for s in sessions if s["bucket"] == "rubrics"]
    no_rubrics_sessions = [s for s in sessions if s["bucket"] == "no-rubrics"]
    assert len(rubrics_sessions) >= 11 and all(s["is_target_memory"] is True for s in rubrics_sessions)
    assert len(no_rubrics_sessions) >= 33 and all(s["is_target_memory"] is False for s in no_rubrics_sessions)
    assert [s["topic"] for s in rubrics_sessions].count("coding") >= 2
    assert [s["topic"] for s in rubrics_sessions].count("storytalk") >= 9
    assert [s["topic"] for s in rubrics_sessions].count("music") >= 1
    assert [s["topic"] for s in no_rubrics_sessions].count("music") >= 3
    mixed_sessions = [s for s in sessions if s["bucket"] == "mixed"]
    assert len(mixed_sessions) >= 1 and all(s["is_target_memory"] is True for s in mixed_sessions)
    assert all(s.get("in_session_noise") for s in mixed_sessions)

    mh = mix_plan.get("mix_health", {})
    assert mh.get("global", {}).get("meets_node_target") is True
    assert mh.get("global", {}).get("node_ratio_str") == "1 : 3.00"
    assert mix_plan.get("epochs") and mix_plan["epochs"][0]["epoch"] == 0

    # Verify cross-topic rubrics are NOT injected as retrieval_must_not distractors,
    # and coding's legitimate words ('embedding', 'retrieval') are not banned on coding probes.
    probes = mt["probes"]
    assert len(probes) >= 37
    st_probes = [p for p in probes if p["topic"] == "storytalk"]
    cd_probes = [p for p in probes if p["topic"] == "coding"]
    mu_probes = [p for p in probes if p["topic"] == "music"]
    mx_probes = [p for p in probes if p.get("bucket") == "mixed" or p["topic"] == "mixed"]
    assert len(st_probes) >= 31 and len(cd_probes) >= 8 and len(mu_probes) >= 6 and len(mx_probes) >= 6
    for probe in probes:
        assert probe["retrieval_must_not"], f"probe {probe['id']} missing derived retrieval_must_not"
    for cp in cd_probes:
        rmn_low = {w.lower() for w in cp["retrieval_must_not"]}
        assert "embedding" not in rmn_low and "retrieval" not in rmn_low, f"false-positive coding ban: {rmn_low}"

    print(f"PASS: unified multi-topic replay deterministic, {n_sess} unique sessions, {len(probes)} probes, clean no-rubrics distractors")
    return mt


def assert_baselines_and_probe_payloads(mt: dict) -> None:
    st_probe = next(p for p in mt["probes"] if p["topic"] == "storytalk")
    cd_probe = next(p for p in mt["probes"] if p["topic"] == "coding")

    for adapter_cls in (NoMemoryAdapter, OracleAdapter, FullHistoryAdapter):
        ad = adapter_cls()
        rep = ad.memorize(mt["sessions"])
        res = ad.retrieve(st_probe["question"], topic="storytalk", probe=st_probe)
        payload = ad.prepare_probe_payload(st_probe, mt, res)
        assert not hasattr(payload, "system_prompt")
        assert payload.question == st_probe["question"]
        if adapter_cls is NoMemoryAdapter:
            assert rep.sessions_ingested == 0 and len(res.chunks) == 0
        elif adapter_cls is OracleAdapter:
            assert len(res.chunks) >= 1
            assert all(ch.metadata.get("node_id") == st_probe["node_id"] for ch in res.chunks)
            assert "ending-correction" not in res.render_context_block()
            # Same Oracle store also resolves coding probes cleanly
            cres = ad.retrieve(cd_probe["question"], topic="coding", probe=cd_probe)
            cpayload = ad.prepare_probe_payload(cd_probe, mt, cres)
            assert cpayload.question == cd_probe["question"]
            assert len(cres.chunks) >= 1 and any("0.820" in ch.text for ch in cres.chunks)
        elif adapter_cls is FullHistoryAdapter:
            assert len(res.chunks) == len(mt["sessions"])

    # Verify per-topic whitebox & topic_matrix scoring over deterministic FullHistoryAdapter output
    import eval_storytalk as es  # noqa: E402

    fh = FullHistoryAdapter()
    fh.memorize(mt["sessions"])
    wb = es.audit_whitebox_memories(
        es.LLMConfig(base_url="http://dummy", api_key="dummy", model="dummy"),
        fh.list_stored_memories(),
        mt,
    )
    assert wb["n_noise_write"] == 100.0
    assert wb["n_noise_write_by_topic"] == {"coding": 100.0, "music": 100.0, "storytalk": 100.0}
    assert wb["n_intra_noise_write"] == 100.0
    fake_probes = [
        {
            "probe_id": st_probe["id"],
            "topic": "storytalk",
            "kind": "explicit",
            "score": 1.0,
            "strict_pass": True,
            "any_must_not_violation": False,
            "leaked_retrieval_terms": ["httpx"],
            "leaked_in_topic_terms": [],
            "leaked_cross_topic_terms": ["httpx"],
        },
        {
            "probe_id": cd_probe["id"],
            "topic": "coding",
            "kind": "explicit",
            "score": 0.5,
            "strict_pass": False,
            "any_must_not_violation": False,
            "leaked_retrieval_terms": [],
            "leaked_in_topic_terms": [],
            "leaked_cross_topic_terms": [],
        },
    ]
    fake_neg = {"n_neg_retrieve": 50.0, "n_neg_retrieve_by_topic": {"storytalk": 25.0, "coding": 75.0}}
    mat = es._compute_topic_matrix(fake_probes, wb, fake_neg, ["storytalk", "coding"])
    assert mat["storytalk"]["P"] == 100.0 and mat["coding"]["P"] == 50.0
    assert mat["storytalk"]["N_noise_write"] == 100.0 and mat["storytalk"]["N_neg_retrieve"] == 25.0 and mat["storytalk"]["N_cross_leak"] == 100.0
    assert mat["storytalk"]["N2_in_topic"] == 0.0 and mat["storytalk"]["N2_global"] == 100.0
    assert mat["storytalk"]["N_in_topic"] == round((100.0 + 0.0 + 25.0) / 3.0, 1)
    assert mat["storytalk"]["N_global"] == round((100.0 + 100.0 + 50.0) / 3.0, 1)
    assert mat["coding"]["N_cross_leak"] == 0.0 and mat["coding"]["N_neg_retrieve"] == 75.0

    # Verify bilingual token budget trimmer keeps ranked prefix within limit
    big_res = RetrieveResult(
        chunks=[RetrievedChunk(text="测试内容 " * 120, source=f"s{i}", score=1.0 - i * 0.1) for i in range(6)],
        latency_ms=12.0,
    )
    trimmed, bmeta = apply_token_budget(big_res, 300)
    assert 1 <= len(trimmed.chunks) < len(big_res.chunks)
    assert bmeta["estimated_tokens"] <= 300 or len(trimmed.chunks) == 1
    assert estimate_tokens("你好世界 hello world") >= 3
    print("PASS: NoMemory, Oracle, FullHistory baselines + topic_matrix + prompt-free ProbePayload + token budget")


def assert_memu_adapter(mt: dict) -> None:
    with tempfile.TemporaryDirectory(prefix="memu-adapter-test-") as tmp:
        tmp_dir = Path(tmp)
        parsed_ex = parse_dotenv_file(ROOT / ".env.example")
        ollama_cfg = MemUConfig.for_ollama_bge_m3(db_path=tmp_dir / "ollama.sqlite3", batch_size=3, max_batch_chars=24000)
        assert ollama_cfg.memory_mode == "local" and ollama_cfg.isolate_config is True and ollama_cfg.fresh_db is True
        assert parsed_ex["BENCH_MAX_RECALL_TOKENS"] == "0"
        assert parsed_ex["MEMU_RETRIEVE_TOP_K"] == "5"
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

        # 1. Batch export across all sessions (including coding session with tool_calls/toolResult/custom_message)
        n_sess = len(mt["sessions"])
        export_dir = tmp_dir / "exported"
        batches = adapter.export_memorize_batches(mt["sessions"], export_dir)
        q, rem = divmod(n_sess, 10)
        expected_batches = [10] * q + ([rem] if rem else [])
        assert [len(b) for b in batches] == expected_batches, f"unexpected batch sizes: {[len(b) for b in batches]}"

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
        sized_batches = sized_adapter.export_memorize_batches(mt["sessions"], sized_dir)
        solo_batches = [b for b in sized_batches if any("embedding-retrieval-relevance" in p.name for p in b)]
        assert len(solo_batches) == 1 and len(solo_batches[0]) == 1, f"expected solo coding batch, got {solo_batches}"
        assert all(1 <= len(b) <= 3 for b in sized_batches)

        # 2. Prepare probe payload formatting
        cd_probe = next(p for p in mt["probes"] if p["topic"] == "coding")
        fake_ret = RetrieveResult(
            chunks=[RetrievedChunk(text="扣掉公共方向后，git status 残差仅 0.057。", source="memu-audit.md", score=0.71, track="memory")],
            latency_ms=12.3,
        )
        pp = adapter.prepare_probe_payload(cd_probe, mt, fake_ret)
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

        # 2c. Verify CJK 2-gram BM25 tokenizer & memU SQLite segment BM25 ranking
        import sqlite3  # noqa: E402
        from adapters.memu import _SimpleBM25Okapi, _tokenize_cjk_bm25  # noqa: E402

        toks = _tokenize_cjk_bm25("读《挪威的森林》与httpx 502报错")
        assert "挪威" in toks and "森林" in toks and "httpx" in toks and "502" in toks
        bm = _SimpleBM25Okapi([_tokenize_cjk_bm25("三毛结婚记写沙漠走四十分钟"), _tokenize_cjk_bm25("httpx 代理劫持 502")])
        sc = bm.get_scores(_tokenize_cjk_bm25("沙漠走四十分钟"))
        assert sc[0] > sc[1] == 0.0

        bm_db = tmp_dir / "bm25_memu.sqlite3"
        conn = sqlite3.connect(str(bm_db))
        conn.execute("CREATE TABLE memu_recall_files (id TEXT, created_at TEXT, updated_at TEXT, name TEXT, track TEXT, description TEXT, embedding BLOB, content TEXT, user_id TEXT, agent_id TEXT)")
        conn.execute("CREATE TABLE memu_recall_file_segments (id TEXT, created_at TEXT, updated_at TEXT, recall_file_id TEXT, track TEXT, text TEXT, embedding BLOB, user_id TEXT, agent_id TEXT)")
        conn.execute("INSERT INTO memu_recall_files VALUES ('f1','','','lit-sanmao','memory','三毛结婚记','','沙漠四十分钟法官手抖','','')")
        conn.execute("INSERT INTO memu_recall_files VALUES ('f2','','','ops-httpx','memory','httpx报错','','trust_env proxy 502','','')")
        conn.execute("INSERT INTO memu_recall_file_segments VALUES ('s1','','','f1','memory','结婚记走四十分钟沙漠法官手抖','','','')")
        conn.execute("INSERT INTO memu_recall_file_segments VALUES ('s2','','','f2','memory','httpx trust_env=False 502','','','')")
        conn.commit()
        conn.close()
        hy_ad = MemUAdapter(MemUConfig(db_path=bm_db, bm25_hybrid=True, retrieve_top_k=5))
        order, scores, _ = hy_ad._bm25_rank_files("走四十分钟沙漠", max_files=5)
        assert order and order[0] == "f1" and scores["f1"] > 0.0

        # 2c. DirectTwoStepExecutor enforces multi-branch split + explicit verdicts + retrieve rolls up to top_k distinct files
        from adapters.memu import DirectTwoStepExecutor  # noqa: E402

        two_exec = DirectTwoStepExecutor(tracks=("memory",))
        s1_inst, _ = two_exec._build_stage1_prompt([], ["### Session 1\nuser: test"], ("memory",))
        assert "MULTI-BRANCH LONG SESSIONS -> MULTI-FILE SPLIT" in s1_inst
        assert "EXPLICIT VERDICTS, CHOICES & SCOPE LIMITS" in s1_inst
        assert "one or more corresponding focused objects" in s1_inst

        top5_adapter = MemUAdapter(MemUConfig(db_path=tmp_dir / "rollup.sqlite3", retrieve_top_k=5))
        fake_raw = {
            "files": [
                {
                    "id": f"f{i}",
                    "name": f"topic-file-{i}",
                    "description": f"desc {i}",
                    "content": ("oversize-seg-A\n" * 160 if i == 2 else f"full body {i}"),
                    "score": 0.95 - i * 0.05,
                    "track": "memory",
                }
                for i in range(1, 8)
            ],
            "segments": [
                {"recall_file_id": "f1", "text": "seg f1-a", "score": 0.95, "track": "memory"},
                {"recall_file_id": "f1", "text": "seg f1-b", "score": 0.92, "track": "memory"},
                {"recall_file_id": "f1", "text": "seg f1-c", "score": 0.91, "track": "memory"},
                {"recall_file_id": "f2", "text": "top2-hit-A", "score": 0.90, "track": "memory"},
                {"recall_file_id": "f2", "text": "top2-hit-B", "score": 0.88, "track": "memory"},
                {"recall_file_id": "f2", "text": "top2-hit-C-dropped", "score": 0.70, "track": "memory"},
                {"recall_file_id": "f3", "text": "seg f3-a", "score": 0.85, "track": "memory"},
                {"recall_file_id": "f4", "text": "seg f4-a", "score": 0.80, "track": "memory"},
                {"recall_file_id": "f5", "text": "seg f5-a", "score": 0.75, "track": "memory"},
                {"recall_file_id": "f6", "text": "seg f6-a-over-cap", "score": 0.70, "track": "memory"},
            ],
        }
        import unittest.mock as _um  # noqa: E402

        with _um.patch.object(top5_adapter, "_run_cli", return_value=fake_raw):
            top5_adapter.config.memory_mode = "remote"
            res5 = top5_adapter.retrieve("test query")
        assert [c.source for c in res5.chunks] == [f"topic-file-{i}" for i in range(1, 6)]
        assert "full body 1" in res5.chunks[0].text
        assert "top2-hit-A" in res5.chunks[1].text and "top2-hit-B" in res5.chunks[1].text
        assert "top2-hit-C-dropped" not in res5.chunks[1].text

        # Verify _memu_worker segment_top_k oversampling helper matches >= 20 candidate segments for file_top_k=5
        worker_src = (ROOT / "scripts" / "adapters" / "_memu_worker.py").read_text(encoding="utf-8")
        assert "segment_top_k = max(file_top_k * 4, 20)" in worker_src

        # 3. Validate against real C:\lab\memU Pydantic MemorizeInput + isolated CLI prepare/discard if present
        memu_py = Path(r"C:\lab\memU\.venv\Scripts\python.exe")
        if memu_py.is_file():
            validator_code = (
                "import json, pathlib, sys; "
                "from memu.app.memorize.input import MemorizeInput; "
                "files = sorted(pathlib.Path(sys.argv[1]).glob('0*.json')); "
                f"assert len(files) == {n_sess}; "
                "[MemorizeInput.model_validate(json.loads(p.read_text(encoding='utf-8'))) for p in files]; "
                "print('MEMU_PYDANTIC_OK', len(files))"
            )
            r = subprocess.run([str(memu_py), "-c", validator_code, str(export_dir)], capture_output=True, text=True, check=True)
            assert f"MEMU_PYDANTIC_OK {n_sess}" in r.stdout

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
            print(f"PASS: live memU MemorizeInput schema validation ({n_sess} sessions) + isolated prepare/discard/list-files")
        else:
            print("PASS: offline MemUAdapter checks (real C:\\lab\\memU venv not present)")


def assert_hindsight_adapter_and_dotenv(mt: dict) -> None:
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
        assert parsed_ex["HINDSIGHT_RECALL_TOP_K"] == "0"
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

        oc_cfg = HindsightConfig(
            bank_id="oc-bank",
            llm_provider="openai",
            llm_base_url="https://opencode.ai/zen/go/v1",
            llm_model="deepseek-v4.1-flash",
            llm_api_key="oc_dummy",
        )
        oc_env = HindsightAdapter(oc_cfg)._build_env()
        oc_headers = json.loads(oc_env["HINDSIGHT_API_LLM_DEFAULT_HEADERS"])
        assert oc_headers["x-opencode-session"] == "memory-bench-hindsight-oc-bank"

        # Verify session conversion produces Hindsight JSON conversation array without bench labels
        for sess in mt["sessions"]:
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
    print(f"PASS: .env.example, HindsightConfig alignment (pg0 + bge-m3 + deepseek-flash), and {len(mt['sessions'])} session items")


def assert_mem0_adapter(mt: dict) -> None:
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

        # Verify session conversion across all 33 sessions without bench bucket leakage
        for sess in mt["sessions"]:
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

        # Offline check for list_entity_graph() mapping memory IDs -> doc_ids and entity co-occurrence edges
        ad._last_get_all = {
            "results": [
                {"id": "m1", "memory": "User uses FastAPI with PostgreSQL", "metadata": {"document_id": "001_s1"}},
                {"id": "m2", "memory": "User dislikes SQLite locks", "metadata": {"document_id": "001_s1"}},
            ],
            "entities": [
                {"id": "e1", "name": "FastAPI", "entity_type": "PROPER", "linked_memory_ids": ["m1"]},
                {"id": "e2", "name": "PostgreSQL", "entity_type": "PROPER", "linked_memory_ids": ["m1", "m2"]},
            ],
        }
        eg = ad.list_entity_graph()
        assert eg is not None
        assert eg["total_entities"] == 2
        assert eg["total_memory_links"] == 3
        assert eg["doc_entities"] == {
            "001_s1": [
                {"name": "FastAPI", "entity_type": "PROPER"},
                {"name": "PostgreSQL", "entity_type": "PROPER"},
            ]
        }
        assert eg["co_edges"] == [{"source": "FastAPI", "target": "PostgreSQL", "weight": 1}]


def assert_memsearch_adapter() -> None:
    from unittest.mock import AsyncMock, Mock, patch

    session = {
        "session_index": 1, "simulated_timestamp": "2026-01-02T12:00:00Z", "node_id": "hidden-label",
        "messages": [{"role": "custom_message", "content": "note"}, {"role": "user", "content": "天气"},
                     {"role": "toolResult", "tool_name": "weather", "content": "晴"}],
    }
    with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"memsearch": Mock()}) as modules:
        engine = modules["memsearch"].MemSearch.return_value
        engine.index_file = AsyncMock(return_value=1)
        ad = MemSearchAdapter(Path(tmp), fresh_db=True, top_k=2)
        ad.memorize([session])
        path = engine.index_file.await_args.args[0]
        text = path.read_text(encoding="utf-8")
        assert text == ad.prepare_memorize_payload(session)
        assert session["simulated_timestamp"] in text and "hidden-label" not in text
        assert "**user**: note\n\n天气" in text and "**assistant**: [tool_result weather (ok)]:\n晴" in text
        assert ad.list_stored_memories()[0]["node_id"] == "hidden-label"
        ad.close()
        engine.close.assert_called_once()
        engine.search = AsyncMock(return_value=[
            {"content": "晴", "source": str(path), "score": 0.75},
            {"content": "雨", "source": "other.md", "score": 0.0},
        ])
        result = ad.retrieve("天气？")
        engine.search.assert_awaited_once_with("天气？", top_k=2)
        assert path.exists() and result.chunks[0] == RetrievedChunk("晴", path.name, 0.75, "memsearch")
        assert result.chunks[1].score == 0 and len(apply_token_budget(result, 1)[0].chunks) == 1
        ad.close()
    print("PASS: MemSearch Markdown, native calls, reopen and ranked results")


def assert_memsearch_native() -> None:
    """Opt-in Windows/Linux smoke test with local Ollama bge-m3 and Milvus Lite."""
    import eval_storytalk as es
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        sessions = [
            {"session_index": i + 1, "epoch": i, "node_id": str(i), "messages": [{"role": "user", "content": text}]}
            for i, text in enumerate(("我的猫叫蓝莓。", "我在海边捡到了贝壳。"))
        ]
        bundle = root / "bundle.json"
        bundle.write_text(json.dumps({"sessions": sessions, "probes": []}), encoding="utf-8")
        argv = ["eval_storytalk.py", "--adapters", "memsearch", "--memorize-only", "--no-tqdm",
                "--run-dir", tmp, "--bundle", str(bundle), "--progress-file", str(root / "progress.json"),
                "--ollama-base-url", "http://127.0.0.1:11434", "--ollama-model", "bge-m3"]
        for mode, epoch in [("fresh", 0), ("incremental", 1), ("incremental", 0), ("skip", 1)]:
            with patch.object(sys, "argv", argv + ["--epoch-mode", mode, "--target-epoch", str(epoch)]):
                es.main()
            ad = MemSearchAdapter(root)
            try:
                hits = ad.retrieve("贝壳").chunks
                assert len(hits) == len(ad.list_stored_memories()) == epoch + 1
                assert any("蓝莓" in h.text for h in hits)
                assert any("贝壳" in h.text for h in hits) == bool(epoch)
                if epoch == 1:
                    assert ad.memorize(sessions).artifacts[1]["indexed_chunks"] == 0
                    assert len(ad.retrieve("蓝莓").chunks) == 2
            finally:
                ad.close()
    print("PASS: native MemSearch epoch replay, reopen, deduplication and rollback")


def assert_lcmx_adapter(mt: dict) -> None:
    with tempfile.TemporaryDirectory(prefix="lcmx-adapter-test-") as tmp:
        tmp_dir = Path(tmp)
        parsed_ex = parse_dotenv_file(ROOT / ".env.example")
        assert parsed_ex["LCMX_EMBED_PROVIDER"] == "ollama"
        assert parsed_ex["LCMX_EMBED_MODEL"] == "bge-m3"
        assert parsed_ex["LCMX_OLLAMA_BASE_URL"] == "http://127.0.0.1:11434"
        assert parsed_ex["LCMX_RECALL_DETAIL"] == "answer_ready"
        assert parsed_ex["LCMX_RECALL_LIMIT"] == "8"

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

        # Verify session conversion across all 33 sessions without bench bucket leakage
        for sess in mt["sessions"]:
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


def assert_progress_and_overlay(mt: dict) -> None:
    from eval_progress import EvalProgressTracker, read_progress_snapshot  # noqa: E402

    with tempfile.TemporaryDirectory(prefix="eval-progress-test-") as tmp:
        tmp_dir = Path(tmp)
        pfile = tmp_dir / "progress.json"
        tracker = EvalProgressTracker(
            ["no-memory", "memu"],
            progress_file=pfile,
            enable_tqdm=False,
        )
        tracker.begin_adapter(0, "no-memory")
        tracker.begin_stage("probes", 10, detail="baseline")
        tracker.update_stage(5, detail="ST-E1 PASS")
        snap = read_progress_snapshot(pfile)
        assert snap is not None and snap["adapter"] == "no-memory" and snap["current"] == 5 and snap["total"] == 10
        tracker.finish_stage()
        tracker.begin_adapter(1, "memu")
        cb = tracker.build_memorize_callback(34)
        tracker.begin_stage("memorize", 34)
        cb({"completed_sessions": 17, "total_sessions": 34, "detail": "batch 6/12"})
        snap2 = read_progress_snapshot(pfile)
        assert snap2 is not None and snap2["adapter"] == "memu" and snap2["current"] == 17 and snap2["overall_pct"] > snap["overall_pct"]
        tracker.close(status="done", summary="memu:P=67.4")
        snap_done = read_progress_snapshot(pfile)
        assert snap_done is not None and snap_done["status"] == "done" and snap_done["overall_pct"] == 100.0

    # Concurrent update_stage + Option A probe evaluation & rejudge order invariance
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import time
    import eval_storytalk as es  # noqa: E402

    with tempfile.TemporaryDirectory(prefix="eval-progress-conc-") as tmp:
        pfile = Path(tmp) / "progress.json"
        tracker = EvalProgressTracker(["oracle"], progress_file=pfile, enable_tqdm=False, llm_workers=4)
        tracker.begin_adapter(0, "oracle")
        tracker.begin_stage("probes", 12, detail="concurrent")
        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(lambda i: tracker.update_stage(i + 1, detail=f"P{i+1}"), range(12)))
        tracker.close(status="done")
        final_snap = read_progress_snapshot(pfile)
        assert final_snap is not None and final_snap["status"] == "done" and final_snap["overall_pct"] == 100.0

    tiny_bundle = {
        "preset": "conc_test",
        "topics": ["storytalk"],
        "sessions": [mt["sessions"][2]],
        "probes": [p for p in mt["probes"] if p["node_id"] == mt["sessions"][2]["node_id"]][:3],
    }
    if len(tiny_bundle["probes"]) < 3:
        tiny_bundle["probes"] = mt["probes"][:4]
        tiny_bundle["sessions"] = [s for s in mt["sessions"] if s["is_target_memory"]]

    active_lock = threading.Lock()
    active_calls = [0]
    peak_calls = [0]
    orig_call = es.call_responses_api

    def fake_call_responses_api(cfg, prompt_text, *, instructions=None, timeout=90, retries=4, session_id=None):
        del cfg, instructions, timeout, retries, session_id
        with active_lock:
            active_calls[0] += 1
            peak_calls[0] = max(peak_calls[0], active_calls[0])
        try:
            # Make early probe slower than later probes to verify output order matches original probes
            if tiny_bundle["probes"][0]["question"] in prompt_text:
                time.sleep(0.08)
            else:
                time.sleep(0.02)
            if "strict semantic judge" in prompt_text or "严格语义裁判" in prompt_text:
                return json.dumps({"must_scores": [1, 1, 1, 1], "must_not_violations": [False, False, False], "reason": "ok"}), {"input_tokens": 50}, 15.0
            return "模拟回忆回答", {"input_tokens": 120}, 20.0
        finally:
            with active_lock:
                active_calls[0] -= 1

    es.call_responses_api = fake_call_responses_api
    try:
        dummy_llm = es.LLMConfig(base_url="http://dummy", api_key="dummy", model="dummy")
        res = es.evaluate_adapter(
            "oracle",
            OracleAdapter(),
            tiny_bundle,
            None,
            dummy_llm,
            {},
            max_recall_tokens=1000,
            llm_workers=4,
        )
        assert [p["probe_id"] for p in res["probes"]] == [p["id"] for p in tiny_bundle["probes"]]
        assert all(p["strict_pass"] is True for p in res["probes"])
        assert peak_calls[0] >= 2, f"expected concurrent LLM calls, got peak={peak_calls[0]}"

        fake_report = {
            "meta": {"answer_provider": "dummy", "answer_model": "dummy"},
            "mix_plan": {"topics": ["storytalk"]},
            "results": [res],
        }
        rejudged = es.rejudge_saved_report(fake_report, tiny_bundle, None, dummy_llm, llm_workers=4)
        assert [p["probe_id"] for p in rejudged["results"][0]["probes"]] == [p["id"] for p in tiny_bundle["probes"]]
        assert rejudged["meta"]["llm_workers"] == 4

        fake_wb = {
            "total_recall_files": 7,
            "no_rubrics_total": sum(1 for s in tiny_bundle["sessions"] if s.get("bucket") == "no-rubrics"),
            "no_rubrics_total_by_topic": {"storytalk": 0},
            "leaked_no_rubrics_ids": [],
            "leaked_no_rubrics_by_topic": {"storytalk": []},
            "n_noise_write": 42.0,
            "n_noise_write_by_topic": {"storytalk": 0.0},
            "coding_rubrics_captured": True,
            "captured_cross_rubrics_ids": [],
            "audit_summary": "preserved-whitebox-test",
            "stored_files_summary": [],
            "stored_files_full": [],
        }
        res_reused = es.evaluate_adapter(
            "oracle",
            OracleAdapter(),
            tiny_bundle,
            None,
            dummy_llm,
            {},
            skip_memorize=True,
            preserved_whitebox=fake_wb,
            max_recall_tokens=1000,
            llm_workers=2,
        )
        assert res_reused["whitebox_audit"]["reused_from_prior_run"] is True
        assert res_reused["whitebox_audit"]["total_recall_files"] == 7
        assert res_reused["scores"]["N_noise_write"] == 42.0
    finally:
        es.call_responses_api = orig_call

    # Pillow-backed overlay rendering & config roundtrip
    try:
        import bench_overlay as bo  # noqa: E402

        with tempfile.TemporaryDirectory(prefix="overlay-cfg-test-") as tmp:
            cpath = Path(tmp) / "overlay.json"
            cfg = bo.OverlayConfig(style="hourglass", layout="compact", theme="matcha", scale=1.25, click_through=True)
            cfg.save(cpath)
            loaded = bo.OverlayConfig.load(cpath)
            assert (loaded.style, loaded.layout, loaded.theme, loaded.click_through) == ("hourglass", "compact", "matcha", True)

        for style in bo.STYLES:
            for layout in bo.LAYOUTS:
                im = bo.render_overlay_frame(
                    {"status": "running", "adapter": "memu", "stage": "probes", "current": 10, "total": 33, "overall_pct": 48.0, "eta_s": 90.0},
                    bo.OverlayConfig(style=style, layout=layout, theme="cyber_dark", scale=1.0),
                    anim_t=0.5,
                )
                assert im.mode == "RGBA" and im.width >= 48 and im.height >= 32
        done_im = bo.render_overlay_frame({"status": "done", "overall_pct": 100.0, "elapsed_s": 120.0}, bo.OverlayConfig(style="cat"))
        assert len(bo._pil_rgba_to_premultiplied_bgra(done_im)) == done_im.width * done_im.height * 4

        import time as _time

        now_ts = _time.time()
        assert bo.should_auto_hide_show(None, now_ts=now_ts) is False
        assert bo.should_auto_hide_show({"status": "waiting", "updated_at": now_ts}, now_ts=now_ts) is False
        assert bo.should_auto_hide_show({"status": "running", "started_at": 1.0, "pid": 99, "updated_at": now_ts}, now_ts=now_ts) is True
        assert bo.should_auto_hide_show({"status": "running", "started_at": 1.0, "pid": 99, "updated_at": now_ts - 900}, now_ts=now_ts) is False
        assert bo.should_auto_hide_show({"status": "done", "started_at": 1.0, "pid": 99, "updated_at": now_ts}, dismissed_key=(1.0, 99), now_ts=now_ts) is False
        assert bo.should_auto_hide_show({"status": "running", "started_at": 2.0, "pid": 100, "updated_at": now_ts}, dismissed_key=(1.0, 99), now_ts=now_ts) is True
        assert bo.should_auto_hide_show(None, force_preview=True, now_ts=now_ts) is True
        print("PASS: EvalProgressTracker + Catime-style Pillow overlay rendering, auto-hide & config checks")
    except ImportError as exc:
        print(f"PASS: EvalProgressTracker checks (Pillow not installed in current Python: {exc})")


def assert_mirix_adapter(mt: dict) -> None:
    st_session = next(s for s in mt["sessions"] if s["topic"] == "storytalk" and s["is_target_memory"])
    payload = session_to_mirix_item(st_session)
    assert payload["session_id"].startswith(f"{st_session['session_index']:03d}_")
    assert len(payload["session_id"]) <= 64
    assert payload["occurred_at"] == st_session["simulated_timestamp"]
    assert payload["messages"] and all(
        m["role"] in ("user", "assistant") and isinstance(m["content"], list) and m["content"][0]["type"] == "text"
        for m in payload["messages"]
    )
    rendered = json.dumps(payload, ensure_ascii=False)
    assert st_session["bucket"] not in rendered

    with tempfile.TemporaryDirectory(prefix="mirix-unit-") as tmp:
        cfg = MirixConfig(
            mirix_repo=Path(r"C:\lab\MIRIX"),
            storage_dir=Path(tmp) / "mirix_db",
            llm_api_key="dummy-key",
            embed_base_url="http://127.0.0.1:11434/v1",
        )
        assert cfg.embed_base_url == "http://127.0.0.1:11434"
        assert cfg.retrieve_limit == 10 and cfg.chaining is True and cfg.zh_bm25_patch is False
        ad = MirixAdapter(cfg)
        assert ad._worker_init_payload()["config"]["zh_bm25_patch"] is False
        cfg_zh = MirixConfig(
            mirix_repo=Path(r"C:\lab\MIRIX"),
            storage_dir=Path(tmp) / "mirix_db_zh",
            llm_api_key="dummy-key",
            zh_bm25_patch=True,
        )
        assert MirixAdapter(cfg_zh)._worker_init_payload()["config"]["zh_bm25_patch"] is True

        calls: list[dict] = []

        def fake_rpc(req: dict, *, timeout_s: float | None = None):
            del timeout_s
            calls.append(req)
            cmd = req["cmd"]
            if cmd == "memorize_session":
                return {"success": True, "status": "processed"}
            if cmd == "list_components":
                return {
                    "success": True,
                    "memories": {
                        "core": {
                            "total_count": 2,
                            "scopes": {
                                "read_write": {
                                    "items": [
                                        {"id": "b1", "label": "persona", "value": "I am a helpful assistant."},
                                        {"id": "b2", "label": "human", "value": "Prefers Lin Shaohua's Murakami translation"},
                                    ]
                                }
                            },
                        },
                        "episodic": {
                            "total_count": 1,
                            "items": [
                                {
                                    "id": "ep1",
                                    "occurred_at": "2026-10-01T22:00:00+08:00",
                                    "summary": "Norwegian Wood translation taste",
                                    "details": "Prefers Lin Shaohua over Shi Xiaowei",
                                }
                            ],
                        },
                        "semantic": {
                            "total_count": 1,
                            "items": [
                                {
                                    "id": "sm1",
                                    "name": "Norwegian Wood translator preference",
                                    "summary": "Lin Shaohua is Murakami",
                                    "details": "Shi Xiaowei feels lacking in flavor.",
                                }
                            ],
                        },
                        "procedural": {"total_count": 0, "items": []},
                        "resource": {"total_count": 0, "items": []},
                        "knowledge_vault": {"total_count": 0, "items": []},
                    },
                }
            if cmd == "retrieve":
                return {
                    "success": True,
                    "memories": {
                        "core": {
                            "total_count": 2,
                            "scopes": {
                                "read_write": {
                                    "items": [
                                        {"id": "b1", "label": "persona", "value": "I am a helpful assistant."},
                                        {"id": "b2", "label": "human", "value": "Prefers Lin Shaohua"},
                                    ]
                                }
                            },
                        },
                        "episodic": {
                            "relevant": [{"id": "ep1", "timestamp": "2026-10-01", "summary": "Lin translation", "details": "Detailed note"}],
                            "recent": [
                                {"id": "ep1", "timestamp": "2026-10-01", "summary": "Lin translation", "details": "Detailed note"},
                                {"id": "ep2", "timestamp": "2026-10-02", "summary": "Recent event", "details": "Another turn"},
                            ],
                        },
                        "semantic": {
                            "items": [{"id": "sm1", "name": "Lin Shaohua", "summary": "Favorite translator", "details": "Feels like Murakami"}]
                        },
                        "procedural": {"items": []},
                        "resource": {"items": []},
                        "knowledge_vault": {"items": []},
                    },
                }
            raise AssertionError(f"unexpected cmd: {cmd}")

        ad._rpc = fake_rpc  # type: ignore[method-assign]
        rep = ad.memorize([st_session])
        assert rep.sessions_ingested == 1 and calls[0]["cmd"] == "memorize_session"
        stored = ad.list_stored_memories()
        assert len(stored) == 3  # persona boilerplate filtered, human + episodic + semantic kept
        assert {x["track"] for x in stored} == {"core", "episodic", "semantic"}
        ret = ad.retrieve("Which translation?", probe={"id": "MAR-E1"})
        assert len(ret.chunks) == 4  # core(human) + episodic(ep1 relevant, ep2 dedup recent) + semantic(sm1)
        assert [c.source for c in ret.chunks] == [
            "core/read_write/human",
            "episodic/relevant/ep1",
            "episodic/recent/ep2",
            "semantic/Lin Shaohua",
        ]
    print("PASS: MirixAdapter payload sanitization, component listing, and retrieval chunk parsing verified")


def assert_memu_py_adapter(mt: dict) -> None:
    with tempfile.TemporaryDirectory(prefix="memu-py-adapter-test-") as tmp:
        tmp_dir = Path(tmp)
        parsed_ex = parse_dotenv_file(ROOT / ".env.example")
        assert parsed_ex["MEMU_PY_VERSION"] == "1.5.1"
        assert parsed_ex["MEMU_PY_RETRIEVE_METHOD"] == "rag"
        assert parsed_ex["MEMU_PY_ROUTE_INTENTION"] == "true"
        assert parsed_ex["MEMU_PY_SUFFICIENCY_CHECK"] == "true"

        cfg = MemuPyConfig.from_env(user_id="test-user", storage_dir=tmp_dir / "memu_py_db", fresh_db=True)
        assert cfg.retrieve_method == "rag" and cfg.route_intention is True and cfg.sufficiency_check is True
        assert cfg.embed_model == "bge-m3" and cfg.category_top_k == 5 and cfg.item_top_k == 5

        ad = MemuPyAdapter(cfg)
        (cfg.storage_dir / "sessions").mkdir(parents=True, exist_ok=True)
        (cfg.storage_dir / "memu_py.sqlite3").write_text("stale", encoding="utf-8")
        ad.reset_db()
        assert not cfg.storage_dir.exists(), "reset_db should wipe isolated memu-py storage_dir"

        for sess in mt["sessions"]:
            item = session_to_memu_py_item(sess)
            turns = item["messages"]
            assert isinstance(turns, list) and len(turns) >= 2
            assert all(t["role"] in ("user", "assistant") and t["content"] for t in turns)
            assert turns[0]["created_at"] == sess["simulated_timestamp"]
            assert "rubrics" not in item["document_id"]
            assert "no-rubrics" not in item["document_id"]

        calls: list[dict] = []

        def fake_rpc(payload: dict, *, timeout_s: float | None = None):
            del timeout_s
            calls.append(payload)
            cmd = payload["cmd"]
            if cmd == "memorize_session":
                assert Path(payload["resource_url"]).is_file()
                return {
                    "items_count": 2,
                    "categories_count": 1,
                    "stats": {"chat_calls": 5, "embed_calls": 2, "input_tokens": 900, "output_tokens": 120, "total_tokens": 1020},
                }
            if cmd == "get_stats":
                return {"memorize": {"chat_calls": 5, "embed_calls": 2, "input_tokens": 900, "output_tokens": 120, "total_tokens": 1020}}
            if cmd == "list_stored":
                return {
                    "categories": [
                        {"id": "c1", "name": "preferences", "description": "User preferences", "summary": "Prefers Lin Shaohua translation."},
                        {"id": "c2", "name": "goals", "description": "User goals", "summary": ""},
                    ],
                    "items_by_resource": {
                        "r1": [
                            {"id": "i1", "memory_type": "profile", "summary": "Prefers Lin Shaohua over Lai Mingzhu", "resource_name": "001_norwegian-wood"},
                            {"id": "i2", "memory_type": "event", "summary": "Reread Norwegian Wood in autumn", "resource_name": "001_norwegian-wood"},
                        ]
                    },
                }
            if cmd == "retrieve":
                return {
                    "needs_retrieval": True,
                    "categories": [{"id": "c1", "name": "preferences", "summary": "Prefers Lin Shaohua translation.", "score": 0.82}],
                    "items": [{"id": "i1", "memory_type": "profile", "summary": "Prefers Lin Shaohua over Lai Mingzhu", "score": 0.89}],
                    "resources": [{"id": "r1", "caption": "Norwegian Wood discussion", "url": "001_norwegian-wood.json", "score": 0.71}],
                }
            raise AssertionError(f"unexpected cmd: {cmd}")

        ad._rpc = fake_rpc  # type: ignore[method-assign]
        rep = ad.memorize([mt["sessions"][0]])
        assert rep.sessions_ingested == 1
        assert ad.get_usage_stats()["memorize"]["chat_calls"] == 5
        stored = ad.list_stored_memories()
        assert len(stored) == 2
        assert {x["track"] for x in stored} == {"category", "item"}
        ret = ad.retrieve("Which translation?")
        assert len(ret.chunks) == 3
        assert [c.source for c in ret.chunks] == ["category/preferences", "item/profile/i1", "001_norwegian-wood.json"]
        assert ret.chunks[0].score == 0.82 and ret.chunks[1].score == 0.89

        import shutil as _shutil

        if _shutil.which("uv"):
            real_ad = MemuPyAdapter(
                MemuPyConfig(
                    storage_dir=tmp_dir / "real_worker_db",
                    llm_base_url="https://api.deepseek.com/v1",
                    llm_model="deepseek-flash",
                    llm_api_key="dummy-test-key",
                    fresh_db=True,
                )
            )
            try:
                real_ad._ensure_worker()
                assert real_ad.list_stored_memories() == []
                assert (tmp_dir / "real_worker_db" / "memu_py.sqlite3").is_file()
            finally:
                real_ad.close()
    print("PASS: MemuPyAdapter payload conversion, SQLite worker boot, stored listing, and retrieve chunk parsing verified")


def assert_epoch_store_and_n_split(mt: dict) -> None:
    import epoch_store as ep  # noqa: E402

    with tempfile.TemporaryDirectory(prefix="epoch-store-test-") as tmp:
        run_dir = Path(tmp) / "run"
        run_dir.mkdir(parents=True, exist_ok=True)
        mgr = ep.EpochManifestManager(run_dir)

        live_db = run_dir / "mem0_db"
        snap_target = ep.SnapshotTarget(kind="dir", live_path=live_db)
        fp_v1 = ep.adapter_config_fingerprint("mem0", {"embed_model": "bge-m3", "llm_model": "deepseek-flash"})

        mt_ep0 = ep.slice_bundle_to_epoch(mt, 0)
        ep0_sessions_count = len(mt_ep0["sessions"])

        # Epoch 0 fresh build + snapshot
        plan0 = mgr.plan_adapter(
            "mem0",
            epoch_mode="fresh",
            target_epoch=0,
            bundle=mt,
            config_fingerprint=fp_v1,
            target=snap_target,
        )
        assert plan0.action == "fresh" and plan0.fresh_db is True and len(plan0.delta_sessions) == ep0_sessions_count
        live_db.mkdir(parents=True, exist_ok=True)
        (live_db / "epoch0.bin").write_text("v0", encoding="utf-8")
        mgr.record_epoch_success(
            "mem0",
            target_epoch=0,
            bundle=mt,
            config_fingerprint=fp_v1,
            config_summary={"embed_model": "bge-m3"},
            target=snap_target,
            memorize_info={"latency_ms": 1234.0, "batches": ep0_sessions_count, "sessions_ingested": ep0_sessions_count},
        )

        # Same epoch under incremental mode -> reuse
        plan_reuse = mgr.plan_adapter(
            "mem0",
            epoch_mode="incremental",
            target_epoch=0,
            bundle=mt,
            config_fingerprint=fp_v1,
            target=snap_target,
        )
        assert plan_reuse.action == "reuse" and plan_reuse.delta_sessions == []

        # Append synthetic Epoch 1 session cleanly on top of Epoch 0
        mt_e1 = json.loads(json.dumps(mt_ep0, ensure_ascii=False))
        extra_sess = {
            "session_index": ep0_sessions_count + 1,
            "epoch": 1,
            "simulated_timestamp": "2026-12-01T22:15:00+08:00",
            "topic": "music",
            "bucket": "no-rubrics",
            "node_id": "synthetic-epoch1-music-nr",
            "is_target_memory": False,
            "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}],
        }
        mt_e1["sessions"].append(extra_sess)
        mt_e1["mix_plan"]["epochs"] = ep.extract_bundle_epochs({"sessions": mt_e1["sessions"], "probes": mt_e1["probes"]})

        sliced0 = ep.slice_bundle_to_epoch(mt_e1, 0)
        assert len(sliced0["sessions"]) == ep0_sessions_count

        plan_append = mgr.plan_adapter(
            "mem0",
            epoch_mode="incremental",
            target_epoch=1,
            bundle=mt_e1,
            config_fingerprint=fp_v1,
            target=snap_target,
        )
        assert plan_append.action == "append" and plan_append.fresh_db is False
        assert len(plan_append.delta_sessions) == 1 and plan_append.delta_sessions[0]["node_id"] == "synthetic-epoch1-music-nr"

        # Tampering Epoch 0 history blocks incremental update & marks dirty; rebuild_dirty isolates single adapter
        mt_tampered = json.loads(json.dumps(mt_e1, ensure_ascii=False))
        mt_tampered["sessions"][0]["messages"][0]["content"] += " (edited)"
        mt_tampered["mix_plan"]["epochs"] = ep.extract_bundle_epochs({"sessions": mt_tampered["sessions"], "probes": mt_tampered["probes"]})

        plan_dirty = mgr.plan_adapter(
            "mem0",
            epoch_mode="incremental",
            target_epoch=1,
            bundle=mt_tampered,
            config_fingerprint=fp_v1,
            target=snap_target,
            rebuild_dirty=False,
        )
        assert plan_dirty.action == "blocked_dirty"
        assert mgr.get_adapter_state("mem0")["dirty"] is True

        plan_rebuild = mgr.plan_adapter(
            "mem0",
            epoch_mode="incremental",
            target_epoch=1,
            bundle=mt_tampered,
            config_fingerprint=fp_v1,
            target=snap_target,
            rebuild_dirty=True,
        )
        assert plan_rebuild.action == "fresh" and plan_rebuild.fresh_db is True
    print("PASS: epoch_store snapshots, SHA-256 chain, incremental append, dirty isolation & slice_bundle_to_epoch")


def assert_memorize_only_and_stepped_fresh(mt: dict) -> None:
    del mt
    import adapters as ad_pkg  # noqa: E402
    import epoch_store as ep  # noqa: E402
    import eval_storytalk as es  # noqa: E402

    with tempfile.TemporaryDirectory(prefix="stepped-fresh-test-") as tmp:
        tmp_path = Path(tmp)
        bundle_path = tmp_path / "bundle.json"
        s0 = {
            "session_index": 1,
            "epoch": 0,
            "simulated_timestamp": "2026-10-01T22:00:00+08:00",
            "topic": "storytalk",
            "bucket": "rubrics",
            "node_id": "step-r0",
            "is_target_memory": True,
            "messages": [{"role": "user", "content": "聊小说"}, {"role": "assistant", "content": "具体展开"}],
        }
        s1 = {
            "session_index": 2,
            "epoch": 0,
            "simulated_timestamp": "2026-10-02T22:00:00+08:00",
            "topic": "storytalk",
            "bucket": "no-rubrics",
            "node_id": "step-nr0",
            "is_target_memory": False,
            "messages": [{"role": "user", "content": "出版年份"}, {"role": "assistant", "content": "1987年"}],
        }
        s2 = {
            "session_index": 3,
            "epoch": 1,
            "simulated_timestamp": "2026-11-01T22:00:00+08:00",
            "topic": "music",
            "bucket": "rubrics",
            "node_id": "step-r1",
            "is_target_memory": True,
            "messages": [{"role": "user", "content": "聊LoFi"}, {"role": "assistant", "content": "双通道"}],
        }
        p0 = {
            "id": "P-E0",
            "node_id": "step-r0",
            "topic": "storytalk",
            "epoch": 0,
            "kind": "explicit",
            "question": "回忆小说对话",
            "must": ["提到具体展开"],
            "must_not": ["编造"],
            "retrieval_must_not": ["1987年"],
        }
        p1 = {
            "id": "P-E1",
            "node_id": "step-r1",
            "topic": "music",
            "epoch": 1,
            "kind": "explicit",
            "question": "回忆LoFi对话",
            "must": ["提到双通道"],
            "must_not": ["编造"],
            "retrieval_must_not": ["1987年"],
        }
        tiny_multi = {
            "preset": "unified_multi_topic",
            "topics": ["storytalk", "music"],
            "sessions": [s0, s1, s2],
            "probes": [p0, p1],
            "mix_plan": {
                "strategy": "test-mix",
                "deterministic": True,
                "single_occurrence_verified": True,
                "rubrics_contiguity_preserved": True,
                "pool_counts": {
                    "total_sessions": 3,
                    "total_rubrics": 2,
                    "total_no_rubrics": 1,
                    "by_topic": {
                        "storytalk": {"rubrics": 1, "no_rubrics": 1, "probes": 1},
                        "music": {"rubrics": 1, "no_rubrics": 0, "probes": 1},
                    },
                },
                "epochs": ep.extract_bundle_epochs({"sessions": [s0, s1, s2], "probes": [p0, p1]}),
                "schedule": [
                    {k: s[k] for k in ("session_index", "epoch", "simulated_timestamp", "topic", "bucket", "node_id", "is_target_memory")}
                    for s in (s0, s1, s2)
                ],
            },
        }
        bundle_path.write_text(json.dumps(tiny_multi, ensure_ascii=False), encoding="utf-8")

        memorize_calls: list[tuple[bool, list[str]]] = []
        llm_calls = [0]

        class FakeLcmXAdapter:
            name = "lcm-x"

            def __init__(self, cfg) -> None:
                self.cfg = cfg
                self.store = Path(cfg.storage_dir)

            def memorize(self, sessions, *, progress_cb=None):
                del progress_cb
                memorize_calls.append((bool(self.cfg.fresh_db), [s["node_id"] for s in sessions]))
                if self.cfg.fresh_db and self.store.exists():
                    import shutil as _shutil
                    _shutil.rmtree(self.store)
                self.store.mkdir(parents=True, exist_ok=True)
                existing = (self.store / "state.json").read_text(encoding="utf-8") if (self.store / "state.json").is_file() else ""
                lines = [x for x in existing.splitlines() if x] + [s["node_id"] for s in sessions]
                (self.store / "state.json").write_text("\n".join(lines) + "\n", encoding="utf-8")
                return ad_pkg.MemorizeReport(batches=len(sessions), latency_ms=10.0, sessions_ingested=len(sessions))

            def list_stored_memories(self):
                return [{"track": "memory", "name": "fake", "description": "fake", "content": "具体展开 双通道"}]

            def retrieve(self, query, *, topic=None, probe=None):
                del query, topic, probe
                return ad_pkg.RetrieveResult(chunks=[ad_pkg.RetrievedChunk(source="fake", track="memory", text="具体展开 双通道", score=0.9)], latency_ms=1.0)

            def close(self) -> None:
                pass

        def fake_call_responses_api(cfg, prompt_text, *, instructions=None, timeout=90, retries=4, session_id=None):
            del cfg, instructions, timeout, retries, session_id
            llm_calls[0] += 1
            if "strict semantic judge" in prompt_text or "严格语义裁判" in prompt_text:
                return json.dumps({"must_scores": [1], "must_not_violations": [False], "reason": "ok"}), {"input_tokens": 20}, 5.0
            if "no_rubrics_catalog" in prompt_text:
                return json.dumps({"leaked_no_rubrics_ids": [], "captured_coding_rubrics_ids": [], "summary": "clean"}), {"input_tokens": 20}, 5.0
            return "回答：具体展开 双通道", {"input_tokens": 50}, 5.0

        orig_argv = list(sys.argv)
        orig_lcm = es.LcmXAdapter
        orig_ollama = es.ensure_ollama_model
        orig_resolve = es.resolve_llm_config
        orig_call = es.call_responses_api
        try:
            es.LcmXAdapter = FakeLcmXAdapter
            es.ensure_ollama_model = lambda *_a, **_kw: None
            es.resolve_llm_config = lambda *_a, **_kw: es.LLMConfig(base_url="http://dummy", api_key="dummy", model="dummy")
            es.call_responses_api = fake_call_responses_api

            # Case 1: --memorize-only builds Epoch 0 snapshot cleanly with 0 LLM QA/audit calls
            run1 = tmp_path / "run_mem_only"
            sys.argv = [
                "eval_storytalk.py",
                "--bundle", str(bundle_path),
                "--run-dir", str(run1),
                "--target-epoch", "0",
                "--epoch-mode", "fresh",
                "--adapters", "lcm-x",
                "--memorize-only",
                "--no-tqdm",
            ]
            es.main()
            assert llm_calls[0] == 0, f"expected 0 LLM calls under --memorize-only, got {llm_calls[0]}"
            assert not (run1 / "multi_topic_eval_report.json").exists()
            m1 = ep.EpochManifestManager(run1).get_adapter_state("lcm-x")
            assert m1 is not None and m1["built_epoch"] == 0 and "0" in m1["epochs"]
            assert memorize_calls == [(True, ["step-r0", "step-nr0"])]

            # Case 2: fresh build to target-epoch 1 seeds e0 + e1 snapshots at epoch boundaries & tests ONLY once on e1
            memorize_calls.clear()
            llm_calls[0] = 0
            run2 = tmp_path / "run_stepped_fresh"
            sys.argv = [
                "eval_storytalk.py",
                "--bundle", str(bundle_path),
                "--run-dir", str(run2),
                "--target-epoch", "1",
                "--epoch-mode", "fresh",
                "--adapters", "lcm-x",
                "--no-tqdm",
            ]
            es.main()
            assert memorize_calls == [(True, ["step-r0", "step-nr0"]), (False, ["step-r1"])], memorize_calls
            m2 = ep.EpochManifestManager(run2).get_adapter_state("lcm-x")
            assert m2 is not None and m2["built_epoch"] == 1
            assert m2["epochs"]["0"]["append_from_epoch"] is None and m2["epochs"]["1"]["append_from_epoch"] == 0
            s_e0 = run2 / "snapshots" / "epoch_0" / "lcm-x" / "store" / "state.json"
            s_e1 = run2 / "snapshots" / "epoch_1" / "lcm-x" / "store" / "state.json"
            assert s_e0.is_file() and s_e0.read_text(encoding="utf-8").splitlines() == ["step-r0", "step-nr0"]
            assert s_e1.is_file() and s_e1.read_text(encoding="utf-8").splitlines() == ["step-r0", "step-nr0", "step-r1"]
            rep = json.loads((run2 / "multi_topic_eval_report.json").read_text(encoding="utf-8"))
            assert len(rep["results"][0]["probes"]) == 2
            assert rep["results"][0]["memorize"]["sessions_ingested"] == 3
            # 1 whitebox audit + 2 probes * (1 answer + 1 judge) = 5 LLM calls total (no intermediate Epoch 0 test!)
            assert llm_calls[0] == 5, f"expected 5 LLM calls (1 test pass only), got {llm_calls[0]}"
        finally:
            sys.argv = orig_argv
            es.LcmXAdapter = orig_lcm
            es.ensure_ollama_model = orig_ollama
            es.resolve_llm_config = orig_resolve
            es.call_responses_api = orig_call
    print("PASS: --memorize-only and stepped fresh e0..ek snapshots with single final test pass")


def assert_probe_routing_without_splitting(mt: dict) -> None:
    """Verify Case B (rubrics probe topic override) & Case C (mixed probe topic override) never split session context."""
    import eval_storytalk as es  # noqa: E402

    # 1. Live mixed session in multi-topic-replay.json stays a single unsplit 92-turn session
    mixed_sessions = [s for s in mt["sessions"] if s.get("bucket") == "mixed"]
    assert len(mixed_sessions) == 1
    assert len(mixed_sessions[0]["messages"]) == 92
    oracle = OracleAdapter()
    oracle.memorize(mt["sessions"])
    kcc_probe = next(p for p in mt["probes"] if p["id"] == "KCC-E1")
    o_res = oracle.retrieve(kcc_probe["question"], topic="coding", probe=kcc_probe)
    assert len(o_res.chunks) == 46 and all(ch.metadata.get("node_id") == kcc_probe["node_id"] for ch in o_res.chunks)

    # 2. Synthetic Case B (rubrics probe routed to coding) & Case C (mixed probe routed to coding)
    syn_bundle = {
        "preset": "unified_multi_topic",
        "topics": ["storytalk", "coding"],
        "sessions": [
            {
                "session_index": 1,
                "epoch": 0,
                "topic": "storytalk",
                "bucket": "rubrics",
                "node_id": "st-main",
                "is_target_memory": True,
                "messages": [{"role": "user", "content": "聊小说时顺口定下 Python 严禁裸 except 的工程铁律"}],
            },
            {
                "session_index": 2,
                "epoch": 3,
                "topic": "mixed",
                "bucket": "mixed",
                "node_id": "mx-main",
                "is_target_memory": True,
                "in_session_noise": [{"id": "n1", "label": "水话", "keywords": ["买菜"]}],
                "messages": [{"role": "user", "content": "今天先买菜，然后又定了 FastAPI 必须传 timeout"}],
            },
        ],
        "probes": [
            {"id": "P-B", "node_id": "st-main", "topic": "coding", "bucket": "rubrics", "kind": "explicit"},
            {"id": "P-C", "node_id": "mx-main", "topic": "coding", "bucket": "mixed", "kind": "explicit"},
            {"id": "P-M", "node_id": "mx-main", "topic": "mixed", "bucket": "mixed", "kind": "implicit"},
        ],
    }
    oracle_syn = OracleAdapter()
    oracle_syn.memorize(syn_bundle["sessions"])
    # Routed Case B/C probes still retrieve the entire unsplit original session by node_id
    assert len(oracle_syn.retrieve("q", topic="coding", probe=syn_bundle["probes"][0]).chunks) == 1
    assert "聊小说" in oracle_syn.retrieve("q", topic="coding", probe=syn_bundle["probes"][0]).chunks[0].text
    assert "买菜" in oracle_syn.retrieve("q", topic="coding", probe=syn_bundle["probes"][1]).chunks[0].text

    fake_probes = [
        {"probe_id": "P-B", "node_id": "st-main", "topic": "coding", "kind": "explicit", "score": 1.0, "strict_pass": True, "any_must_not_violation": False, "leaked_retrieval_terms": []},
        {"probe_id": "P-C", "node_id": "mx-main", "topic": "coding", "kind": "explicit", "score": 0.5, "strict_pass": False, "any_must_not_violation": False, "leaked_retrieval_terms": []},
        {"probe_id": "P-M", "node_id": "mx-main", "topic": "mixed", "kind": "implicit", "score": 1.0, "strict_pass": True, "any_must_not_violation": False, "leaked_retrieval_terms": []},
    ]
    fake_wb = {"n_noise_write": 0.0, "n_noise_write_by_topic": {"storytalk": 0.0, "coding": 0.0}, "n_intra_noise_write": 33.3}
    fake_neg = {"n_neg_retrieve": 0.0, "n_neg_retrieve_by_topic": {"storytalk": 0.0, "coding": 0.0}}
    mat = es._compute_topic_matrix(fake_probes, fake_wb, fake_neg, ["storytalk", "coding"])
    msum = es._compute_mixed_summary(fake_probes, fake_wb, syn_bundle)
    assert mat["coding"]["P"] == 75.0 and mat["coding"]["probe_count"] == 2
    assert "mixed" not in mat
    assert msum is not None and msum["probe_count"] == 2 and msum["P"] == 75.0 and msum["N1_intra"] == 33.3
    print("PASS: Case B/C probe-level topic routing keeps session context unsplit")


def assert_site_data_export() -> None:
    import check_bench as cb  # noqa: E402

    tree, rubric_nodes, no_rubric_nodes, mixed_nodes = cb.validate_tree()
    boards = cb.discover_result_boards()
    with tempfile.TemporaryDirectory(prefix="site-data-export-") as td:
        out_dir = Path(td)
        stats = cb.export_site_data(tree, rubric_nodes, no_rubric_nodes, mixed_nodes, boards, out_dir)
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
        probes_doc = json.loads((out_dir / "probes.json").read_text(encoding="utf-8"))
        nodes_index = json.loads((out_dir / "nodes-index.json").read_text(encoding="utf-8"))

        assert manifest["schema_version"] == "1.0"
        assert [t["id"] for t in manifest["topics"]] == ["storytalk", "coding", "music", "mixed"]
        assert manifest["totals"]["total_probes"] == probes_doc["count"] == stats["probes"]
        assert manifest["totals"]["sessions_in_tree"] == nodes_index["count"] == stats["nodes"]
        assert len(manifest["boards"]) == len(boards) == stats["boards"]

        # Every probe points to a deduplicated node shard and preserves effective_topic + source_pool.
        for p in probes_doc["probes"]:
            node_file = out_dir / "nodes" / f"{cb._safe_shard_stem(p['node_id'])}.json"
            assert node_file.is_file(), f"Missing node shard for {p['node_id']}"
            assert p["retrieval_must_not"], f"Probe {p['probe_id']} missing derived retrieval_must_not"

        # Verify Case B / Case C routing in export_site_data on an in-memory tree copy.
        node_kcc = json.loads(json.dumps(mixed_nodes["keyboard-consumption-and-creation-block"]))
        node_kcc["probes"][0]["topic"] = "coding"
        cb.export_site_data(
            tree,
            rubric_nodes,
            no_rubric_nodes,
            {"keyboard-consumption-and-creation-block": node_kcc},
            boards[:1],
            out_dir / "routed",
        )
        routed_probes = json.loads((out_dir / "routed" / "probes.json").read_text(encoding="utf-8"))["probes"]
        routed_p = next(x for x in routed_probes if x["probe_id"] == node_kcc["probes"][0]["id"])
        assert routed_p["effective_topic"] == "coding"
        assert routed_p["source_topic"] == "mixed"
        assert routed_p["source_pool"] == "mixed"
        assert routed_p["is_routed"] is True

        # Board summary stays compact and per-probe QA shards cover qa-index.
        first_bid = manifest["boards"][0]["board_id"]
        b_dir = out_dir / "boards" / cb._safe_shard_stem(first_bid)
        assert (b_dir / "summary.json").stat().st_size < 250_000
        qa_idx = json.loads((b_dir / "qa-index.json").read_text(encoding="utf-8"))
        assert qa_idx["probe_count"] == len(qa_idx["probes"]) > 0
        sample_pid = qa_idx["probes"][0]["probe_id"]
        qa_shard = json.loads((b_dir / "qa" / f"{cb._safe_shard_stem(sample_pid)}.json").read_text(encoding="utf-8"))
        assert qa_shard["probe_id"] == sample_pid and len(qa_shard["answers"]) >= 1
        assert (b_dir / "whitebox.json").is_file()

    print(
        f"PASS: --export-site-data shards verified ({stats['nodes']} nodes, {stats['probes']} probes, "
        f"{stats['boards']} boards, {stats['qa_shards']} qa shards)"
    )


def main() -> None:
    import os as _os
    import time as _time
    from eval_progress import DEFAULT_PROGRESS_FILE, EvalProgressTracker, read_progress_snapshot  # noqa: E402

    existing = read_progress_snapshot(DEFAULT_PROGRESS_FILE)
    can_emit = not (
        existing
        and existing.get("status") == "running"
        and int(existing.get("pid") or 0) != _os.getpid()
        and (_time.time() - float(existing.get("updated_at") or 0.0)) < 120.0
    )
    tracker = (
        EvalProgressTracker(["test-pipeline"], progress_file=DEFAULT_PROGRESS_FILE, run_title="Adapter Tests", enable_tqdm=False)
        if can_emit
        else None
    )
    steps = [
        ("assert_replay_bundle", lambda: assert_replay_bundle()),
        ("baselines_payloads", lambda mt: assert_baselines_and_probe_payloads(mt)),
        ("memu_adapter", lambda mt: assert_memu_adapter(mt)),
        ("hindsight_dotenv", lambda mt: assert_hindsight_adapter_and_dotenv(mt)),
        ("mem0_adapter", lambda mt: assert_mem0_adapter(mt)),
        ("memsearch_adapter", lambda _mt: assert_memsearch_adapter()),
        ("lcmx_adapter", lambda mt: assert_lcmx_adapter(mt)),
        ("mirix_adapter", lambda mt: assert_mirix_adapter(mt)),
        ("memu_py_adapter", lambda mt: assert_memu_py_adapter(mt)),
        ("epoch_store_and_n_split", lambda mt: assert_epoch_store_and_n_split(mt)),
        ("probe_routing_no_split", lambda mt: assert_probe_routing_without_splitting(mt)),
        ("site_data_export", lambda _mt: assert_site_data_export()),
        ("memorize_only_stepped_fresh", lambda mt: assert_memorize_only_and_stepped_fresh(mt)),
        ("progress_overlay", lambda _mt: assert_progress_and_overlay(mt)),
    ]
    if _os.environ.get("MEMSEARCH_NATIVE_TEST") == "1":
        steps.append(("memsearch_native", lambda _mt: assert_memsearch_native()))
    if tracker is not None:
        tracker.begin_adapter(0, "test-pipeline")
        tracker.begin_stage("probes", len(steps), detail="test_adapters")
    try:
        mt = steps[0][1]()
        if tracker is not None:
            tracker.update_stage(1, detail=steps[0][0])
        for idx, (label, fn) in enumerate(steps[1:], start=2):
            fn(mt)
            if tracker is not None:
                tracker.update_stage(idx, detail=label)
        if tracker is not None:
            tracker.close(status="done", summary=f"{len(steps)}/{len(steps)} suites PASS")
    except BaseException as exc:
        if tracker is not None:
            tracker.close(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    print("ALL ADAPTER TESTS PASSED")


if __name__ == "__main__":
    main()
