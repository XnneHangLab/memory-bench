# Companion Memory Benchmark — Agent Onboarding Guide

> Read this file first if you are a fresh Agent joining `memory-bench` with zero prior conversation context.
> Detailed scoring specifications live in [BACKGROUND.md](BACKGROUND.md), [ROADMAP.md](ROADMAP.md), and the static site under [docs/](docs/index.html).

---

## 1. What This Benchmark Evaluates (One-Sentence Summary)

We benchmark **Memory Frameworks** (not LLM writing quality) along a single chronological stream under **Zero Prompt Injection** (`Prompt Injection = None`, fixed generator & judge LLM):

- **Positive (`P_t`, ideal `100`)**: Did the framework preserve, retrieve, and accurately answer human-annotated high-value **Highlights** (explicit one-hop + implicit open-association probes, plus factual self-corrections without retaining the retracted mistake)?
- **Negative (`N_t`, ideal `0`)**: Did the framework pollute long-term memory with shallow one-hop trivia (`N1` write leak, `N2` `retrieval_must_not` leak, `N3` negative probe false retrieval) or intra-session filler (`N1_intra` in `mixed/`)?

---

## 2. Core Design Evolution: From 2 Classes to the **3-Pool Architecture**

Earlier drafts (v0.1–v0.7.x) split data into only two classes: `rubrics/` (high-value) and `no-rubrics/` (shallow simple Q&A). Starting in **Epoch 3 (v0.8)**, the benchmark uses a strict **3-Pool + Multi-Topic** architecture:

```text
bench/
├── companion-card.json                  # Historical corpus persona background (never injected at eval answer time)
├── tree.json                            # Master manifest: topics, mixed pool, epochs, unified_replay
├── topics/                              # Pure vertical domains (strictly 1:3.00 R:N ratio -> 13R : 39N = 52 sessions)
│   ├── storytalk/   (9R / 21N, 31 probes)
│   ├── coding/      (2R / 12N, 10 probes)
│   └── music/       (2R /  6N, 11 probes)
└── mixed/                               # 3rd Pool (Case C ONLY): real unsplit noisy cross-thread long sessions
    └── keyboard-consumption-and-creation-block.json  (Epoch 3: 92 turns, 6 probes, 3 in_session_noise spans)
```

### 2.1 Why `mixed/` Was Introduced & What Problem It Solves

Real human voice/chat logs are messy. When we ingested a real 92-turn voice conversation (buying an AKKO Miku keyboard + Gigabyte motherboard antenna troubleshooting -> transitioning into *Amusing Ourselves to Death* expectation dopamine -> debugging-as-procrastination creation trauma), two naive approaches both failed:

1. **Why NOT create a catch-all vertical Topic like `life/`?**
   - Creating a vague vertical Topic such as `life/` turns it into a dumping ground for every non-literary/non-coding/non-music topic. Vertical Topics exist to measure domain-specific **Topic Smell** (`P_storytalk`, `P_coding`, `P_music`) under a controlled `1R : 3N` signal-to-noise baseline. A `life/` bucket destroys domain purity and bloats the `no-rubrics` denominator requirement indefinitely.
2. **Why NOT split the 92-turn session by Topic?**
   - In authentic conversations, **causal chains cross topics**. E.g., the user only reached *Amusing Ourselves to Death* and expectation-consumption psychology *because* waiting for keyboard delivery triggered that reflection, which in turn unlocked their pattern of endless tool-chain tinkering (TTS -> Claude -> Gemini Hydrogen) to avoid publishing. Chasing clean vertical lines by chopping turns severs the exact psychological bridge the companion needs to remember.
3. **Why NOT put noisy multi-thread sessions directly into `rubrics/`?**
   - Long voice logs often start with 40+ turns of generic lookup chatter (keyboard switch definitions, model spec comparison tables, antenna pricing) before pivoting to deeply personal insights. Labeling that entire session as pure `rubrics/` conflates signal with intra-session filler and fails to test **single-session distillation**.

**Solution — Pool 3 (`bench/mixed/`):**
- Keeps vertical Topics (`storytalk`, `coding`, `music`) clean and keeps `13R : 39N = 1:3.00` undisturbed.
- Keeps the entire noisy multi-thread conversation **100% unsplit** inside `bench/mixed/*.json` so causal links stay intact.
- Adds **`in_session_noise`** metadata (keyword anchors for generic specs/price-comparison segments inside the same session) so whitebox audit computes **`N1_intra`** — testing whether a framework extracts personal insights and fact corrections while **ignoring intra-session filler**.
- Evaluates overall cross-thread retention in **`mixed_summary` (`P_mixed`, `N1_intra`)**.

---

## 3. Classification Decision Tree: Case A / Case B / Case C & Probe Routing

When adding or curating a new multi-turn session, apply this strict rule — **NEVER split session turns across files**:

| Case | Conversation Shape | Where the Session Lives | Context Splitting? | Probe `topic` Attribution |
| :--- | :--- | :--- | :--- | :--- |
| **Case A** | Sustained focus on **one primary Topic**; cross-domain details appear only as supporting background props (e.g. a web-novel memory anchoring *Windy Hill* in `music`). | Original `bench/topics/<primary>/rubrics/` | **NO** | All probes keep `<primary>`. **Do NOT create off-topic trivia probes** (Music main-axis rule). |
| **Case B** | Sustained focus on **one primary Topic**, plus **1–2 standalone, high-value insights** belonging to another existing vertical Topic. | Original `bench/topics/<primary>/rubrics/` | **NO** | Set `"topic": "<target_topic>"` on those specific probes ONLY. Context stays whole; evaluation routes those probes into `topic_matrix[<target_topic>]`. |
| **Case C** | **No single dominant spine** (multi-thread equal weight), **heavy intra-session filler** (`in_session_noise`), or core insights **outside the 3 pure vertical Topics**. | **`bench/mixed/`** (3rd Pool — Case C ONLY) | **NO** | Probes default to `"topic": "mixed"` (`P_mixed`). Probes cleanly belonging to a vertical Topic MAY set `"topic": "<vertical>"` to also route into `topic_matrix[<vertical>]`. |

`no-rubrics/` remains strictly for **shallow, single-hop Q&A / trivia / isolated errors** (inter-session contamination `N1`, `N2`, `N3`).

---

## 4. Non-Negotiable Engineering Guardrails

1. **Epoch SHA-256 Chain Invariance (`e0`, `e1`, `e2`)**:
   - `e0` (`ec52297dd7`, 44 sessions / 39 probes), `e1` (`30ad78d4a9`, 48 sessions / 44 probes), and `e2` (`0b64d71234`, 52 sessions / 52 probes) have frozen cumulative hashes referenced by published snapshots & leaderboards (`v0.4`–`v0.7.3`).
   - **DO NOT edit Epoch 0–2 node contents or `unified_replay` ordering for `e0..e2`.** Any new corpus or pool addition must append to a later Epoch (`epoch: 3+`).
2. **Coding Rubrics Conciseness Rule**:
   - `coding/rubrics/` captures **distilled engineering constraints, gotchas, and traceable `history_links` (PR/Issue/Commit URLs)** — never full raw tool-call transcripts in memory summaries. DiffSinger / SD parameter tweaking belongs out of `coding/`.
3. **Evaluation Model Alignment**:
   - Historical `scripts/eval_storytalk.py` CLI defaults (`--llm-model xnne-new/deepseek-flash`) predate `v0.7`.
   - All `v0.7+` unified leaderboards use **`opencode-go/deepseek-v4.1-flash`** + Ollama **`bge-m3`** (`--max-recall-tokens 0` out-of-the-box default track). Always pass `--llm-model` explicitly when reproducing `v0.7+` / `v0.8`.
4. **Docs Are Both Hand-Written & Generated**:
   - Hand-written pages (`docs/index.html`, `background.html`, `rubrics.html`, `roadmap.html`, `references.html`) share `<!-- SITE_CHROME:START/END -->` synced by `scripts/site_nav.py`.
   - Generated pages (`probes.html`, `storytalk.html`, `coding.html`, `music.html`, `mixed.html`, `leaderboard.html`, `protocol.html`, `qa-compare.html`, `whitebox.html`, `docs/data/whitebox/*.js`) are produced by `scripts/check_bench.py --render`. **Never hand-edit generated HTML directly** — edit `scripts/check_bench.py` and re-render. (`probes.html` aggregates all Probes by evaluated `topic` and links back to each Oracle source Node `#node-<id>` across storage pools.)
5. **Repository Conventions**:
   - All GitHub PR descriptions/bodies MUST be written in **Chinese**.

---

## 5. Key Files & Verification Commands

- `bench/tree.json`: Master index of epochs, topics, mixed pool, and `unified_replay`.
- `scripts/check_bench.py`: Validates `tree.json`, schemas, probe routing, rebuilds `bench/generated/multi-topic-replay.json` (`--build-replay`), exports decoupled JSON shards to `site/public/data/` (`--export-site-data`, gitignored like `bench/generated/`), and renders static docs (`--render`, `--check`).
- `scripts/eval_storytalk.py`: Runs `memorize` -> `retrieve` -> `answer` -> `judge` + whitebox `N1` / `N1_intra` audit and scores `(P_t, N_t)` + `mixed_summary`.
- `scripts/test_adapters.py`: Offline & adapter unit tests (including Case B / Case C unsplit probe routing tests).

Run before any commit/PR:

```sh
uv run --isolated --python 3.12 python scripts/check_bench.py --render --check
uv run --isolated --python 3.12 python scripts/check_site.py
uv run --isolated --python 3.12 python scripts/site_nav.py --check
node scripts/check_theme.cjs
uv run --isolated --python 3.12 --with "memsearch==0.4.30" python scripts/test_adapters.py
```
