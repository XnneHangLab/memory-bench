"""Stage-aware tqdm terminal progress, ETA telemetry, and atomic progress-file writer for eval runs."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

try:
    from tqdm import tqdm as _tqdm_cls
except ImportError:  # pragma: no cover - fallback when run outside uv venv
    _tqdm_cls = None  # type: ignore[assignment]

DEFAULT_PROGRESS_FILE = Path.home() / ".cache" / "memory_bench" / "progress.json"

ProgressCallback = Callable[[dict[str, Any]], None]

# Relative wall-clock cost weights per adapter (used to stabilize overall % and ETA across baselines + slow frameworks)
ADAPTER_COST_WEIGHTS: dict[str, float] = {
    "no-memory": 1.0,
    "oracle": 1.2,
    "full-history": 1.8,
    "lcm-x": 3.0,
    "mem0": 8.0,
    "hindsight": 9.0,
    "memu": 10.0,
    "memu-py": 11.0,
}

# Stage weights within an adapter run
STAGE_WEIGHTS_BY_PROFILE: dict[str, dict[str, float]] = {
    "baseline": {"memorize": 0.0, "whitebox": 0.04, "probes": 0.96, "neg_retrieve": 0.0},
    "lcm-x": {"memorize": 0.18, "whitebox": 0.04, "probes": 0.62, "neg_retrieve": 0.16},
    "llm_write": {"memorize": 0.62, "whitebox": 0.03, "probes": 0.28, "neg_retrieve": 0.07},
    "skip_memorize": {"memorize": 0.0, "whitebox": 0.08, "probes": 0.72, "neg_retrieve": 0.20},
}

# Conservative initial seconds-per-unit priors before live samples settle ETA
DEFAULT_UNIT_SECONDS: dict[tuple[str, str], float] = {
    ("baseline", "whitebox"): 5.0,
    ("baseline", "probes"): 2.8,
    ("lcm-x", "memorize"): 1.2,
    ("lcm-x", "whitebox"): 6.0,
    ("lcm-x", "probes"): 3.2,
    ("lcm-x", "neg_retrieve"): 0.8,
    ("llm_write", "memorize"): 12.0,
    ("llm_write", "whitebox"): 8.0,
    ("llm_write", "probes"): 3.8,
    ("llm_write", "neg_retrieve"): 1.0,
}

STAGE_LABELS: dict[str, str] = {
    "starting": "准备环境",
    "memorize": "Memorize 写入",
    "whitebox": "White-Box N1 审计",
    "probes": "Probes 答题评测",
    "neg_retrieve": "Negative N3 反问",
    "coding_balance": "Coding 平衡加测",
    "reporting": "生成评测报告",
}


def _adapter_profile(adapter_name: str, skip_memorize: bool = False) -> str:
    if adapter_name in ("no-memory", "oracle", "full-history"):
        return "baseline"
    if skip_memorize:
        return "skip_memorize"
    if adapter_name == "lcm-x":
        return "lcm-x"
    return "llm_write"


def format_duration_short(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "--:--"
    secs = int(round(seconds))
    if secs < 3600:
        m, s = divmod(secs, 60)
        return f"{m:02d}:{s:02d}"
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m"


def write_progress_snapshot(path: Path, payload: dict[str, Any]) -> None:
    """Atomically persist progress JSON so desktop overlay never reads a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
    data = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    tmp.write_text(data, encoding="utf-8")
    os.replace(tmp, path)


def read_progress_snapshot(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@dataclass
class EvalProgressTracker:
    """Tracks multi-adapter, multi-stage benchmark runs with nested tqdm + weighted ETA."""

    adapters: list[str]
    progress_file: Path | None = None
    run_title: str = "Memory Bench"
    enable_tqdm: bool = True
    skip_memorize: bool = False
    llm_workers: int = 1
    started_at: float = field(default_factory=time.time)
    started_mono: float = field(default_factory=time.monotonic)
    current_adapter_idx: int = 0
    current_adapter: str = ""
    current_skip_memorize: bool = False
    current_stage: str = "starting"
    current_step: int = 0
    current_total: int = 1
    current_detail: str = ""
    stage_started_mono: float = field(default_factory=time.monotonic)
    stage_completed_fraction: float = 0.0
    status: str = "running"
    _overall_bar: Any = None
    _stage_bar: Any = None
    _stage_bar_total: int = 0
    _last_emit_mono: float = 0.0
    _stage_durations: dict[tuple[str, str], float] = field(default_factory=dict)
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _hb_stop: threading.Event = field(default_factory=threading.Event, init=False, repr=False)
    _hb_thread: threading.Thread | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        probe_speedup = max(1, min(8, int(self.llm_workers or 1)))
        self._probe_speedup = probe_speedup
        self._adapter_weights: list[float] = []
        for a in self.adapters:
            base_w = ADAPTER_COST_WEIGHTS.get(a, 5.0)
            if a in ("no-memory", "oracle", "full-history"):
                eff_w = base_w / probe_speedup
            elif self.skip_memorize:
                # Reuses stored DBs; almost entire runtime is probe answer/judge
                eff_w = base_w * (0.38 / min(probe_speedup, 4))
            else:
                # Option A overlaps answer/judge while memorize remains sequential
                prof = _adapter_profile(a, skip_memorize=False)
                sw = STAGE_WEIGHTS_BY_PROFILE[prof]
                mem_part = sw.get("memorize", 0.0) + sw.get("whitebox", 0.0) + sw.get("neg_retrieve", 0.0)
                probe_part = sw.get("probes", 0.0) / probe_speedup
                eff_w = base_w * max(0.25, mem_part + probe_part)
            self._adapter_weights.append(eff_w)
        self._total_weight = max(1e-6, sum(self._adapter_weights))
        if self.enable_tqdm and _tqdm_cls is not None and len(self.adapters) > 1:
            self._overall_bar = _tqdm_cls(
                total=100,
                desc="Bench Total",
                unit="%",
                position=0,
                leave=True,
                dynamic_ncols=True,
                bar_format="{desc}: {percentage:5.1f}%|{bar}| [{elapsed}<{remaining}] {postfix}",
            )
        self.emit(force=True)
        if self.progress_file is not None:
            self._hb_thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
            self._hb_thread.start()

    def _heartbeat_loop(self) -> None:
        while not self._hb_stop.wait(2.5):
            if self.status != "running":
                break
            self.emit(force=True)

    def log(self, msg: str) -> None:
        with self._lock:
            if self._stage_bar is not None or self._overall_bar is not None:
                if _tqdm_cls is not None:
                    _tqdm_cls.write(msg)
                    return
            print(msg, flush=True)

    def _close_stage_bar(self) -> None:
        if self._stage_bar is not None:
            try:
                self._stage_bar.close()
            except Exception:
                pass
            self._stage_bar = None
            self._stage_bar_total = 0

    def _stage_weights(self, adapter_name: str, skip_memorize: bool) -> dict[str, float]:
        prof = _adapter_profile(adapter_name, skip_memorize=skip_memorize)
        raw = dict(STAGE_WEIGHTS_BY_PROFILE[prof])
        if self._probe_speedup > 1 and "probes" in raw:
            raw["probes"] = raw["probes"] / self._probe_speedup
            tot = sum(raw.values()) or 1.0
            raw = {k: v / tot for k, v in raw.items()}
        return raw

    def _adapter_fraction_done(self) -> float:
        if not self.current_adapter:
            return 0.0
        wmap = self._stage_weights(self.current_adapter, self.current_skip_memorize)
        order = ("memorize", "whitebox", "probes", "neg_retrieve", "coding_balance", "reporting")
        done_w = 0.0
        for st in order:
            sw = wmap.get(st, 0.0)
            if st == self.current_stage:
                done_w += sw * max(0.0, min(1.0, self.stage_completed_fraction))
                break
            done_w += sw
        if self.current_stage == "reporting":
            done_w = max(done_w, 0.99)
        return max(0.0, min(1.0, done_w))

    def overall_progress(self) -> float:
        if self.status == "done":
            return 1.0
        if not self.adapters:
            return 0.0
        done_before = sum(self._adapter_weights[: self.current_adapter_idx])
        cur_w = (
            self._adapter_weights[self.current_adapter_idx]
            if self.current_adapter_idx < len(self._adapter_weights)
            else 0.0
        )
        return max(0.0, min(1.0, (done_before + cur_w * self._adapter_fraction_done()) / self._total_weight))

    def estimate_etas(self) -> tuple[float | None, float | None]:
        """Return `(stage_eta_s, total_eta_s)` using measured stage rate + overall weighted fallback."""
        now = time.monotonic()
        elapsed_stage = max(0.0, now - self.stage_started_mono)
        elapsed_total = max(0.0, now - self.started_mono)

        stage_eta: float | None = None
        if self.current_total > 0 and self.current_step > 0 and self.current_step < self.current_total:
            avg_per_step = elapsed_stage / self.current_step
            stage_eta = max(0.0, avg_per_step * (self.current_total - self.current_step))
        elif self.current_total > 0 and self.current_step == 0 and self.current_adapter:
            prof = _adapter_profile(self.current_adapter, self.current_skip_memorize)
            prior = DEFAULT_UNIT_SECONDS.get((prof, self.current_stage), 2.5)
            if self.current_stage == "probes" and self._probe_speedup > 1:
                prior = prior / self._probe_speedup
            stage_eta = max(0.0, prior * self.current_total - elapsed_stage)
        elif self.current_step >= self.current_total:
            stage_eta = 0.0

        pct = self.overall_progress()
        total_eta: float | None = None
        if self.status == "done":
            total_eta = 0.0
        elif pct >= 0.03 and elapsed_total >= 1.0:
            rate_eta = elapsed_total * (1.0 - pct) / max(pct, 1e-4)
            total_eta = max(rate_eta, stage_eta or 0.0)
        elif stage_eta is not None:
            # Blend prior stage duration with current stage ETA early in run
            prof = _adapter_profile(self.current_adapter or "baseline", self.current_skip_memorize)
            rem_ratio = max(0.0, 1.0 - pct)
            base_stage_w = max(0.05, self._stage_weights(self.current_adapter or "baseline", self.current_skip_memorize).get(self.current_stage, 0.25))
            if prof == "baseline":
                total_eta = max(stage_eta, rem_ratio * 95.0)
            else:
                total_eta = max(stage_eta, stage_eta / base_stage_w * rem_ratio)
        return stage_eta, total_eta

    def begin_adapter(self, idx: int, name: str, *, skip_memorize: bool = False) -> None:
        with self._lock:
            self._close_stage_bar()
            self.current_adapter_idx = idx
            self.current_adapter = name
            self.current_skip_memorize = skip_memorize
            self.current_stage = "starting"
            self.current_step = 0
            self.current_total = 1
            self.stage_completed_fraction = 0.0
            self.stage_started_mono = time.monotonic()
            self.current_detail = f"启动 {name}"
            self.emit(force=True)

    def begin_stage(self, stage: str, total: int, detail: str = "") -> None:
        with self._lock:
            self._close_stage_bar()
            self.current_stage = stage
            self.current_total = max(1, int(total))
            self.current_step = 0
            self.stage_completed_fraction = 0.0
            self.stage_started_mono = time.monotonic()
            self.current_detail = detail or STAGE_LABELS.get(stage, stage)
            if self.enable_tqdm and _tqdm_cls is not None:
                pos = 1 if self._overall_bar is not None else 0
                label = f"{self.current_adapter} · {STAGE_LABELS.get(stage, stage)}"
                self._stage_bar = _tqdm_cls(
                    total=self.current_total,
                    desc=label,
                    position=pos,
                    leave=False,
                    dynamic_ncols=True,
                )
                self._stage_bar_total = self.current_total
            self.emit(force=True)

    def update_stage(self, completed: int, *, total: int | None = None, detail: str = "") -> None:
        with self._lock:
            if total is not None and total > 0:
                self.current_total = int(total)
                if self._stage_bar is not None and self._stage_bar.total != self.current_total:
                    self._stage_bar.total = self.current_total
                    self._stage_bar.refresh()
            prev_step = self.current_step
            clamped = max(0, min(self.current_total, int(completed)))
            delta = clamped - prev_step
            self.current_step = clamped
            self.stage_completed_fraction = clamped / max(1, self.current_total)
            if detail:
                self.current_detail = detail
            if self._stage_bar is not None and delta > 0:
                self._stage_bar.update(delta)
                if detail:
                    self._stage_bar.set_postfix_str(detail[:42], refresh=False)
            self.emit(force=(prev_step == 0 or clamped == self.current_total))

    def finish_stage(self, detail: str = "") -> None:
        with self._lock:
            self.update_stage(self.current_total, detail=detail or "完成")
            if self.current_adapter:
                self._stage_durations[(self.current_adapter, self.current_stage)] = max(
                    0.0, time.monotonic() - self.stage_started_mono
                )
            self._close_stage_bar()

    def build_memorize_callback(self, total_sessions: int) -> ProgressCallback:
        """Return a callback accepted by adapter `.memorize(..., progress_cb=...)`."""

        def _cb(event: dict[str, Any]) -> None:
            done = int(event.get("completed_sessions") or event.get("completed") or 0)
            tot = int(event.get("total_sessions") or event.get("total") or total_sessions or 1)
            msg = str(event.get("detail") or "").strip()
            self.update_stage(done, total=tot, detail=msg)

        return _cb

    def build_payload(self, *, summary: str = "", error: str = "") -> dict[str, Any]:
        stage_eta, total_eta = self.estimate_etas()
        pct = self.overall_progress()
        elapsed_s = max(0.0, time.monotonic() - self.started_mono)
        return {
            "schema_version": 1,
            "pid": os.getpid(),
            "title": self.run_title,
            "status": self.status,
            "started_at": self.started_at,
            "updated_at": time.time(),
            "elapsed_s": round(elapsed_s, 1),
            "overall_pct": round(pct * 100.0, 1),
            "eta_s": round(total_eta, 1) if total_eta is not None else None,
            "stage_eta_s": round(stage_eta, 1) if stage_eta is not None else None,
            "adapter": self.current_adapter,
            "adapter_idx": self.current_adapter_idx + 1 if self.adapters else 0,
            "adapter_total": len(self.adapters),
            "adapters": list(self.adapters),
            "stage": self.current_stage,
            "stage_label": STAGE_LABELS.get(self.current_stage, self.current_stage),
            "current": self.current_step,
            "total": self.current_total,
            "stage_pct": round(self.stage_completed_fraction * 100.0, 1),
            "detail": self.current_detail,
            "summary": summary,
            "error": error,
        }

    def emit(self, *, force: bool = False, summary: str = "", error: str = "") -> None:
        with self._lock:
            now = time.monotonic()
            if not force and (now - self._last_emit_mono) < 0.25:
                return
            self._last_emit_mono = now

            pct = self.overall_progress()
            if self._overall_bar is not None:
                target = min(100, int(round(pct * 100.0)))
                if target > self._overall_bar.n:
                    self._overall_bar.update(target - self._overall_bar.n)
                postfix = f"{self.current_adapter} · {STAGE_LABELS.get(self.current_stage, self.current_stage)}"
                if self.current_total > 1:
                    postfix += f" {self.current_step}/{self.current_total}"
                self._overall_bar.set_postfix_str(postfix[:48], refresh=True)

            if self.progress_file is not None:
                try:
                    write_progress_snapshot(self.progress_file, self.build_payload(summary=summary, error=error))
                except OSError:
                    pass

    def close(self, *, status: str = "done", summary: str = "", error: str = "") -> None:
        self._hb_stop.set()
        if self._hb_thread is not None and self._hb_thread.is_alive():
            self._hb_thread.join(timeout=1.0)
        with self._lock:
            self.status = status
            if status == "done":
                self.current_stage = "done"
                self.stage_completed_fraction = 1.0
            self._close_stage_bar()
            if self._overall_bar is not None:
                try:
                    if status == "done" and self._overall_bar.n < 100:
                        self._overall_bar.update(100 - self._overall_bar.n)
                    self._overall_bar.close()
                except Exception:
                    pass
                self._overall_bar = None
            if self.progress_file is not None:
                try:
                    write_progress_snapshot(self.progress_file, self.build_payload(summary=summary, error=error))
                except OSError:
                    pass


def launch_overlay_process(
    progress_file: Path,
    *,
    style: str | None = None,
    theme: str | None = None,
    layout: str | None = None,
    gif: Path | None = None,
) -> subprocess.Popen[Any] | None:
    """Spawn detached Catime-style Windows overlay watching `progress_file`."""
    if os.name != "nt":
        return None
    overlay_script = Path(__file__).resolve().with_name("bench_overlay.py")
    if not overlay_script.is_file():
        return None
    cmd = [sys.executable, str(overlay_script), "--watch", str(progress_file), "--parent-pid", str(os.getpid())]
    if style:
        cmd.extend(["--style", style])
    if theme:
        cmd.extend(["--theme", theme])
    if layout:
        cmd.extend(["--layout", layout])
    if gif is not None:
        cmd.extend(["--gif", str(gif)])
    creationflags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    return subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=creationflags,
    )


def run_wrapped_command(
    cmd: list[str],
    *,
    title: str = "Task Pipeline",
    stage_label: str = "执行中",
    progress_file: Path = DEFAULT_PROGRESS_FILE,
    expected_seconds: float | None = None,
) -> int:
    """Execute any shell/Python command while emitting live heartbeats to `progress_file`."""
    import math

    tracker = EvalProgressTracker(
        [title],
        progress_file=progress_file,
        run_title=title,
        enable_tqdm=False,
    )
    tracker.begin_adapter(0, title)
    total_units = max(1, int(expected_seconds)) if expected_seconds else 100
    tracker.begin_stage("probes", total_units, detail=stage_label)
    t0 = time.monotonic()
    stop_evt = threading.Event()

    def _tick() -> None:
        while not stop_evt.wait(1.0):
            elapsed = time.monotonic() - t0
            if expected_seconds and expected_seconds > 0:
                step = min(total_units - 1, int(elapsed))
            else:
                step = min(92, int(round(92.0 * (1.0 - math.exp(-elapsed / 45.0)))))
            tracker.update_stage(step, detail=stage_label)

    t_thread = threading.Thread(target=_tick, daemon=True)
    t_thread.start()
    try:
        res = subprocess.run(cmd)
        stop_evt.set()
        t_thread.join(timeout=1.0)
        if res.returncode == 0:
            tracker.close(status="done", summary=f"{title} 通过")
        else:
            tracker.close(status="failed", error=f"exit code {res.returncode}")
        return int(res.returncode)
    except KeyboardInterrupt:
        stop_evt.set()
        tracker.close(status="interrupted", error="Interrupted by user")
        return 130
    except BaseException as exc:
        stop_evt.set()
        tracker.close(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Progress telemetry helper / generic command wrapper for bench_overlay.")
    ap.add_argument("--progress-file", type=Path, default=DEFAULT_PROGRESS_FILE)
    ap.add_argument("--title", default="Task Pipeline")
    ap.add_argument("--stage", default="执行中")
    ap.add_argument("--expected-seconds", type=float, default=None)
    ap.add_argument("--pulse", type=float, default=None, help="Emit a N-second simulated progress pulse to wake overlay")
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="Command after `--` when wrapping external tools")
    ns = ap.parse_args()

    if ns.pulse is not None:
        dur = max(1.0, float(ns.pulse))
        tr = EvalProgressTracker(["pulse"], progress_file=ns.progress_file, enable_tqdm=False)
        tr.begin_adapter(0, "demo-pulse")
        tr.begin_stage("probes", 20, detail="跨桌面自动弹窗演示")
        for i in range(1, 21):
            time.sleep(dur / 20.0)
            tr.update_stage(i, detail=f"step {i}/20")
        tr.close(status="done", summary="联动成功!")
        raise SystemExit(0)

    wrapped = list(ns.cmd)
    if wrapped and wrapped[0] == "--":
        wrapped = wrapped[1:]
    if not wrapped:
        ap.error("Provide --pulse SECONDS or `-- <command...>`")
    raise SystemExit(
        run_wrapped_command(
            wrapped,
            title=ns.title,
            stage_label=ns.stage,
            progress_file=ns.progress_file,
            expected_seconds=ns.expected_seconds,
        )
    )
