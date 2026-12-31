"""Per-adapter Epoch manifest, SHA-256 chain validation, and isolated DB snapshots."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

PERSISTENT_ADAPTERS = frozenset({"memu", "memu-py", "hindsight", "mem0", "lcm-x", "mirix", "memsearch"})


def canonical_sessions_sha256(sessions: list[dict[str, Any]]) -> str:
    """Deterministic SHA-256 over canonical session sequence (order + content)."""
    canonical = [
        {
            "epoch": int(s.get("epoch", 0)),
            "topic": s.get("topic"),
            "bucket": s.get("bucket"),
            "node_id": s.get("node_id"),
            "simulated_timestamp": s.get("simulated_timestamp"),
            "messages": s.get("messages"),
        }
        for s in sessions
    ]
    raw = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def extract_bundle_epochs(bundle: dict[str, Any]) -> list[dict[str, Any]]:
    """Return ordered epoch descriptors with delta and cumulative SHA-256 digests."""
    declared = (bundle.get("mix_plan") or {}).get("epochs")
    if isinstance(declared, list) and declared:
        return [dict(item) for item in sorted(declared, key=lambda x: int(x["epoch"]))]

    sessions = bundle.get("sessions") or []
    probes = bundle.get("probes") or []
    epochs_present = sorted({int(s.get("epoch", 0)) for s in sessions} | {0})
    out: list[dict[str, Any]] = []
    cum_sessions: list[dict[str, Any]] = []
    cum_probes = 0
    for ep in epochs_present:
        delta = [s for s in sessions if int(s.get("epoch", 0)) == ep]
        ep_probes = [p for p in probes if int(p.get("epoch", 0)) == ep]
        start_idx = len(cum_sessions) + 1
        cum_sessions.extend(delta)
        cum_probes += len(ep_probes)
        out.append({
            "epoch": ep,
            "sessions_count": len(delta),
            "cumulative_sessions_count": len(cum_sessions),
            "rubrics_count": sum(1 for s in delta if s.get("bucket") == "rubrics"),
            "no_rubrics_count": sum(1 for s in delta if s.get("bucket") == "no-rubrics"),
            "probes_count": len(ep_probes),
            "cumulative_probes_count": cum_probes,
            "session_index_range": [start_idx, len(cum_sessions)] if delta else None,
            "delta_sessions_sha256": canonical_sessions_sha256(delta),
            "cumulative_sessions_sha256": canonical_sessions_sha256(cum_sessions),
        })
    return out


def slice_bundle_to_epoch(bundle: dict[str, Any], target_epoch: int) -> dict[str, Any]:
    """Return a bundle view containing only sessions & probes with `epoch <= target_epoch`."""
    all_epochs = extract_bundle_epochs(bundle)
    max_ep = max((int(e["epoch"]) for e in all_epochs), default=0)
    if target_epoch >= max_ep and all(int(s.get("epoch", 0)) <= target_epoch for s in bundle.get("sessions", [])):
        return bundle

    sessions = [s for s in bundle.get("sessions", []) if int(s.get("epoch", 0)) <= target_epoch]
    max_sess_idx = max((int(s.get("session_index", i + 1)) for i, s in enumerate(sessions)), default=0)
    probes = [
        p
        for p in bundle.get("probes", [])
        if int(p.get("epoch", 0)) <= target_epoch and int(p.get("after_replay_session", 0)) <= max_sess_idx
    ]
    mix = dict(bundle.get("mix_plan") or {})
    topics = list(mix.get("topics") or bundle.get("topics") or [])
    by_topic: dict[str, dict[str, int]] = {}
    for t in topics:
        r_ids = {s["node_id"] for s in sessions if s.get("topic") == t and s.get("bucket") == "rubrics"}
        nr_ids = {s["node_id"] for s in sessions if s.get("topic") == t and s.get("bucket") == "no-rubrics"}
        by_topic[t] = {
            "rubrics": len(r_ids),
            "no_rubrics": len(nr_ids),
            "probes": sum(1 for p in probes if p.get("topic") == t),
        }
    mix["epochs"] = [e for e in all_epochs if int(e["epoch"]) <= target_epoch]
    mix["latest_epoch"] = target_epoch
    mix["pool_counts"] = {
        "total_sessions": len(sessions),
        "total_rubrics": sum(v["rubrics"] for v in by_topic.values()),
        "total_no_rubrics": sum(v["no_rubrics"] for v in by_topic.values()),
        "by_topic": by_topic,
    }
    if "schedule" in mix:
        mix["schedule"] = [item for item in mix["schedule"] if int(item.get("epoch", 0)) <= target_epoch]

    out = dict(bundle)
    out["sessions"] = sessions
    out["probes"] = probes
    out["mix_plan"] = mix
    return out


def adapter_config_fingerprint(adapter_name: str, cfg: dict[str, Any]) -> str:
    """Hash memorize-affecting configuration per adapter (retrieval budget/top_k excluded)."""
    payload = {"adapter": adapter_name, **cfg}
    raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def pg0_instance_dir(database_url: str) -> Path | None:
    """Return local `~/.pg0/instances/<name>` directory for `pg0://...` URLs."""
    url = (database_url or "").strip()
    if url == "pg0" or url.startswith("pg0?"):
        inst = "hindsight"
    elif url.startswith("pg0://"):
        rest = url[6:].split("?", 1)[0]
        if "@" in rest:
            rest = rest.rsplit("@", 1)[1]
        inst = rest.split(":", 1)[0].strip() or "hindsight"
    else:
        return None
    return Path.home() / ".pg0" / "instances" / inst


@dataclass
class SnapshotTarget:
    """On-disk persistent storage location for a single adapter."""

    kind: str  # "sqlite_file" | "dir" | "external"
    live_path: Path | None
    extra_files: tuple[Path, ...] = ()

    def exists_nonempty(self) -> bool:
        if self.kind == "external" or self.live_path is None:
            return self.kind == "external"
        if self.kind == "sqlite_file":
            return self.live_path.is_file() and self.live_path.stat().st_size > 0
        return self.live_path.is_dir() and any(self.live_path.iterdir())


def _hash_path_tree(path: Path) -> str:
    h = hashlib.sha256()
    if path.is_file():
        h.update(path.name.encode("utf-8"))
        h.update(str(path.stat().st_size).encode("ascii"))
        return h.hexdigest()
    if path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.is_file():
                rel = p.relative_to(path).as_posix()
                h.update(rel.encode("utf-8"))
                h.update(str(p.stat().st_size).encode("ascii"))
    return h.hexdigest()


def _copy_target_into(target: SnapshotTarget, dest_dir: Path) -> str:
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    dest_dir.mkdir(parents=True, exist_ok=True)
    if target.kind == "external" or target.live_path is None:
        (dest_dir / "EXTERNAL_DB.txt").write_text("external-db\n", encoding="utf-8")
        return "external"
    if not target.exists_nonempty():
        raise FileNotFoundError(f"Live store missing or empty for snapshot: {target.live_path}")

    if target.kind == "sqlite_file":
        shutil.copy2(target.live_path, dest_dir / target.live_path.name)
        for ef in target.extra_files:
            if ef.is_file():
                shutil.copy2(ef, dest_dir / ef.name)
    elif target.kind == "dir":
        shutil.copytree(target.live_path, dest_dir / "store", dirs_exist_ok=True)
    else:
        raise ValueError(f"Unknown snapshot kind: {target.kind!r}")
    return _hash_path_tree(dest_dir)


def _restore_target_from(snap_dir: Path, target: SnapshotTarget) -> None:
    if target.kind == "external" or target.live_path is None:
        return
    if not snap_dir.is_dir():
        raise FileNotFoundError(f"Missing snapshot directory: {snap_dir}")
    if target.kind == "sqlite_file":
        src = snap_dir / target.live_path.name
        if not src.is_file():
            raise FileNotFoundError(f"Missing snapshot sqlite file: {src}")
        target.live_path.parent.mkdir(parents=True, exist_ok=True)
        for sidecar in (Path(f"{target.live_path}-wal"), Path(f"{target.live_path}-shm")):
            if sidecar.exists():
                sidecar.unlink()
        shutil.copy2(src, target.live_path)
        for ef in target.extra_files:
            src_ef = snap_dir / ef.name
            if src_ef.is_file():
                shutil.copy2(src_ef, ef)
    elif target.kind == "dir":
        src_dir = snap_dir / "store"
        if not src_dir.is_dir():
            raise FileNotFoundError(f"Missing snapshot store dir: {src_dir}")
        if target.live_path.exists():
            shutil.rmtree(target.live_path)
        target.live_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_dir, target.live_path, dirs_exist_ok=True)


@dataclass
class EpochExecutionPlan:
    action: str  # "fresh" | "append" | "reuse" | "blocked_dirty"
    built_epoch: int | None
    target_epoch: int
    delta_sessions: list[dict[str, Any]]
    fresh_db: bool
    restore_epoch: int | None = None
    dirty_reason: str | None = None


class EpochManifestManager:
    """Reads/writes `<run-dir>/epoch_manifest.json` and coordinates safe per-adapter snapshots."""

    MANIFEST_NAME = "epoch_manifest.json"

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = Path(run_dir)
        self.path = self.run_dir / self.MANIFEST_NAME
        self.data = self._load()

    def _load(self) -> dict[str, Any]:
        if self.path.is_file():
            try:
                loaded = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    loaded.setdefault("schema_version", 1)
                    loaded.setdefault("adapters", {})
                    return loaded
            except (OSError, json.JSONDecodeError):
                pass
        return {"schema_version": 1, "adapters": {}}

    def save(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        tmp = self.run_dir / f".{self.MANIFEST_NAME}.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
        os.replace(tmp, self.path)

    def get_adapter_state(self, adapter_name: str) -> dict[str, Any] | None:
        raw = self.data.get("adapters", {}).get(adapter_name)
        return raw if isinstance(raw, dict) else None

    def mark_dirty(self, adapter_name: str, reason: str, *, config_fingerprint: str | None = None) -> None:
        adapters = self.data.setdefault("adapters", {})
        cur = dict(adapters.get(adapter_name) or {"adapter": adapter_name, "epochs": {}})
        cur["dirty"] = True
        cur["dirty_reason"] = reason
        if config_fingerprint:
            cur["dirty_config_fingerprint"] = config_fingerprint
        cur["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S %z")
        adapters[adapter_name] = cur
        self.save()

    def plan_adapter(
        self,
        adapter_name: str,
        *,
        epoch_mode: str,
        target_epoch: int,
        bundle: dict[str, Any],
        config_fingerprint: str,
        target: SnapshotTarget,
        rebuild_dirty: bool = False,
    ) -> EpochExecutionPlan:
        all_sessions = bundle.get("sessions") or []
        bundle_epochs = {int(e["epoch"]): e for e in extract_bundle_epochs(bundle)}
        sessions_upto_target = [s for s in all_sessions if int(s.get("epoch", 0)) <= target_epoch]

        if epoch_mode == "fresh":
            return EpochExecutionPlan(
                action="fresh",
                built_epoch=None,
                target_epoch=target_epoch,
                delta_sessions=sessions_upto_target,
                fresh_db=True,
            )

        if epoch_mode == "skip":
            return EpochExecutionPlan(
                action="reuse",
                built_epoch=None,
                target_epoch=target_epoch,
                delta_sessions=[],
                fresh_db=False,
            )

        # epoch_mode == "incremental"
        st = self.get_adapter_state(adapter_name)
        if st is None:
            reason = "尚无 epoch_manifest 记录，无法接续增量"
            if rebuild_dirty:
                return EpochExecutionPlan(
                    action="fresh",
                    built_epoch=None,
                    target_epoch=target_epoch,
                    delta_sessions=sessions_upto_target,
                    fresh_db=True,
                    dirty_reason=reason,
                )
            self.mark_dirty(adapter_name, reason, config_fingerprint=config_fingerprint)
            return EpochExecutionPlan(
                action="blocked_dirty",
                built_epoch=None,
                target_epoch=target_epoch,
                delta_sessions=[],
                fresh_db=False,
                dirty_reason=reason,
            )

        if st.get("dirty"):
            reason = f"该库已标记 dirty: {st.get('dirty_reason') or 'unknown'}"
            if rebuild_dirty:
                return EpochExecutionPlan(
                    action="fresh",
                    built_epoch=None,
                    target_epoch=target_epoch,
                    delta_sessions=sessions_upto_target,
                    fresh_db=True,
                    dirty_reason=reason,
                )
            return EpochExecutionPlan(
                action="blocked_dirty",
                built_epoch=st.get("built_epoch"),
                target_epoch=target_epoch,
                delta_sessions=[],
                fresh_db=False,
                dirty_reason=reason,
            )

        built_ep = st.get("built_epoch")
        if not isinstance(built_ep, int) or built_ep < 0:
            reason = f"built_epoch 无效 ({built_ep!r})"
            return self._handle_mismatch(adapter_name, reason, config_fingerprint, target_epoch, sessions_upto_target, rebuild_dirty)

        if st.get("config_fingerprint") != config_fingerprint:
            reason = (
                f"memorize 配置指纹已变 ({str(st.get('config_fingerprint'))[:12]} -> {config_fingerprint[:12]})，"
                "需单库重跑以保持提取策略/向量一致"
            )
            return self._handle_mismatch(adapter_name, reason, config_fingerprint, target_epoch, sessions_upto_target, rebuild_dirty)

        if built_ep > target_epoch:
            snap_info = (st.get("epochs") or {}).get(str(target_epoch))
            bundle_ep_info = bundle_epochs.get(target_epoch)
            if (
                snap_info
                and bundle_ep_info
                and snap_info.get("cumulative_sessions_sha256") == bundle_ep_info.get("cumulative_sessions_sha256")
                and snap_info.get("snapshot_rel")
                and (self.run_dir / snap_info["snapshot_rel"]).is_dir()
            ):
                return EpochExecutionPlan(
                    action="reuse",
                    built_epoch=target_epoch,
                    target_epoch=target_epoch,
                    delta_sessions=[],
                    fresh_db=False,
                    restore_epoch=target_epoch,
                )
            reason = f"库版本 epoch={built_ep} 高于目标 epoch={target_epoch}，且缺少对应回溯快照"
            return self._handle_mismatch(adapter_name, reason, config_fingerprint, target_epoch, sessions_upto_target, rebuild_dirty)

        ep_rec = (st.get("epochs") or {}).get(str(built_ep))
        bundle_ep = bundle_epochs.get(built_ep)
        if not ep_rec or not bundle_ep:
            reason = f"manifest 或数据集中缺少 epoch={built_ep} 摘要"
            return self._handle_mismatch(adapter_name, reason, config_fingerprint, target_epoch, sessions_upto_target, rebuild_dirty)

        recorded_sha = ep_rec.get("cumulative_sessions_sha256")
        expected_sha = bundle_ep.get("cumulative_sessions_sha256")
        if recorded_sha != expected_sha:
            reason = (
                f"Epoch 0..{built_ep} 历史数据哈希已改变 "
                f"({str(recorded_sha)[:12]} != {str(expected_sha)[:12]})，必须单库或整库重跑"
            )
            return self._handle_mismatch(adapter_name, reason, config_fingerprint, target_epoch, sessions_upto_target, rebuild_dirty)

        snap_rel = ep_rec.get("snapshot_rel")
        has_snap = bool(snap_rel and (self.run_dir / snap_rel).is_dir())
        if not has_snap and not target.exists_nonempty():
            reason = f"epoch={built_ep} 快照与本地存储均不存在，无法增量接续"
            return self._handle_mismatch(adapter_name, reason, config_fingerprint, target_epoch, sessions_upto_target, rebuild_dirty)

        if built_ep == target_epoch:
            return EpochExecutionPlan(
                action="reuse",
                built_epoch=built_ep,
                target_epoch=target_epoch,
                delta_sessions=[],
                fresh_db=False,
                restore_epoch=built_ep if has_snap else None,
            )

        delta = [s for s in sessions_upto_target if built_ep < int(s.get("epoch", 0)) <= target_epoch]
        return EpochExecutionPlan(
            action="append",
            built_epoch=built_ep,
            target_epoch=target_epoch,
            delta_sessions=delta,
            fresh_db=False,
            restore_epoch=built_ep if has_snap else None,
        )

    def _handle_mismatch(
        self,
        adapter_name: str,
        reason: str,
        config_fingerprint: str,
        target_epoch: int,
        sessions_upto_target: list[dict[str, Any]],
        rebuild_dirty: bool,
    ) -> EpochExecutionPlan:
        if rebuild_dirty:
            return EpochExecutionPlan(
                action="fresh",
                built_epoch=None,
                target_epoch=target_epoch,
                delta_sessions=sessions_upto_target,
                fresh_db=True,
                dirty_reason=reason,
            )
        self.mark_dirty(adapter_name, reason, config_fingerprint=config_fingerprint)
        return EpochExecutionPlan(
            action="blocked_dirty",
            built_epoch=None,
            target_epoch=target_epoch,
            delta_sessions=[],
            fresh_db=False,
            dirty_reason=reason,
        )

    def restore_epoch_snapshot(self, adapter_name: str, epoch: int, target: SnapshotTarget) -> None:
        st = self.get_adapter_state(adapter_name)
        ep_rec = ((st or {}).get("epochs") or {}).get(str(epoch)) or {}
        snap_rel = ep_rec.get("snapshot_rel")
        if not snap_rel:
            raise FileNotFoundError(f"No snapshot path recorded for {adapter_name} epoch={epoch}")
        _restore_target_from(self.run_dir / snap_rel, target)

    def record_epoch_success(
        self,
        adapter_name: str,
        *,
        target_epoch: int,
        bundle: dict[str, Any],
        config_fingerprint: str,
        config_summary: dict[str, Any],
        target: SnapshotTarget,
        memorize_info: dict[str, Any],
        append_from_epoch: int | None = None,
    ) -> dict[str, Any]:
        """Save clean snapshot for `target_epoch` and commit clean manifest state."""
        snap_rel = f"snapshots/epoch_{target_epoch}/{adapter_name}"
        snap_sha = _copy_target_into(target, self.run_dir / snap_rel)

        all_epochs = {int(e["epoch"]): e for e in extract_bundle_epochs(bundle)}
        ep_meta = all_epochs.get(target_epoch) or {}

        adapters = self.data.setdefault("adapters", {})
        prev_state = dict(adapters.get(adapter_name) or {})
        epochs_map: dict[str, Any] = dict(prev_state.get("epochs") or {}) if append_from_epoch is not None else {}

        # Backfill intermediate epoch hashes if appending across multiple epochs at once.
        if append_from_epoch is not None:
            for ep_num, em in sorted(all_epochs.items()):
                if append_from_epoch < ep_num < target_epoch:
                    epochs_map[str(ep_num)] = {
                        "epoch": ep_num,
                        "sessions_count": em.get("sessions_count"),
                        "cumulative_sessions_count": em.get("cumulative_sessions_count"),
                        "delta_sessions_sha256": em.get("delta_sessions_sha256"),
                        "cumulative_sessions_sha256": em.get("cumulative_sessions_sha256"),
                        "merged_into_epoch": target_epoch,
                        "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
                    }

        epochs_map[str(target_epoch)] = {
            "epoch": target_epoch,
            "sessions_count": ep_meta.get("sessions_count"),
            "cumulative_sessions_count": ep_meta.get("cumulative_sessions_count"),
            "delta_sessions_sha256": ep_meta.get("delta_sessions_sha256"),
            "cumulative_sessions_sha256": ep_meta.get("cumulative_sessions_sha256"),
            "snapshot_rel": snap_rel,
            "snapshot_sha256": snap_sha,
            "memorize_latency_ms": float(memorize_info.get("latency_ms") or 0.0),
            "memorize_batches": int(memorize_info.get("batches") or 0),
            "sessions_ingested_in_step": int(memorize_info.get("sessions_ingested") or 0),
            "append_from_epoch": append_from_epoch,
            "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        }

        state = {
            "adapter": adapter_name,
            "config_fingerprint": config_fingerprint,
            "config_summary": config_summary,
            "built_epoch": target_epoch,
            "cumulative_sessions_sha256": ep_meta.get("cumulative_sessions_sha256"),
            "dirty": False,
            "dirty_reason": None,
            "epochs": epochs_map,
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        }
        adapters[adapter_name] = state
        self.data["bundle_preset"] = bundle.get("preset", "unified_multi_topic")
        self.save()
        return state
