"""Conservative recovery decisions; never infer not-sent from a missing response."""

import time

from repoagent.execution.usage_store import UsageStore
from repoagent.models.base import configuration_id
from repoagent.models.factory import create_adapter

PROTOCOL_VERSION = "controlled-execution-v41-unified-thinking"


class RecoveryCoordinator:
    def __init__(
        self, checkpoints, conversations, verify_workspace, *,
        extensions_fingerprint, model_snapshot, usage_path,
    ):
        self.checkpoints = checkpoints
        self.conversations = conversations
        self.verify_workspace = verify_workspace
        self.extensions_fingerprint = extensions_fingerprint
        self.model_snapshot = model_snapshot
        self.usage_path = usage_path

    def inspect(self, job):
        saved = self.checkpoints.load(job["id"])
        if not saved:
            return None, "checkpoint_unavailable"
        if job.get("cancel_requested"):
            return None, "cancelled"
        if saved["execution_version"] != PROTOCOL_VERSION:
            return None, "checkpoint_version_mismatch"
        if time.time() < saved["saved_wall"] - 2:
            return None, "checkpoint_clock_changed"
        if saved["deadline_at"] is not None and time.time() >= saved["deadline_at"]:
            return None, "checkpoint_expired"
        if saved["phase"] == "execution_failed":
            return None, "checkpoint_execution_failed"
        if saved["phase"] == "context_compacting" and (not saved.get("pressure_pending") or (saved.get("pending_response") or {}).get("kind") != "summary"):
            return None, "context_compaction_uncommitted"
        if saved.get("extensions_fingerprint") != self.extensions_fingerprint:
            return None, "checkpoint_extensions_mismatch"
        if saved["phase"] == "tool_inflight":
            return None, "source_operation_unsettled"
        session = self.conversations.get_session(job["session_id"])
        if session["head"] != job["id"]:
            return None, "stale_session_parent"
        self.verify_workspace(session)
        if saved["query"]["workspace"] != session["workspace"]:
            return None, "workspace_version_conflict"
        if not job["simulated"]:
            adapter = create_adapter(self.model_snapshot.create_config()).with_native_thinking(job["policy"]["native_thinking"])
            if configuration_id(adapter.configuration) != saved["session"]["generation_id"]:
                return None, "checkpoint_configuration_mismatch"
            ledger = UsageStore(self.usage_path)
            ledger.release_reserved_task(saved["task_id"])
            usage = ledger.summary(saved["task_id"])
            if usage["unresolved_requests"] or usage["halted"] or saved["session"]["halted"]:
                return None, "checkpoint_usage_unknown"
            if usage["unique_requests"] != saved["usage"]["model_requests"]:
                return None, "checkpoint_response_unavailable"
        return saved, None

    def resume_eligible(self, resume):
        with self.conversations.connect() as db:
            rows = db.execute("SELECT id FROM turns WHERE json_extract(job,'$.state')='interrupted' ORDER BY sequence").fetchall()
        for (identifier,) in rows:
            try:
                if resume(identifier)["state"] != "interrupted":
                    return
            except Exception:
                continue
