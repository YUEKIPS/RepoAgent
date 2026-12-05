"""单用户本地服务：全局仓库池内固定版本的持久会话。"""

import hashlib
import json
import threading
import time
from copy import deepcopy
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from repoagent import __version__
from repoagent.application.recovery import RecoveryCoordinator
from repoagent.application.runner import RunOutcome
from repoagent.application.task_lifecycle import TaskLifecycle
from repoagent.execution.checkpoints import CheckpointStore
from repoagent.execution.context.history import HistoryPolicy
from repoagent.execution.contracts import (
    ExecutionPolicy,
    Query,
    StrictModel,
    Workspace,
    origin_fields,
)
from repoagent.execution.limits import Limits
from repoagent.execution.model_session import ModelSession
from repoagent.execution.usage_store import UsageStore
from repoagent.graph_v3.memory import AdapterMemoryLLM, MemoryConfig
from repoagent.graph_v3.web_adapter import (
    GraphRepoSource,
    ensure_github_graph_snapshot,
    prepare_graph_source,
    read_graph_citation_source,
    run_graph_web_turn,
)
from repoagent.models.base import ModelServiceError
from repoagent.models.factory import create_adapter
from repoagent.models.mock import ScriptedModel
from repoagent.repositories.github import GitHubClient
from repoagent.repositories.sources import (
    GitHubSource,
    descriptor,
    offline_read,
)
from repoagent.repositories.store import RepositoryStore
from repoagent.repositories.text import DECODER_VERSION
from repoagent.repositories.tools import RepositoryTools
from repoagent.storage import DATA_VERSION
from repoagent.tools.store import read_text_block
from repoagent.web.conversations import ConversationStore, valid_id
from repoagent.web.errors import ServiceError
from repoagent.web.library import LibraryStore, logical_key
from repoagent.web.repositories import RepositoryManager, alias
from repoagent.web.streams import StreamBroker


class ChatInput(StrictModel):
    request_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    repository: str = Field(min_length=1, max_length=80)
    mode: Literal["agent", "baseline", "graph_v3"] = "agent"
    model_source: Literal["mock", "live"] | None = None
    question: str = Field(min_length=1, max_length=4000)
    log_text: str | None = Field(default=None, max_length=12000)
    limits: Limits = Field(default_factory=Limits)
    policy: ExecutionPolicy = Field(default_factory=ExecutionPolicy)
    session_id: str = Field(pattern=r"^[a-f0-9]{32}$")
    workspace_version: str = Field(pattern=r"^[a-f0-9]{64}$")
    parent_turn_id: str | None = Field(default=None, pattern=r"^[a-f0-9]{32}$")

    @model_validator(mode="after")
    def binding(self):
        if bool(self.session_id) != bool(self.workspace_version) or (
            not self.session_id and self.parent_turn_id
        ):
            raise ValueError("Incomplete conversation binding")
        return self


class NewSessionInput(StrictModel):
    repositories: list[str] = Field(min_length=1, max_length=8)
    request_id: str = Field(pattern=r"^[a-f0-9]{32}$")


class ModelSourceInput(StrictModel):
    model_source: Literal["mock", "live"]


class ChatService:
    """服务器固定快照/模型/用量记录位置；浏览器可设置每任务限额，不能提交路径/密钥。

    每轮创建独立模型执行，显式带入可见会话历史。会话请求由SQLite跨重启幂等；
    单活动任务；检查点在原预算内恢复，未知发送、过期及取消均不自动续跑。
    """

    def __init__(
        self,
        snapshots,
        output_dir,
        *,
        repos=None,
        graph_data_dir=None,
        model_dir=None,
        memory_model_dir=None,
        memory_embed_config=None,
        memory_embed_env_file=None,
        enriched=False,
        memory_config: MemoryConfig | None = None,
        memory_db=None,
        memory_model_snapshot=None,
        model_snapshot=None,
        usage_path=None,
        mock_responses=None,
        secrets=(),
        initial_model_source=None,
        github_client=None,
        repository_store=None,
    ):
        if model_snapshot is None and mock_responses is None:
            raise ValueError("Provide live configuration or mock script")
        self.extensions_fingerprint = "graph-v3-native"
        self.output_dir = Path(output_dir).resolve()
        self.graph_data_dir = (
            Path(graph_data_dir).resolve()
            if graph_data_dir is not None
            else (self.output_dir / "graph-v3").resolve()
        )
        self.model_dir = Path(model_dir).resolve() if model_dir is not None else None
        self.memory_model_dir = (
            Path(memory_model_dir).resolve() if memory_model_dir is not None else None
        )
        self.memory_embed_config = (
            Path(memory_embed_config).resolve() if memory_embed_config is not None else None
        )
        self.memory_embed_env_file = (
            Path(memory_embed_env_file).resolve() if memory_embed_env_file is not None else None
        )
        self.enriched = bool(enriched)
        self.memory_config = memory_config or MemoryConfig()
        self.memory_db = Path(memory_db).resolve() if memory_db is not None else None
        self.memory_model_snapshot = memory_model_snapshot

        raw_inputs: list[tuple[str, Path | GraphRepoSource, str]] = []
        for name, item in (snapshots or {}).items():
            raw_inputs.append((name, item if isinstance(item, GraphRepoSource) else Path(item), "HEAD"))
        for name, spec in (repos or {}).items():
            if name in {n for n, _, _ in raw_inputs}:
                raise ValueError(f"Duplicate repository alias: {name}")
            if isinstance(spec, tuple):
                repo_path, ref = spec
            else:
                repo_path, ref = spec, "HEAD"
            raw_inputs.append((name, Path(repo_path), ref))

        self.origin_paths = {
            name: (item.origin_path if isinstance(item, GraphRepoSource) else item.resolve())
            for name, item, _ in raw_inputs
            if (item.origin_path if isinstance(item, GraphRepoSource) else item) is not None
        }
        self._outside_snapshots(self.output_dir)
        self._outside_snapshots(self.graph_data_dir)
        self.usage_path = (
            Path(usage_path).resolve()
            if usage_path
            else self.output_dir / "token-usage.sqlite3"
        )
        if model_snapshot:
            self._outside_snapshots(self.usage_path)

        self.snapshots = {}
        self.manifests = {}
        self.graph_snapshots: dict[str, str] = {}
        for name, item, ref in raw_inputs:
            if isinstance(item, GraphRepoSource):
                source = item
            else:
                source = prepare_graph_source(
                    self.graph_data_dir,
                    name,
                    item,
                    ref=ref,
                    model_dir=self.model_dir,
                    enriched=self.enriched,
                )
            self.snapshots[name] = source
            self.manifests[name] = source.descriptor()
            self.graph_snapshots[name] = source.snapshot_id

        self.model_snapshot = model_snapshot
        self.mock_responses = deepcopy(mock_responses)
        self.secrets = tuple(s for s in secrets if s)
        self.lock = threading.Lock()
        self.model_sources = (["mock"] if mock_responses is not None else []) + (
            ["live"] if model_snapshot is not None else []
        )
        self.model_source = initial_model_source or (
            "live" if model_snapshot is not None else "mock"
        )
        if self.model_source not in self.model_sources:
            raise ValueError("Initial model source is unavailable")
        if model_snapshot:
            config = model_snapshot.create_config()
            # 先检查密钥/身份/旧账本；构造不会调用外部模型，重启复用同一批次。
            ModelSession(create_adapter(config), UsageStore(self.usage_path))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.conversations = ConversationStore(
            self.output_dir / "conversations.sqlite3"
        )
        self.conversations.recover()
        self.checkpoints = CheckpointStore(self.conversations)
        self.streams = StreamBroker()
        self.repository_store = repository_store or RepositoryStore(
            self.output_dir / "repositories"
        )
        self.tasks = TaskLifecycle(
            self.lock, self.conversations, self.checkpoints, self.repository_store,
            self.streams, clean=self._clean, export=self._export_task,
        )
        self.github_client = github_client or GitHubClient()
        self.repository_manager = RepositoryManager(
            self.repository_store,
            self.github_client,
            self._register_source,
            self._remove_source,
        )
        self._recover_repository_publications()
        self.library = LibraryStore(
            self.conversations, self.configuration()["repositories"]
        )
        self.repository_manager.on_result = self._organize_repository_result
        self._protect_pool_versions()
        self.recovery = RecoveryCoordinator(
            self.checkpoints, self.conversations, self._bound_manifest,
            extensions_fingerprint=self.extensions_fingerprint,
            model_snapshot=self.model_snapshot, usage_path=self.usage_path,
        )
        if self.checkpoints.auto_resume():
            self.recovery.resume_eligible(self.resume)

    @property
    def jobs(self):
        return self.tasks.jobs

    @property
    def events(self):
        return self.tasks.events

    @property
    def active(self):
        return self.tasks.active

    def _protect_pool_versions(self):
        with self.conversations.connect() as db:
            links = db.execute(
                "SELECT id,repository_key FROM pool_repositories"
            ).fetchall()
        catalog = self.configuration()["repositories"]
        for owner, key in links:
            for repo in catalog:
                if (
                    repo.get("source_kind") == "github_lazy"
                    and logical_key(repo) == key
                ):
                    self.repository_store.keep_version(
                        "pool-" + owner, repo["source_version_id"]
                    )

    def _organize_repository_result(self, command, result):
        if result.get("repository"):
            repo = next(
                r
                for r in self.configuration()["repositories"]
                if r["id"] == result["repository"]
            )
            self.library.register_result(repo)
            self._protect_pool_versions()

    def submit_repository(self, payload):
        from repoagent.web.repositories import RepositoryCommand

        command = RepositoryCommand.model_validate(payload)
        with self.lock:
            if command.action == "remove":
                raise ServiceError("use_repository_trash", 409)
            return self.repository_manager.submit(payload)

    def organization(self, kind, **filters):
        return self.library.list(kind, **filters)

    def manage_organization(self, payload):
        with self.lock:
            active = self.jobs.get(self.active, {}).get("session_id")
            with self.repository_store.connect() as db:
                repository_busy = bool(
                    db.execute(
                        "SELECT 1 FROM import_jobs WHERE state IN ('queued','running') LIMIT 1"
                    ).fetchone()
                )
            result = self.library.manage(
                payload, active, repository_busy
            )
            self._protect_pool_versions()
            return result

    def _register_source(self, source):
        with self.lock:
            prior = self.manifests.get(alias(source))
            if prior and origin_fields(prior) != origin_fields(source.descriptor()):
                raise ServiceError("repository_alias_conflict", 409)
            self.snapshots[alias(source)] = source
            self.manifests[alias(source)] = source.descriptor()

    def _remove_source(self, version):
        with self.lock:
            self.repository_store.remove_version(version)
            for name, source in list(self.snapshots.items()):
                if isinstance(source, GitHubSource) and source.version == version:
                    del self.snapshots[name]
                    del self.manifests[name]

    def _recover_repository_publications(self):
        # 先依据持久会话保留版本/结果，再处理已确认终态；未知状态保守保留。
        with self.conversations.connect() as db:
            sessions = db.execute("SELECT id,workspace FROM sessions").fetchall()
            turns = db.execute("SELECT id,job FROM turns").fetchall()
        available = {r["source_version_id"] for r in self.repository_store.versions()}
        # main已取得独占目录租约；进程重启后旧页面读取不可能仍持有内存字节。
        with self.repository_store.connect() as db:
            db.execute("DELETE FROM pins WHERE state='reading'")
            db.execute(
                "UPDATE fetch_states SET state='failed',error='interrupted_fetch' WHERE state='fetching'"
            )
        for owner, binding in sessions:
            for member in json.loads(binding)["repositories"]:
                version = member.get("source_version_id")
                if version in available:
                    self.repository_store.keep_version(owner, version)
        for owner, raw in turns:
            job = json.loads(raw)
            if job.get("state") == "finished":
                self.repository_store.finish_run(
                    owner,
                    published=bool(
                        job.get("result", {}).get("execution_status") == "SUCCEEDED"
                    )
                    if job.get("result")
                    else False,
                )

    def _outside_snapshots(self, path):
        resolved = path.resolve()
        roots = [
            root
            for root in getattr(self, "origin_paths", {}).values()
            if isinstance(root, Path)
        ] + [
            root
            for root in getattr(self, "snapshots", {}).values()
            if isinstance(root, Path)
        ]
        if any(resolved.is_relative_to(root) or root.is_relative_to(resolved) for root in roots):
            raise ValueError("Output and ledger must be separate from snapshots")

    def _clean(self, data):
        if isinstance(data, str):
            for secret in self.secrets:
                data = data.replace(secret, "[REDACTED]")
            return data
        if isinstance(data, dict):
            return {key: self._clean(value) for key, value in data.items()}
        if isinstance(data, list):
            return [self._clean(value) for value in data]
        return data

    def configuration(self):
        source = self.model_source
        simulated = source == "mock"
        config = self.model_snapshot.create_config() if not simulated else None
        limits = Limits()
        return {
            "release": __version__,
            "data_version": DATA_VERSION,
            "storage_namespace": DATA_VERSION + ":" + hashlib.sha256(str(self.output_dir).encode()).hexdigest()[:16],
            "auto_resume": self.checkpoints.auto_resume() if hasattr(self, "checkpoints") else False,
            "streaming": True,
            "simulated": simulated,
            "model_source": source,
            "model_sources": list(self.model_sources),
            "model": config.model if config else "scripted-mock-v1",
            "repositories": [
                {
                    "id": name,
                    "commit": m.commit,
                    "state": m.state,
                    **origin_fields(m),
                    **(
                        {
                            "name": m.source,
                            "repository_id": self.repository_store.revision(
                                m.source_version_id
                            )["repository_id"],
                            "text_profile": self.repository_store.text_profile(
                                m.source_version_id
                            ),
                            "text_decoder": self.repository_store.text_decoder(
                                m.source_version_id
                            ),
                            "coverage": descriptor(self.snapshots[name]).coverage,
                            "ref": self.repository_store.revision(m.source_version_id)[
                                "ref"
                            ],
                        }
                        if isinstance(self.snapshots[name], GitHubSource)
                        else {}
                    ),
                }
                for name, m in self.manifests.items()
            ],
            "repository_cache": self.repository_store.stats(),
            "text_decoder_version": DECODER_VERSION,
            "github_auth": self.github_client.authentication_status,
            "account_source": "API account associated with the configured local key"
            if not simulated
            else None,
            "model_capabilities": config.capabilities.model_dump() if config else None,
            "thinking_options": config.capabilities.selections()
            if config
            else ["default"],
            "engine": "graph_v3",
            "memory": {
                "mode": self.memory_config.mode,
                "scope": self.memory_config.scope,
                "top_k": self.memory_config.top_k,
                "update": self.memory_config.update,
            },
            "single_turn": False,
            "conversation_schema": "conversation-v3",
            "repository_pool": True,
            "workspace_support": True,
            "max_workspace_repositories": 1,
            "active_task": self.active,
            "history_policy": HistoryPolicy.configuration(),
            "limits": {
                "model_requests": limits.max_model_requests,
                "tool_calls": limits.max_tool_calls,
                "seconds": limits.deadline_seconds,
                "input_estimate": limits.max_input_estimate,
                "output_estimate": limits.max_output_estimate,
                "estimation_unit": "UTF-8 JSON bytes",
            },
            "limits_schema": Limits.model_json_schema(),
            "policy_default": ExecutionPolicy().model_dump(),
        }

    def repository_directory(self, version, path="", cursor=0):
        source = next(
            (
                source
                for source in self.snapshots.values()
                if isinstance(source, GitHubSource) and source.version == version
            ),
            None,
        )
        if source is None:
            raise ServiceError("unknown_source_version", 404)
        return RepositoryTools(source).list_directory(
            path=path, cursor=cursor, limit=30
        )

    def set_model_source(self, payload):
        selection = ModelSourceInput.model_validate(payload)
        with self.lock:
            if self.active:
                raise ServiceError("task_already_running", 409)
            if selection.model_source not in self.model_sources:
                raise ServiceError("model_source_unavailable", 409)
            # 绝对赋值而非toggle：重复网络请求不会来回翻转，也不会调用模型/修改账本。
            self.model_source = selection.model_source
            return self.configuration()

    def submit(self, payload):
        return self._submit_conversation(ChatInput.model_validate(payload))

    def create_session(self, payload):
        selection = NewSessionInput.model_validate(payload)
        names = selection.repositories
        if len(set(names)) != len(names):
            raise ServiceError("invalid_workspace_selection")
        if len(names) != 1:
            raise ServiceError("graph_v3_single_repository_only")
        if any(name not in self.manifests for name in names):
            raise ServiceError("unknown_repository")
        binding = Workspace.bind({name: self.manifests[name] for name in names})
        with self.lock:
            catalog = self.configuration()["repositories"]
            self.library.eligible(names, catalog)
            if self.active:
                raise ServiceError("task_already_running", 409)
            with self.conversations.connect() as db:
                prior = db.execute(
                    "SELECT workspace FROM sessions WHERE id=?", (selection.request_id,)
                ).fetchone()
            if prior and json.loads(prior[0]) != binding.model_dump():
                raise ServiceError("request_id_conflict", 409)
            for member in binding.repositories:
                if member.source_kind == "github_lazy":
                    self.repository_store.keep_version(
                        selection.request_id, member.source_version_id
                    )
            return self.conversations.create(
                selection.request_id,
                binding.model_dump(),
            )

    def sessions(self, **page):
        return self._clean(self.conversations.sessions(**page))

    def turns(self, identifier, **page):
        result = self.conversations.turns(identifier, **page)
        result["session"]["organization"] = self.library.session(identifier)
        return self._clean(result)

    def _bound_manifest(self, session):
        binding = Workspace.model_validate(session["workspace"])
        for member in binding.repositories:
            manifest = self.manifests.get(member.repository)
            if (
                not manifest
                or origin_fields(manifest) != origin_fields(member)
                or (manifest.snapshot_id, manifest.commit)
                != (
                    member.snapshot_id,
                    member.commit,
                )
            ):
                raise ServiceError("workspace_snapshot_unavailable", 409)
        return self.manifests[binding.repositories[0].repository]

    def _submit_conversation(self, command):
        with self.lock:
            prior = self.conversations.get(command.request_id)
            command.model_source = command.model_source or (
                prior["model_source"] if prior else self.model_source
            )
            canonical = self._clean(command.model_dump())
            saved = self.conversations.prior(command.request_id, canonical)
            if saved:
                return self._clean(deepcopy(self.jobs.get(command.request_id, saved)))
            if (
                command.request_id in self.jobs
                or (self.output_dir / f"{command.request_id}.json").exists()
            ):
                raise ServiceError("saved_request_id_already_exists", 409)
            if self.tasks.storage_fault:
                raise ServiceError("conversation_storage_requires_review", 409)
            if self.active:
                raise ServiceError("task_already_running", 409)
            if command.model_source != self.model_source:
                raise ServiceError("model_source_changed", 409)
            session = self.conversations.get_session(command.session_id)
            self.library.session(command.session_id, writable=True)
            manifest = self._bound_manifest(session)
            if (
                command.repository
                != session["workspace"]["repositories"][0]["repository"]
            ):
                raise ServiceError("session_repository_conflict", 409)
            if command.workspace_version != session["workspace"]["version"]:
                raise ServiceError("workspace_version_conflict", 409)
            if command.parent_turn_id != session["head"]:
                raise ServiceError("stale_session_parent", 409)
            config = (
                self.model_snapshot.create_config() if self.model_snapshot else None
            )
            choices = (
                config.capabilities.selections()
                if command.model_source == "live" and config
                else ["default"]
            )
            if command.policy.native_thinking not in choices:
                raise ServiceError("unsupported_reasoning_option")
            if command.model_source == "live":
                if not config:
                    raise ServiceError("model_source_unavailable", 409)
                try:
                    for stage in ("plan", "act", "answer"):
                        config.capabilities.output_for(command.limits.output_for(stage))
                except ModelServiceError as error:
                    raise ServiceError(error.code) from None
            context = self.conversations.context(
                session, HistoryPolicy.budget(command.limits), command.limits
            )
            query = Query(
                question=self._clean(command.question),
                log_text=self._clean(command.log_text),
                policy=command.policy,
                conversation=context,
                workspace=Workspace.model_validate(session["workspace"]),
            )
            job = {
                "id": command.request_id,
                "state": "running",
                "deadline_at": (
                    time.time() + command.limits.deadline_seconds
                    if command.limits.deadline_seconds is not None else None
                ),
                "repository": command.repository,
                "mode": command.mode,
                "question": query.question,
                "log_text": query.log_text,
                "commit": manifest.commit,
                "snapshot_id": manifest.snapshot_id,
                **origin_fields(manifest),
                "session_id": command.session_id,
                "workspace_version": command.workspace_version,
                "parent_turn_id": command.parent_turn_id,
                "simulated": command.model_source == "mock",
                "model_source": command.model_source,
                "cancel_requested": False,
                "result": None,
                "error": None,
                "artifact_saved": False,
                "limits": command.limits.model_dump(),
                "policy": command.policy.model_dump(),
                "context": {
                    "included_turn_ids": [t.turn_id for t in context.turns],
                    "omitted_turns": context.omitted_turns,
                    "policy": "request-pressure-v2",
                    "summarized_turn_ids": context.summary.source_turn_ids if context.summary else [],
                    "uncovered_turns": max(0, context.omitted_turns - len(context.summary.source_turn_ids if context.summary else [])),
                },
            }
            job["workspace"] = query.workspace.model_dump()
            job["input_sha256"] = hashlib.sha256(
                json.dumps(
                    query.model_dump(), ensure_ascii=False, sort_keys=True
                ).encode()
            ).hexdigest()
            if command.model_source == "live":
                job["configuration"] = {
                    "source_sha256": self.model_snapshot.source_sha256,
                    "resolved_sha256": self.model_snapshot.resolved_sha256,
                    "resolved": json.loads(self.model_snapshot.resolved_json),
                }
            # SQLite事务先持久化完整任务身份/上下文并推进父轮次，再启动工作线程。
            self.conversations.accept(canonical, job, context)
            job = self.tasks.start(
                job, lambda cancelled, progress: self._run_task(command, query, cancelled, progress),
            )
            return self._clean(deepcopy(job))

    def _resolve_graph_snapshot_id(self, repository: str) -> str:
        cached = self.graph_snapshots.get(repository)
        if cached:
            return cached
        source = self.snapshots.get(repository)
        if isinstance(source, GraphRepoSource):
            self.graph_snapshots[repository] = source.snapshot_id
            return source.snapshot_id
        if isinstance(source, GitHubSource):
            desc = source.descriptor()
            snapshot_id = ensure_github_graph_snapshot(
                self.graph_data_dir,
                desc.source,
                desc.commit,
                model_dir=self.model_dir,
                enriched=self.enriched,
            )
            self.graph_snapshots[repository] = snapshot_id
            return snapshot_id
        raise ValueError(f"Unsupported repository source for graph_v3: {repository}")

    def _run_task(self, command, query, cancelled, progress, saved=None):
        model = None
        try:
            if command.model_source == "live":
                adapter = create_adapter(self.model_snapshot.create_config())
                if adapter.config.output.tools != "native":
                    raise ModelServiceError(code="unsupported_model_capability")
                model = ModelSession(adapter, UsageStore(self.usage_path))
            else:
                model = ScriptedModel(
                    [
                        ModelServiceError("simulated")
                        if row == {"error": "service_error"}
                        else row
                        for row in self.mock_responses
                    ]
                )
            memory_llm = None
            if self.memory_model_snapshot is not None:
                mem_adapter = create_adapter(self.memory_model_snapshot.create_config())
                memory_llm = AdapterMemoryLLM(mem_adapter)
            snapshot_id = self._resolve_graph_snapshot_id(command.repository)
            result = run_graph_web_turn(
                task_id=command.request_id,
                graph_root=self.graph_data_dir,
                snapshot_id=snapshot_id,
                web_session_id=command.session_id,
                query=query,
                model=model,
                limits=command.limits,
                mode=command.mode,
                cancelled=cancelled,
                on_progress=progress,
                model_dir=self.model_dir,
                memory_model_dir=self.memory_model_dir,
                memory_embed_config=self.memory_embed_config,
                memory_embed_env_file=self.memory_embed_env_file,
                enriched=self.enriched,
                memory_config=self.memory_config,
                memory_db=self.memory_db,
                memory_llm=memory_llm,
            )
            return RunOutcome(result, None)
        except ModelServiceError as exc:
            error = {
                "code": exc.code,
                "record": exc.record.model_dump() if exc.record else None,
            }
            if model is not None:
                usage = getattr(model, "usage", None)
                error["usage"] = usage.model_dump() if usage else None
            return RunOutcome(None, error)
        except Exception:
            return RunOutcome(None, {"code": "task_setup_or_execution_error"})

    def runtime_settings(self, payload):
        if set(payload) != {"auto_resume"} or type(payload["auto_resume"]) is not bool:
            raise ServiceError("invalid_runtime_settings")
        with self.lock:
            if self.active:
                raise ServiceError("task_already_running", 409)
            return {"auto_resume": self.checkpoints.auto_resume(payload["auto_resume"])}

    def resume(self, identifier):
        valid_id(identifier)
        with self.lock:
            if self.active or self.tasks.storage_fault:
                raise ServiceError("task_already_running", 409)
            job = self.conversations.get(identifier)
            if not job or job["state"] != "interrupted":
                raise ServiceError("task_not_resumable", 409)
            try:
                saved, reason = self.recovery.inspect(job)
            except Exception:
                raise ServiceError("checkpoint_integrity_or_source_unavailable", 409) from None
            if reason:
                raise ServiceError(reason, 409)
            with self.conversations.connect() as db:
                raw = db.execute("SELECT command FROM turns WHERE id=?", (identifier,)).fetchone()[0]
            command = ChatInput.model_validate_json(raw)
            query = Query.model_validate(saved["query"])
            self.library.session(command.session_id, writable=True)
            job = self.tasks.start(
                job,
                lambda cancelled, progress: self._run_task(command, query, cancelled, progress, saved),
                resume=True,
            )
            return self._clean(deepcopy(job))

    def _export_task(self, job):
        self._outside_snapshots(self.output_dir)
        target = self.output_dir / f"{job['id']}.json"
        if target.is_symlink():
            raise ValueError("Refuse artifact symlink")
        temporary = target.with_suffix(".tmp")
        with temporary.open("x", encoding="utf-8") as out:
            json.dump(job, out, ensure_ascii=False, indent=2)
            out.write("\n")
        temporary.replace(target)

    def get(self, task_id):
        valid_id(task_id)
        with self.lock:
            if task_id not in self.jobs:
                saved = self.conversations.get(task_id)
                if saved:
                    return self._clean(saved)
                raise ServiceError("unknown_task", 404)
            return self._clean(deepcopy(self.jobs[task_id]))

    def list_jobs(self, *, summary=False):
        with self.lock:
            if summary:
                return [
                    {
                        key: job.get(key)
                        for key in (
                            "id",
                            "state",
                            "cancel_requested",
                            "artifact_saved",
                            "artifact_error",
                        )
                    }
                    for job in self.jobs.values()
                ]
            return self._clean([deepcopy(job) for job in self.jobs.values()])

    def cancel(self, task_id):
        self.tasks.cancel(task_id)
        return self.get(task_id)

    def source(self, task_id, citation_index, start=None, column=0, context=False):
        job = self.get(task_id)
        result = job.get("result") or {}
        citations = result.get("citations", [])
        if not 0 <= citation_index < len(citations):
            raise ServiceError("unknown_citation", 404)
        c = citations[citation_index]
        if context:
            contexts = result.get("citation_contexts", [])
            if not 0 <= citation_index < len(contexts):
                raise ServiceError("source_context_unavailable", 404)
            block = contexts[citation_index]
            if (origin_fields(block) != origin_fields(c)
                or any(block[k] != c[k] for k in ("repo_id", "commit", "path", "evidence_id"))
                or not block["start_line"] <= c["start_line"] <= c["end_line"] <= block["end_line"]):
                raise ServiceError("source_context_unavailable", 409)
            c = block
        repository = c["repo_id"]
        if job["workspace"]:
            if result.get("workspace") != job["workspace"]:
                raise ServiceError("workspace_snapshot_unavailable", 409)
            binding = Workspace.model_validate(job["workspace"])
            member = next(
                (m for m in binding.repositories if m.repository == repository), None
            )
            if (
                not member
                or origin_fields(c) != origin_fields(member)
                or (c.get("snapshot_id"), c["commit"])
                != (
                    member.snapshot_id,
                    member.commit,
                )
            ):
                raise ServiceError("workspace_snapshot_unavailable", 409)
            expected = origin_fields(member)
        manifest = self.manifests.get(repository)
        if (
            not manifest
            or manifest.commit != c["commit"]
            or origin_fields(manifest) != expected
        ):
            raise ServiceError("workspace_snapshot_unavailable", 409)
        start = c["start_line"] if start is None else start
        if not c["start_line"] <= start <= c["end_line"]:
            raise ServiceError("source_cursor_outside_citation")
        source = self.snapshots[repository]
        graph_snap = self.graph_snapshots.get(repository)
        if graph_snap:
            return self._clean(
                read_graph_citation_source(
                    self.graph_data_dir,
                    graph_snap,
                    origin_fields(manifest),
                    repo_id=repository,
                    commit=manifest.commit,
                    path=c["path"],
                    start_line=start,
                    end_line=c["end_line"],
                    column=column,
                )
            )
        if isinstance(source, GitHubSource):
            return self._clean(
                read_text_block(
                    origin_fields(manifest) | {"commit": manifest.commit},
                    c["path"],
                    source.store.text_view(
                        source.version, c["path"], offline_read(source, c["path"])
                    ).text,
                    start,
                    c["end_line"],
                    column,
                )
                | {"repo_id": repository}
            )
        raise ServiceError("workspace_snapshot_unavailable", 409)
