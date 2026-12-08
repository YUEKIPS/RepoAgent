# v1.3.0（2026-12-08）

分层工具效率升级、缺口感知与局部地图 `local_map`、正文证据清洗、极简务实提示词与 `v8` MemP 正式版（离线 `ruff 0 errors`、`77 passed`，16 仓 30 题同模型 6 路实盘 `TraceScore 69.33` 居首、45 轮配对复测均分 `44.84 / 50, min=39`）：

- **一步内联源码与缺口感知探索（`tools.py` / `explore.py` / `evidence.py`）**：
  - `find_definitions` 新增 `include_source: bool = False` 参数（精确 `name` / `path+line` 查询生效，`path`-only 大纲自动忽略），按 `≤3 项 / ≤12 KiB/项 / ≤24 KiB` 总预算一步内联可引用 `E#` 源码体、1-hop `relations_summary` 与截断缺口 `omitted_symbols`；
  - `read_lines` 与 `explore_behavior` 统一输出同文件未读区间/邻近符号的具名缺口 `omitted_symbols`；
  - `explore_behavior` 新增紧凑聚焦模式（`mode="focused"`：`16 KiB / 4 文件 / 140 行`、单锚点深窗 `80` 行，传 `symbol_ids`/`path` 或同会话二次调用自动切换）、同会话已读行去重（`seen_lines`）与同名文件槽位上限（`MAX_SAME_BASENAME_FILES = 2`）。
- **查询驱动静态局部地图（`local_map.py`）**：
  - 在 `explore_behavior` 中围绕已命中核心文件/类实时构建 `local_map`（同文件未读顶层兄弟类 `file_classes` + 1-hop 耦合生产继承家族 `coupled_families`），内置通用异常题门控、`>30` 子类计数折叠、同名子类父目录消歧与尾部字节预算保护。
- **证据渲染清洗、精简提示词与可选润色（`answer.py` / `prompt_spec.py`）**：
  - 渲染阶段新增 `_strip_leaked_evidence_ids()`，按整回合可见 `E#` 集合确定性清洗正文外泄的内部编号（支持逗号/斜杠/破折号分隔，保留围栏代码块与普通代码标识如 `E501`）；
  - 采用极简务实资深工程师人设与 `local_map` 引导（45 轮配对实盘验证：复测单题抖动 `MAD` 降 `30%`、`FilePrec +4.5 pp`、`WCR -39%`、`min=39`）；
  - 新增可选 1 步 KV-cached 润色通道 `--answer-polish` / `REPOAGENT_ANSWER_POLISH=1`（默认关闭）。
- **MemP `v8` 提示词对齐与内置种子库升级（`memory/` / `config/memp-global-seed.json`）**：
  - 同步升级 `BUILD_SYSTEM`、`ADJUST_SYSTEM`、`JUDGE_SYSTEM` 与 `grade_trajectory()` 对齐 `v1.3.0` 工具生态；
  - 内置全局种子库升级至 50 条 0 泄露 `v8` 记忆（训练仓与 16 评测仓严格零重叠）。

# v1.2.1（2026-12-06）

图谱探索增强、查询性能提速与 Web 流式渲染优化维护版（离线 `70 passed`，跨 3 个未见仓库 15 题零样本泛化验收 `45.00`）：

- **图谱解析与类→方法桥接（`INDEX_RULES = graph-facts-6/structure-2/fts-1`）**：
  - `syntax.py` / `bindings.py` 新增 JS/TS barrel re-export 解析，支持命名别名（`export { A as B } from`）、通配符（`export * from`）及本地 `import + export` 穿透（最大深度 3、防环）；
  - `explore.py` 新增 `_expand_class_seeds()` 类种子→子方法桥接（最多 4 类 × 3 方法，总种子上限 16），并在 `_interleave_relations()` 中对自环边降权、Pass 1 按 `(kind, source, target)` 去重，消除类锚点下的 `CALLS` 关系饿死。
- **`find_text` 正则忘传确定性自纠**：当字面量搜索 `regex=False` 返回 0 命中且查询文本包含典型正则语法时，返回 `"hint"` 提示改用 `regex=true`。
- **查询性能提速（1.77×，字节级等价）**：`Investigation.nodes()` 改为 500-chunk `WHERE id IN (...)` 批量保序查询；`explore.py` 窗口超预算裁切由线性逐行裁剪改为二分搜索。
- **Web UI 流式 `<section>` 外壳净化**：`web/static/stream.js` 新增围栏代码块感知的 `RepoStream.sanitizeDraft()`，配合 `app-session.js` 在流式生成期间剥离完整与半截 `<section>`/`<limitations>`/`<insufficient_evidence>` 外壳标签并以 Markdown 增量渲染。

# v1.2.0（2026-12-06）

首个统一 `graph_v3` + 可选程序性记忆（MemP）稳定正式版（基于 `v1.2.0-rc.1` 演进并完成跨仓双基准与盲测验收）：

- **主链路统一与瘦身**：`repoagent` 主命令与 `repoagent.web` 均切至 `graph_v3` 驱动，清理 34 个旧版遗留模块；统一英文 `v2` 主提示词、并行工具调用引导与 `find_definitions → query_relations` 衔接，新增 `--prompt-profile v2|legacy` 与 `--max-tool-calls` 参数透传。
- **程序性记忆（MemP）全栈实现与 `v7` 全局种子库**：新增 `repoagent.graph_v3.memory` 包与 `repoagent memory` 子命令（`train / build / retrieve / list / inspect / export / import / stats / prune`），支持 `proceduralization`、`global / repo / layered` 作用域、原生 `sqlite-vec` + 可插拔 `LocalOnnxEmbedder` / `OpenAICompatibleEmbedder`、证据引导更新、单条精准召回门控（`vector_min_score=0.48` / `second_entry_min_score=0.58`）与防漂移去领域化蒸馏；内置 49 条 0 泄露 `v7` 全局种子库 [config/memp-global-seed.json](config/memp-global-seed.json)。
- **自由 Markdown 双外壳与 KV 前缀缓存保活（P1 + P4）**：问答主链路升级为自由 Markdown `<section id="P#" evidence="E#">...</section>` 协议（围栏感知解析、保留 JSON 向后兼容与宿主级 `validate_citations()` 强校验）与文末合并去重 `## Sources` 渲染；保持无工具终轮 `tool_choice="auto"` + `host_control` 显式收尾（终轮 KV 前缀缓存命中率 `~95%`）。
- **静态代码图谱与检索优先级升级（P2 + P5）**：
  - `find_text` 支持 `regex`、`case_sensitive` 与 `output_mode="files"`；`read_lines` 批量预算扩至 `36 KB`；
  - `bindings.py` + `syntax.py`（`INDEX_RULES = graph-facts-5/structure-2/fts-1`）支持沿 `INHERITS` 继承链解析 `self`/`cls`/`this` 跨基类/Mixin 调用与 Python `__init__.py` re-export / 子模块穿透；
  - `explore_behavior` 扩展至 2 跳 `out` + 1 跳 `in`、28 KB / 220 行 / 6 文件窗口与 `related_files`；引入无硬编码目录名的跨顶层目录入度核心根识别（`core_roots()`）、方向感知 `edge_rows` 排序、多起点 round-robin `walk`、防通用词刷屏的 `anchors()` 与 28 KB 边驱动原子成对 `relations + definitions` 写入。
- **解析与执行容错**：新增 `response_markup.py` / `response_json.py` 确定性容错恢复、尾段 `## Summary` 证据继承、`MAX_FORMAT_RETRIES = 2` 格式重试，以及 `invalid_model_tool_arguments` 洁净可恢复重试（不污染协议续写状态）。

# v1.2.0-rc.1（2026-12-02）

本候选沿用图谱 v3.8 的实现，按公开产品版本线重新编号。评测所用源码提交和 wheel 摘要归档于标签 `v1.2.0-rc.1` 的 `SNAPSHOT.json`。

- 提供固定提交读取、SQLite 静态代码图谱和可选向量检索。
- 图谱 Agent 使用六个只读工具，各自说明功能与适用场景。
- 主提示区分定位与流程问题的调查和交卷条件。按段提交证据 ID，由宿主生成源码链接和行号。

# 0.14.5 架构重构预发行版（2026-11-22）

- 应用层统一任务启动、恢复、取消和终态发布。
- 执行层拆分初始取证、上下文压力处理和答案交付。
- 模型侧拆分载荷构造、响应解码和 SDK 传输；工具侧拆分参数声明、分派及结果投影。
- 沿用执行 v41、提示 v26 和工具 v17。源码持续使用独立的数据目录。

# 0.14.5开发快照（2026-11-18）

- 搜索新增安全相对路径范围，以及content／files_with_matches／count返回模式。
- 两个来源后端共享字面匹配、排序与多词合并，分页绑定查询、范围、模式与固定来源。
- 模型可见导航反馈合并重复来源身份；路径、行号、限制与完整原始审计保持。
- SDK／CLI／工作区路由／上下文投影同步，主提示／循环／复核预算与数据格式保持。
- 101包资源与已验证的0.14.5 wheel一致；既有标签与发行历史保留。

边界与参数见TOOL-CONTRACT.md；来源及SHA见SNAPSHOT.json。不自动迁移旧公开版数据库，使用独立数据目录。

# 0.14.4开发快照（2026-11-13）

固定100包资源，来源与边界见SNAPSHOT.json／README。既有公开版本历史保持。

# 更新记录

## v1.1.0 — 2026-11-11

- 使用完整请求容量管理源码证据；实际输入、引用范围与证据恢复保持一致。
- 统一引用范围规则，并支持小范围引用修正。
- 稳定消息前部与追加历史，减少不必要的缓存变化。
- 取消默认整题总时限；持续响应受网络空闲等待约束，连接最多15秒，保留主动停止。
- 使用独立的新数据目录，不迁移v1.0.0历史；旧目录和旧版本可保留查看。

## v1.0.0 — 2026-11-09

- 首个独立编号公开版本：多语言仓库阅读、多仓固定版本对话与源码引用。
