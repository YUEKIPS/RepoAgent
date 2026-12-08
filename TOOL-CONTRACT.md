# RepoAgent `graph_v3` 工具与证据契约（v1.3.0）

当前主链路（`repoagent` CLI、`repoagent-graph` 与 `repoagent web`）统一运行在固定版本只读代码图谱引擎 `graph_v3` 之上，不执行或修改目标仓库代码。

## 6 个只读调查工具

工具参数 Schema 定义于 `repoagent/graph_v3/session.py`，模型侧分工说明定义于 `repoagent/graph_v3/answer.py`：

1. **`list_files(path?, pattern?, language?, depth?, limit?, cursor?)`**
   - 按目录、glob 模式、语言或深度列出仓库文件路径与图谱覆盖状态，用于摸清目录结构与缩小范围。
2. **`find_text(text, path?, language?, regex?, case_sensitive?, output_mode?, limit?, cursor?)`**
   - 支持原样字面量与正则表达式（`regex=true`）、大小写开关（`case_sensitive`，默认 `true`），以及 `output_mode="matches"`（逐行命中预览）与 `output_mode="files"`（按文件聚合计数与首行预览，适合全仓定位调用面与测试/配置）；当字面量模式返回 0 命中且查询串呈典型正则形态时，自动返回确定性 `hint` 提示改用 `regex=true`。
3. **`find_definitions(name?, path?, line?, limit?, cursor?, include_source?)`**
   - 支持三种模式并返回定义位置及 64 位 `symbol_id`：按 `name` 查定义（支持跨顶层目录入度核心根优先排序，避免被示例/测试同名定义挤占）、仅传 `path` 列出全文件定义大纲、或传 `path + line`（与 `name` 互斥）定位包裹该行的最内层声明；
   - 在 `name` 或 `path + line` 模式下传入 `include_source=true`，可一步返回最多 3 个核心定义的源码原文（单定义上限 `12 KiB`、总计 `24 KiB`，自动登记可引用的 `evidence_ids`，截断时附带 `omitted_symbols`）及精简 `relations_summary`（各最多 4 条 `out`/`in` 行为边）；`path`-only 大纲模式自动忽略 `include_source` 以防上下文膨胀。
4. **`query_relations(symbol_id, target_id?, direction?, kinds?, max_depth?)`**
   - 基于静态代码图谱（`INDEX_RULES = graph-facts-6/structure-2/fts-1`，含沿 `INHERITS` 继承链解析 `self`/`cls`/`this` 跨基类/Mixin 调用、Python `__init__.py` re-export/子模块穿透与 JS/TS barrel `export { ... } from` / `export * from` 穿透）查询 `CALLS / IMPORTS / INHERITS / CONTAINS` 关系；
   - 支持 `direction="out"`（被调/基类/依赖，行为边与核心根优先）与 `direction="in"`（调用方/子类，同子树与核心根优先）、`max_depth`（1–3 跳）及 `target_id`（最短静态关系路径）。
5. **`read_lines(ranges=[{path, start_line, end_line, cursor?}])`**
   - 批量读取固定版本的源码原文（单次最多 8 段，批量总字节上限 `36 KiB`，单段上限 `16 KiB`），返回可引用的 `evidence_ids`、截断时的 `next_cursor`，以及同文件内处于已读区间间隙或邻近区域的未读方法具名缺口提示 `omitted_symbols`。
6. **`explore_behavior(question, keywords?, symbol_ids?, path?)`**
   - 开放式机制/原理/跨文件问题的综合检索入口（唯一必填 `question`，`symbol_ids` 可选）；单次调用完成词法 FTS5 / 可选 LocalE5 向量检索（核心根温和加权）+ 防泛词刷屏的精确锚点 + 类种子→子方法桥接 + 多起点轮询 2 跳 `out` / 1 跳 `in` 图扩展；
   - 宽泛模式（无 `symbol_ids` / `path`）在 `28 KiB` 响应预算内产出最多 `6 文件 / 220 行` 带 `evidence_ids` 的源码片段 `windows`（同名 basename 最多占 `2` 槽防泛词刷屏）、关联文件清单 `related_files`、窗口文件内的未读方法具名缺口提示 `omitted_symbols`、查询驱动的局部类与耦合继承家族地图 `local_map`（`file_classes` + `coupled_families`），以及边驱动原子成对写入的双向 `relations` 和端点 `definitions`；
   - 紧凑聚焦模式（`mode="focused"`，传入明确 `symbol_ids` / 子目录 `path`，或同会话第二次及以上调用 `explore_behavior` 时自动切换）将响应压缩至 `16 KiB / 4 文件 / 140 行`，目标精确符号窗口加深至 `80` 行，并自动跳过同会话已向模型展示过的源码行；响应末尾附带极简 `follow_up_hint` 提醒窗口已注册 `E#` 可直接引用。

## 段落引用与证据协议（`graph-answer-v3`）

- **唯一可引用来源**：仅 `read_lines`、`explore_behavior` 与 `find_definitions(include_source=true)` 投影写入 `qa_evidence` 的源码片段会获得 `E1 / E2 / ...` 证据 ID，并出现在最新 `host_control.citation_policy.allowed_source_evidence_ids` 中；工具调用 ID 与程序性记忆均不可引用。
- **自由 Markdown 双外壳协议**：主链路要求模型输出 `<section id="P#" evidence="E#">...</section>`（可选 `<limitations>...</limitations>` 或 `<insufficient_evidence>...</insufficient_evidence>`），段内直接书写自由 Markdown（支持代码块、表格与行内引用），解析器具备围栏感知与确定性容错（`models/response_markup.py`），并保留旧版 `ParagraphAnswer` JSON 向后兼容（`models/response_json.py`）。
- **宿主校验与渲染**：宿主执行 `validate_citations()` 校验全部 `evidence_ids`（含尾段 `## Summary` 证据继承、`MAX_FORMAT_RETRIES = 2` 格式重试与 `invalid_model_tool_arguments` 洁净重试），在渲染阶段确定性剥离正文外泄的会话 `E#` 内部编号（保留围栏代码块与普通源码标识符），最终渲染为干净正文 + 文末合并去重 `## Sources` 区块；可选 `--answer-polish` / `REPOAGENT_ANSWER_POLISH=1` 启用 1 步 KV-cached 润色（默认关闭）；Web 服务进一步封装为 `Result(schema_version="result-v3")`。
- **KV 前缀缓存保活**：无工具终轮默认维持 `tool_choice="auto"` 并在 `host_control` 显式下发 `tools_enabled=false` 与 `retrieval_stop_reason`，仅在违规重试时回退 `tool_choice="none"`。

## 程序性记忆（MemP）注入契约

- 默认 `--memory-mode off`（零注入、零改动）；开启 `--memory-mode proceduralization` 后，通过独立向量存储（`sqlite-vec` + `--memory-model-dir` 本地 ONNX 或 `--memory-embed-config` 在线 Embedding，与仓库代码检索解耦）按单条精准门控（`vector_min_score=0.48`、`second_entry_min_score=0.58`）召回最多 3 条跨仓策略。
- 召回条目以 `procedural_memory_guidance_not_source_evidence`（含四步 `usage_note` 与脱敏 `entries`）写入首轮 `query_frame`，跨工具轮次不变以保护 KV Prefix Cache；仅提供调查策略与避坑参考，**绝不是本仓源码证据**，严禁被当作 `evidence_ids` 引用。
- `global` 记忆调整受 `adjust_min_score=0.56` 语义门控与脚本不可变约束，防止跨仓漂移；内置 50 条 0 泄露 `v8` 种子库位于 `config/memp-global-seed.json`。
