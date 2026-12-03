# RepoAgent `graph_v3` 工具与证据契约

当前主链路（`repoagent` CLI、`repoagent-graph` 与 `repoagent web`）统一运行在固定版本只读代码图谱引擎 `graph_v3` 之上，不执行或修改目标仓库代码。

## 6 个只读调查工具

工具声明定义于 `repoagent/graph_v3/session.py`，模型侧说明定义于 `repoagent/graph_v3/answer.py`：

1. **`list_files(path?, pattern?, language?, depth?, limit?, cursor?)`**
   - 按目录、glob 模式、语言或深度列出仓库文件路径与图谱覆盖状态，用于模块缩域。
2. **`find_text(text, path?, language?, limit?, cursor?)`**
   - 按原样字面量（区分大小写）查找匹配行与预览；支持 `path` / `language` 过滤以避开无关测试和文档。
3. **`find_definitions(name?, path?, line?, limit?, cursor?)`**
   - 支持三种模式并返回定义位置及 64 位 `symbol_id`：按 `name` 查定义（可配 `path`）、仅传 `path` 列出全文件定义大纲、或传 `path + line`（与 `name` 互斥）定位包裹该行的最内层声明。
4. **`query_relations(symbol_id, target_id?, direction?, kinds?, max_depth?)`**
   - 基于静态代码图谱查询 `CALLS / IMPORTS / INHERITS / CONTAINS` 关系，支持 `direction="out"`（被调/依赖目标）与 `direction="in"`（调用/继承来源）、`max_depth`（1–3 跳）及 `target_id`（求两符号最短静态关系路径）。
5. **`read_lines(ranges=[{path, start_line, end_line, cursor?}])`**
   - 批量读取固定版本的源码原文（单次最多 8 段，单次总字节预算 16 KiB），返回可引用的 `evidence_ids` 及截断时的 `next_cursor`。
6. **`explore_behavior(question, keywords?, symbol_ids?, path?)`**
   - 开放式机制/原理/跨文件问题的综合检索入口（唯一必填 `question`，`symbol_ids` 可选）；单次调用自动完成词法 FTS5 / 可选 LocalE5 向量检索 + 精确锚点 + 2 跳静态图谱扩展，并直接产出带 `evidence_ids` 的多文件源码片段。

## 段落引用与证据边界（`graph-answer-v3`）

- 仅 `read_lines` 与 `explore_behavior` 投影写入 `qa_evidence` 的原文片段会获得 `E1 / E2 / ...` 证据 ID，并出现在最新 `host_control.citation_policy.allowed_source_evidence_ids` 中。
- 模型输出 `ParagraphAnswer` JSON（`answer_status`、`paragraphs[{paragraph_id, markdown, evidence_ids}]`、`limitations`）；宿主校验全部 `evidence_ids` 后统一渲染行号与源码链接，Web 服务进一步封装为 `Result(schema_version="result-v3")`。

## 程序性记忆（MemP）注入契约

- 默认 `--memory-mode off`（零注入、零改动）；开启后，检索出的历史策略条目以 `procedural_memory_guidance_not_source_evidence`（含四步 `usage_note` 与 `entries`）写入首轮 `query_frame`，跨工具轮次不变以保护 KV Prefix Cache。
- 程序性记忆仅提供工具选择、验证维度与避坑参考，**绝不是本仓源码证据**，严禁被当作 `evidence_ids` 引用。
