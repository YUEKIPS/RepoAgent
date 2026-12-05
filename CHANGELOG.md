# feat/graph-v3-memp（2026-12-05，基于 v1.2.0-rc.1）

将 CLI 与 Web 主链路统一切换至 `graph_v3`，完整集成可选程序性记忆（MemP），并补充防漂移更新与确定性解析容错：

- **主链路统一与瘦身**：`repoagent` 主命令与 `repoagent.web` 均切至 `graph_v3` 驱动，清理 34 个旧版遗留模块；统一英文 `v2` 主提示词与 `find_definitions → query_relations` 显式衔接引导，新增 `--prompt-profile v2|legacy` 与 `--max-tool-calls` 参数透传。
- **程序性记忆（MemP）全栈实现**：新增 `repoagent.graph_v3.memory` 包与 `repoagent memory` 子命令（`train / build / retrieve / list / inspect / export / import / stats / prune`），支持 `proceduralization`、`global / repo / layered` 作用域、反向因果轨迹裁剪、LLM 关键词提取（`--memory-llm-keywords`）与 KV Cache 前缀稳定注入。
- **独立向量检索解耦**：引入原生 `sqlite-vec` 索引与可插拔 `LocalOnnxEmbedder`（原生兼容 `Qwen3-Embedding-0.6B-ONNX` / BGE / Nomic / E5）及在线 `OpenAICompatibleEmbedder`（`--memory-embed-config`），新增 `--memory-model-dir` 将 MemP 向量库与仓库纯图谱彻底解耦。
- **证据引导更新与 `v6` 防漂移去领域化**：新增 `evidence_eval.py` 与 `memory train --reference-evidence` 确定性标量反馈；定参单条精准召回门控（`vector_min_score=0.48`、`second_entry_min_score=0.58`）与高相似修订门控（`adjust_min_score=0.56`），对 `global` 记忆实行脚本不可变防漂移与去领域化/反结论前锚定蒸馏；附带 52 条 0 泄露全局种子库 [config/memp-global-seed.json](config/memp-global-seed.json)。
- **响应解析与健壮性增强**：新增零成本确定性 JSON 非法反斜杠转义修复（`models/response_json.py`），在连续 190 轮真实模型调用中实现 0 次 `invalid_model_response`；关闭 MemP 辅助 JSON 调用的 DeepSeek thinking 模式。
- **KV 前缀缓存保活与结构化 Markdown 输出（P0-v2 + P1 + P2b）**：修复 `cache_context.py` 在 `cite_by_id` 无工具轮改写 `tool_choice="none"` 导致 DeepSeek KV 前缀缓存全线击穿的缺陷（默认保持 `tool_choice="auto"` 并在 `host_control` 显式写入 `tools_enabled=false` + `retrieval_stop_reason`，辅以单次违规回退 `tool_choice="none"` 兜底，终轮缓存命中率由 `66.9% → 95.1%`）；升级结构化 Markdown 回答规范与 `## Summary` 正向收尾、区分框架隐式约定与未生效代码、收紧 `limitations` 门槛并将非空范围说明独立渲染为 `> **Scope notes**` 块，保留完整宿主级 ID 引用校验。
- **只读工具层增强（P2）**：`find_text` 新增 `regex`、`case_sensitive` 与文件级聚合 `output_mode="files"`；`read_lines` 批量预算扩至 `36 KB`（单段上限保持 `16 KB` 防大单行溢出）；`explore_behavior` 窗口扩至 `6 文件 / 180 行 / 24 KB` 并返回窗口外高分候选路径清单 `related_files`。

# v1.2.0-rc.1（2026-12-02）

本候选沿用图谱 v3.8 的实现，按公开产品版本线重新编号。评测所用源码提交和 wheel 摘要见 [评测基线](SNAPSHOT.json)。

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
