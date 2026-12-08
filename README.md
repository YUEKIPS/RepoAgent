# RepoAgent

[贡献指南](CONTRIBUTING.md)

**阅读代码，追踪流程，用源码核对答案。**

RepoAgent 是一个在本地运行的代码仓库问答工具。添加公开 GitHub 仓库后，可以询问功能实现、调用流程或异常条件，并通过回答中的文件路径、行号和源码片段核对结论。

版本 **v1.3.0**，统一图谱问答稳定版（CLI 与 Web 本地服务均由 `graph_v3` 驱动，含一步内联源码、缺口感知与局部类地图 `local_map` 及 `v8` MemP 程序性记忆）。

## 图谱问答与统一命令行

`repoagent`（兼容别名 `repoagent-graph`）按固定 Git 提交读取源码，以 Tree-sitter 构建 SQLite 静态代码图谱。六个只读工具支持文件导航、文本查找、定义定位、关系查询、行为探索和批量分段读源。行为探索结合 BM25 和可选的本地向量索引；静态关系的覆盖和歧义由工具结果显式报告。

模型请求中的工具说明和参数 Schema 明确分工与适用场景；主提示约束工具协同、查证深度与收敛边界；模型按段提交证据 ID，宿主校验并生成源码引用。开启 `--memory-mode proceduralization` 时，还可复用脱敏后的程序性记忆（MemP）辅助工具规划与避坑。

安装步骤见下文。以下示例在 PowerShell 中使用已存在的 Git 仓库，`prepare` 输出固定快照 ID，之后可重用该 ID。

```powershell
$cli = '.\.venv\Scripts\repoagent.exe'
$snapshot = (& $cli prepare ./example-repository --ref HEAD | ConvertFrom-Json).snapshot_id
& $cli build $snapshot
& $cli status $snapshot
& $cli tools $snapshot
```

模型配置完成后，可在会话中提问并读取引用。作答会将相关问题和源码发送到所配置的模型服务。

```powershell
& $cli ask $snapshot '这个功能在哪里定义？' --session audit --model-config config/model.json --env-file .env
& $cli citation $snapshot 1 --session audit
```

图谱数据默认保存在 `.repoagent-graph-v3/`。仓库代码侧默认仅使用静态图谱 + BM25（零代码向量）；如需为代码仓库本身启用向量检索，可安装 `./python[graph-vectors]` 并在构建与查询时指定 `--model-dir` 及 `build --vectors`。常用进阶参数：

- `--max-tool-calls N`：覆盖单轮最大工具调用预算（默认 `20`）；
- `--prompt-profile v2|legacy`：切换新版英文主提示词（默认 `v2`）或旧版兼容提示词；
- `--answer-polish`（或环境变量 `REPOAGENT_ANSWER_POLISH=1`）：可选启用 1 步 KV-cached 终稿润色（默认关闭）。

## 程序性记忆（MemP）

MemP（Procedural Memory）用于沉淀并复用跨仓库的高质量源码调查策略与工具避坑经验（`anti_patterns`），**与仓库代码向量完全解耦**：可保持仓库纯图谱索引，仅对程序性记忆启用独立的本地 ONNX 向量模型或在线 Embedding 接口。

### 1. 开箱导入预训练全局种子库（50 条 `v8`，0 仓库泄露）

项目内置了 50 条对齐 `v1.3.0` 工具体系、经去领域化与防漂移校验的跨仓全局程序性记忆种子 [config/memp-global-seed.json](config/memp-global-seed.json)，导入即可在 `ask` 或 `web` 中启用：

```powershell
# 1. 导入内置全局种子库到默认记忆库
& $cli memory import --input config/memp-global-seed.json

# 2. 查看已导入条目与统计
& $cli memory list --scope global
& $cli memory stats

# 3. 使用本地 ONNX 向量模型（如 Qwen3-Embedding-0.6B-ONNX / BGE / Nomic / E5）检索并问答
& $cli ask $snapshot 'How does request middleware ordering work?' `
  --session audit --model-config config/model.json --env-file .env `
  --memory-mode proceduralization --memory-scope global --memory-llm-keywords `
  --memory-model-dir ./models/qwen3-embedding-0.6b-onnx
```

如果不使用本地 ONNX 模型，也可以复制 [config/embed-openai.example.json](config/embed-openai.example.json) 配置 OpenAI 兼容 `/v1/embeddings` 服务，并将 `--memory-model-dir` 替换为 `--memory-embed-config config/embed.json`。启用本地 ONNX 向量检索需安装 `./python[graph-vectors]`（含 `sqlite-vec`、`onnxruntime`、`numpy`）。

### 2. 训练、维护与导出

```powershell
# 批量增量训练（支持可选 --reference-evidence 接入确定性轨迹证据反馈）
& $cli memory train $snapshot ./questions.jsonl --session train-run `
  --model-config config/model.json --env-file .env `
  --memory-mode proceduralization --memory-scope global --memory-update adjustment `
  --memory-llm-keywords --memory-model-dir ./models/qwen3-embedding-0.6b-onnx

# 查看单条记忆详情 / 导出 / 清理低效条目
& $cli memory inspect <memory_id>
& $cli memory export --scope global --status all --output my-memp.json
& $cli memory prune --dry-run
```

> 说明：程序性记忆仅作为调查工作流提示（不作为源码证据，严禁直接引用）；`global` 记忆在调整更新时受 `adjust_min_score=0.56` 语义门控保护并保持原脚本不可变，仅追加去领域化工具级 `anti_patterns` 以防跨仓漂移。

## Web 服务

Web 服务（`repoagent web` / `python -m repoagent.web`）已统一切换至 `graph_v3` 后端，提供仓库池（支持本地 Git 仓库 `--repo NAME=PATH[@REF]`、旧版快照 `--snapshot` 与公开 GitHub 仓库）、多轮对话、执行轨迹、代码引用核对与可选 MemP（`--memory-mode`）支持：

```powershell
& $cli web --repo demo=./example-repository --model-config config/model.json --env-file .env --port 8765
```

## 可以用它做什么

- **定位实现**：查找某个接口、类、函数或配置在哪里定义。
- **理解流程**：沿着源码梳理请求处理、数据流转和错误处理。
- **连续追问**：在同一个对话中细化问题，历史接近容量限制时按需摘要。
- **核对证据**：展开引用，查看对应仓库版本、文件和行号。
- **管理对话**：仓库池、对话归档与恢复、五种主题及窄屏布局。

例如：

> 用户登录时，后端在哪里校验令牌？校验失败会返回什么？
>
> 这个 Python 函数的异常在哪一层被处理？
>
> 前端提交的字段与后端接收的字段是否一致？请给出两侧的源码。

RepoAgent 按需读取源码，默认不运行或修改所分析仓库的代码。回答仍可能有误，重要结论应结合引用原文复核。

## 语言与文件支持

| 支持层次 | 语言或文件 |
|---|---|
| 文本检索、常用声明定位、源码引用 | Java、Python（含 `.pyi`）、TypeScript、JavaScript、TSX、JSX、MJS、CJS、Go、C#、C、C++、Rust、PHP |
| 文本读取、检索与引用 | SQL、Shell、PowerShell、Vue、HTML、CSS／SCSS、JSON、YAML、XML、TOML、HCL、Dockerfile、Containerfile及常见构建配置 |

声明索引用于帮助找到代码位置，不能替代完整类型分析、宏展开、运行时调用图或框架分析。`.h` 按 C/C++ 头文件处理，不判断实际编译语言；语法不支持或解析失败时会明确降级为文本读取。

## 快速开始

需要 **Python 3.12** 和可以访问依赖包仓库的网络。前端资源已经包含在项目中，不需要安装 Node.js 或构建前端。

以下命令在仓库根目录执行。本版本在 Windows／Python 3.12 环境验证；其他平台的完整安装流程尚未验证。

### 1. 安装

在 PowerShell 中：

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install ./python
```

直接使用虚拟环境中的 Python，无需激活环境或修改 PowerShell 执行策略。如果没有 `py`，可以用已安装的 Python 3.12 可执行程序创建虚拟环境。

### 2. 配置模型

项目提供 DeepSeek 配置样例；使用真实模型需要自行准备相应 API 密钥。

```powershell
Copy-Item config/deepseek-model.example.json config/model.json
Copy-Item .env.example .env
notepad .env
```

在 `.env` 中填写：

```dotenv
DEEPSEEK_API_KEY=你的API密钥
```

`config/model.json` 包含服务地址、模型名、网络空闲等待、上下文窗口、工具调用及输出能力等配置。更换模型服务时，应按实际接口能力调整；仅修改模型名不保证兼容。

### 3. 启动

```powershell
.\.venv\Scripts\python.exe -m repoagent.web --model-config config/model.json --env-file .env --initial-model-source live --output-dir work/web-graph-v3 --usage-ledger work/web-graph-v3/usage.sqlite3 --port 8765
```

如需直接挂载本地 Git 仓库，可追加 `--repo demo=./example-repository`（可重复指定多个）。在浏览器打开 **http://127.0.0.1:8765/**。按 `Ctrl+C` 停止；再次使用同一命令启动即可沿用数据。端口已被占用时，可把 `--port` 改为其他空闲端口。

服务仅监听本机地址。启动本身不会调用模型；提问时，问题、所需历史与选中的源码会发送给配置的模型服务，费用由该 API 账户承担。

### 4. 添加仓库并提问

1. 打开“仓库池”，添加公开 GitHub 仓库 URL，可指定分支、标签或完整提交号。
2. 等待仓库目录准备完成，再新建对话，选择仓库版本。
3. 输入问题；需要时附加日志，调整回答详略或原生思考选项。
4. 展开引用核对原文，继续追问。

一个对话的仓库范围和版本在创建后固定。需要分析另一个固定版本时，新建对话即可。运行设置可调整后续任务的请求次数、整题时限、摘要和上下文保护参数；已运行的任务保持启动时的参数。

## 不配置密钥，先看界面

```powershell
.\.venv\Scripts\python.exe -m repoagent.web --mock-script examples/offline.json --output-dir work/offline-graph-v3 --port 8766
```

打开 **http://127.0.0.1:8766/**。此模式使用预设响应，不具备任意问题的理解能力，也不调用模型；初始仓库池为空。主动添加仓库仍会访问 GitHub。

## GitHub 连接

默认匿名访问公开 GitHub 仓库，受 GitHub 请求额度限制。若需要使用自己的 GitHub 令牌，可新建本机文件 `.env.github`：

```dotenv
GITHUB_TOKEN=你的GitHub令牌
```

在启动命令中追加：

```text
--github-token-env GITHUB_TOKEN --github-env-file .env.github
```

GitHub 令牌和模型密钥应分别配置。令牌不会将产品的访问范围扩展到私有仓库。

## 数据与隐私

- 对话、源码缓存、引用、检查点和用量记录保存在启动命令指定的 `work/web-graph-v3` 中，不包含在本仓库中。
- 备份前先停止服务，再复制完整数据目录；不同服务不要共用一个数据目录。
- 不要提交 `.env`、实际配置、运行数据或日志；项目的 `.gitignore` 已排除常见路径。
- 升级时使用与版本匹配的数据目录；本版不自动迁移旧版本数据库。
- 流式内容在引用检查和保存完成前属于草稿。请求用量未知时不会自动重复发送；自动继续默认关闭。

## 当前限制

- 支持公开 GitHub 仓库与本地 Git 仓库（CLI `prepare` 与 Web `--repo NAME=PATH[@REF]`），暂不支持私有 GitHub 仓库鉴权克隆。
- 静态代码图谱基于 Tree-sitter 语法与静态导入/继承解析，不能替代完整运行时类型推断、动态反射或宏展开；覆盖与未绑定引用由工具显式报告。
- 有效引用只能确认来源和位置，不能保证结论完全正确；运行行为还需要测试、日志或其他证据。

## 项目结构

```text
.
├─ README.md
├─ CHANGELOG.md
├─ CONTRIBUTING.md
├─ TOOL-CONTRACT.md
├─ .env.example
├─ config/
│  ├─ deepseek-model.example.json
│  ├─ embed-openai.example.json
│  └─ memp-global-seed.json
├─ examples/offline.json
└─ python/
   ├─ pyproject.toml
   ├─ src/repoagent/
   │  ├─ graph_v3/     # 固定提交、SQLite 静态图谱、只读工具、自由 Markdown 协议与 memory/（MemP）
   │  ├─ web/          # 本地 Web 服务、会话池与前端静态资源
   │  ├─ application/  # 任务生命周期与中断恢复协调
   │  ├─ execution/    # 契约、模型会话、检查点、用量账本与发布
   │  ├─ repositories/ # GitHub 来源、文本解码与仓库存储
   │  ├─ snapshots/    # 语言识别与符号提取
   │  ├─ tools/        # 工具注册表与分派器
   │  └─ models/       # 模型适配、KV 缓存上下文、Markup/JSON 容错与 token 计量
   └─ tests/           # 66 项离线自动化单测
```

## 许可与第三方资源

RepoAgent 尚未声明项目许可证。

前端使用的 Marked 保留其 [MIT 许可](python/src/repoagent/web/static/marked-LICENSE.txt)和[第三方声明](python/src/repoagent/web/static/THIRD_PARTY.txt)。内置 tokenizer 的来源与校验值见[来源说明](python/src/repoagent/models/assets/PROVENANCE.md)。
