# OaK 实验入口

OaK 用一份领域本体约束多个固定 commit 的仓库图谱。组合查证工具沿图谱关系检索证据，返回可回到源码核对的位置。图谱按仓库和构建所选的源码窗口抽取，覆盖程度随输入而变。

## 混合导航

- 答题上下文包含精简本体。模型可通过 `list_entities` 按类浏览或搜索图谱中的实体。
- 找到实体时，工具返回是否存在可用的首跳。组合查证空查且能辨认实体时，宿主再给出可用的组合函数候选。
- 新生成的组合函数说明使用 `four-line-v2`。四行分别描述用途、适用条件、查询输入和结果。示例使用类型占位符。
- `oak` 只启用 OaK 工具，`oak_with_source` 同时提供普通源码工具。普通 RepoAgent 可从原入口运行。

## 准备本地运行

从仓库根目录使用 Python 3.12 安装 `./python`。按 [模型配置样例](../../config/oak-models.example.json) 为建模、建图、组装、作答和裁判分别配置 API 地址、模型名和环境变量名。把自己的凭据放在环境变量或仓库外的本地文件中，按各命令的 `--help` 指定配置和凭据路径。

准备题集、固定 commit 的源码仓库与本地题目选择清单。初始建模清单使用 `dataset_sha256` 固定题集版本，`construction` 列出选题行号、仓库、语料目录和源码窗口。可以通过 `prepare.py` 和 `prepare_construction_benchmark.py` 的 `--selection` 指定清单。构建与迭代入口见 `round_build.py --help`、`compose.py --help` 和 `refinement_cli.py --help`。

已有验证过的清单时，可以离线准备混合导航作答清单。

```text
python scripts/oak/paired.py validated.json hybrid.json --prepare-run oak --oak-hybrid-navigation
```

使用 `--no-oak-navigation` 可准备关闭导航的对照。需要打包匿名评测和收取评分时，通过 `--agentbench` 指向本地的 AgentBench。真实模型请求与离线准备分开执行。

## 离线验证

```text
python -m pytest scripts/oak
python -m pytest python/tests/test_oak_benchmark.py python/tests/test_oak_composition.py python/tests/test_oak_react.py python/tests/test_oak_refinement.py
```

如果安装了本地 AgentBench，可以把 `REPOAGENT_AGENTBENCH_ROOT` 指向其目录，以启用额外的匿名评测集成测试。
