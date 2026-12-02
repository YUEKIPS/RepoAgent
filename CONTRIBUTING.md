# RepoAgent 贡献指南

## 版本命名

- 公开版本沿用已有的产品版本线，标签采用 `vMAJOR.MINOR.PATCH`。不兼容的公开接口或数据契约变更增加 `MAJOR`，兼容的新功能增加 `MINOR`，兼容的修复增加 `PATCH`。公开接口包括 CLI 参数、对外配置和承诺可读的数据格式。[Semantic Versioning](https://semver.org/spec/v2.0.0.html)
- 候选版使用 `vMAJOR.MINOR.PATCH-rc.N`，从 `rc.1` 开始。以 `v1.2.0-rc.1` 为例，Git 标签、GitHub 预发行标题和公开说明使用这个写法，Python 包使用规范化写法 `1.2.0rc1`。[Python 版本规范](https://packaging.python.org/en/latest/specifications/version-specifiers/#pre-releases)
- 发布时核对 `python/pyproject.toml`、运行时版本、README、更新记录和 wheel 元数据。从标签对应的同一提交构建发行包。已经发布的标签和产物按原版本保留。
- 分支按任务命名，例如 `codex/graph-search` 或 `antigravity/tool-routing`。用 commit SHA 固定协作基线和实验结果。内部实验编号可以留在评测记录里，公开版本沿用上面的格式。

## 提交格式

提交标题采用 `type(scope): summary`。`scope` 可省略，填写 `graph`、`tools`、`evidence` 等受影响模块。摘要用一句话写清改动。[Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/)

- `feat` 新功能，`fix` 缺陷修复，`perf` 性能改进，`refactor` 保持外部行为的重构。
- `docs` 文档，`test` 测试，`build` 构建或打包，`ci` 持续集成，`chore` 仓库维护。

```text
feat(graph): add relation filters
fix(evidence): preserve citation ranges across pages
docs: document versioning and commit conventions
```

不兼容的变更在标题的冒号前加 `!`，并在提交末尾用 `BREAKING CHANGE:` 写明影响和迁移方式。

```text
feat(session)!: change the persisted session schema

BREAKING CHANGE: Earlier session data requires migration before it can be opened.
```

一次提交围绕一项可独立理解的改动。提交前检查实际暂存的文件，排除本地密钥、原始模型调用记录和私有产物。PR 写明行为变化、实际验证结果和需要迁移的地方。采用 squash 合并时，最终提交标题也沿用上述格式。
