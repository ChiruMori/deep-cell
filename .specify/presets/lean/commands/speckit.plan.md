---
description: 根据项目事实为功能迭代制定实施计划
---

## 用户输入

```text
$ARGUMENTS
```

## 流程

1. 从 `.specify/feature.json` 读取当前功能目录。
2. 阅读宪章、`AGENTS.md`、`spec.md` 和相关 `docs/` 专题。
3. 检查仓库结构和 `package.json`、`requirements.txt` 等配置，只陈述实际存在的工具和依赖。
4. 使用中文生成 `plan.md`，说明设计、影响文件、接口或数据流、风险、测试隔离方案和当前可执行的验证命令。
5. 计划涉及 Python 环境时使用 uv 管理虚拟环境，当前依赖清单仍为 `requirements.txt`。不要假设项目已配置 `uv sync` 所需的项目元数据。
6. 依据宪章检查测试、可维护性、文档更新和 Git 交付要求。
