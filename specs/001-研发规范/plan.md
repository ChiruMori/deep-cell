# 实施计划 项目研发规范与 Codex 协作基线

**迭代目录** `specs/001-研发规范`  
**日期** 2026-12-17  
**需求文档** `spec.md`

## 摘要

梳理现有代码、脚本、依赖和未提交文档，建立项目宪章与 Agent 工作规则，更新面向用户和贡献者的 README，按职责建立当前状态文档，并将测试、编码、Git 与 uv 要求写入 Speckit 模板和命令说明。

## 技术背景

- **受影响部分** 根目录说明、`docs/`、`specs/`、`.specify/`、`.agents/`
- **语言与版本** TypeScript 前端和 Python 后端
- **关键依赖** React、PixiJS、Vite、FastAPI、PyTorch、Ray
- **数据与外部边界** 文档梳理 WebSocket `/training/tick` 和 `/training/apoptosis` 数据流，不触碰服务实现
- **测试策略** 文档变更不新增业务单测，校验 Markdown 本地链接并运行现有前端构建和 lint
- **验证命令** `pnpm build`、`pnpm lint`
- **兼容与性能约束** 不修改代码或运行时行为

## 设计

在根目录增加短小的 Agent 入口，具体专题分置于 `docs/` 并由目录页引导。README 仅保留用户启动与贡献入口。项目宪章定义原则，专题文档说明具体执行方式。Speckit 模板和 Codex 命令共同约束新迭代文档使用中文、覆盖单测并如实描述项目现状。

Python 使用 uv 创建虚拟环境，当前 `requirements.txt` 继续作为依赖清单。本迭代不迁移到 uv 项目模式。

## 宪章检查

- 需求与实现可追溯。本迭代建立 `spec.md`、`plan.md` 和 `tasks.md`。
- 本次无业务代码变化，无需新增单元测试。
- 文档按用户入口、Agent 规则、架构与专题规范拆分。
- 本地链接、构建和 lint 结果记录在 `tasks.md`。
- 不满足的现存检查为 lint 的源文件错误，未纳入本次规范文档修改。

## 影响文件与目录

- `AGENTS.md` 建立 Codex 与 AI Agent 指南。
- `README.md` 更新运行和贡献入口。
- `docs/` 建立索引、架构流程及专题规范。
- `specs/` 建立本次迭代的历史记录。
- `.specify/memory/constitution.md` 更新项目治理原则。
- `.specify/templates/` 更新中文 spec、plan、tasks、checklist 和 constitution 模板。
- `.specify/presets/lean/commands/` 与 `.agents/skills/` 同步 Speckit 工作约束。
- `.gitignore` 忽略 Python 虚拟环境目录 `.venv/`。

## 风险与取舍

创建迭代目录的 Speckit 脚本调用本机 Python 读取 preset，但当前环境缺少可用的 `python` 命令。因此沿用 dry-run 确认的 `001-研发规范` 命名，手动创建历史文档和本机忽略的 `.specify/feature.json`。未安装 Python 或更改工具链。
