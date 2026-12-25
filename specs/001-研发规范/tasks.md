# 实施任务 项目研发规范与 Codex 协作基线

**需求** `spec.md`  
**计划** `plan.md`

## 仓库梳理

- [x] T001 检查仓库目录、前后端入口、WebSocket 路由、依赖脚本、Speckit 初始化内容和工作区状态
- [x] T002 确认当前没有测试脚本、测试运行器或 `pyproject.toml`

## 文档与规则

- [x] T003 建立中文宪章、`AGENTS.md` 和 README 用户及贡献者入口
- [x] T004 建立 `docs/` 目录页、架构流程、测试、编码、Speckit 和 Git 专题文档
- [x] T005 更新 Speckit 模板与 Codex 技能规则，确保新增行为安排单元测试
- [x] T006 记录 uv 管理 Python 虚拟环境的方式并忽略 `.venv/`

## 验证结果

- [x] T007 检查所有新增 Markdown 相对链接，并确认文档未引用示例仓库中的钩子或检查命令
- [x] T008 执行 `pnpm build` 和 `pnpm lint`，记录真实结果

## 结果记录

- `pnpm build` 通过，Vite 报告主包超过 500 kB 的既有体积提示。
- `pnpm lint` 执行失败，报告 14 个源代码错误和 6 个警告，涉及未修改的现有前端文件。本迭代未触碰业务代码。
- 没有运行单元测试。仓库尚未配置前端或 Python 测试运行器，也没有 `test` 脚本。本迭代仅变更文档和 `.gitignore`。
- Markdown 本地链接检查通过。
- Speckit 创建目录脚本因当前本机缺少可调用的 Python 命令而失败。使用 dry-run 确认目录命名后手动建立迭代文件和被忽略的 feature 指针。
