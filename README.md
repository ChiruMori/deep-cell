# 深度学习细胞生命游戏

一个以零玩家方式观察细胞演化的浏览器实验。玩家配置细胞类型、行为能力和全连接神经网络，启动后由模拟规则与策略梯度训练驱动细胞行动。

## 当前功能

- 配置细胞与病原体的外观、感知、速度和行为规则，并设置神经网络隐层。
- 在浏览器画布实时观察模拟与训练，查看细胞状态、网络权重、代际和训练损失。
- 选择简单、普通或困难病菌规则，暂停、继续、重置和调整模拟速度与训练频率。
- 使用 Web Worker 训练网络，训练期间模拟继续使用上一代模型。
- 导出或导入包含细胞配置、病原体设置、模型和训练历史的 ZIP 存档。

游戏完全在浏览器中模拟和训练，不包含或依赖后端服务、数据库或外部 API。

## 环境与运行

需要 Node.js 和 pnpm。

```powershell
pnpm install
pnpm dev
```

终端会显示本地访问地址。生产构建使用 `pnpm build`，本地预览使用 `pnpm preview`。

只有执行 Speckit 的 Python 文档辅助脚本时才需要 Python 与 uv。运行 `uv sync` 安装 `pyproject.toml` 声明的工具依赖。游戏安装、测试与运行无需 Python 环境。

## 检查与测试

```powershell
pnpm test
pnpm test:coverage
pnpm lint
pnpm build
pnpm test:e2e
```

测试为本地隔离单测，不连接外部服务。覆盖率用于审查参考，不设硬性门槛。首次运行浏览器验收前，可通过 `pnpm exec playwright install chromium` 安装 Chromium。

## 参与开发

Codex 是本项目主要 AI 开发工具，开发协作使用中文。开始前阅读 [`AGENTS.md`](AGENTS.md)，再根据任务查看 [`docs/目录.md`](docs/目录.md) 指向的专题文档。较大功能通过 Speckit 在 `specs/` 中记录需求、方案、任务和进度，当前研发规范与架构说明维护在 `docs/`。

新增或修改业务代码时应同步补充隔离单测，并更新受影响的项目现状文档。分支与提交要求见 [`docs/Git协作规范.md`](docs/Git协作规范.md)。
