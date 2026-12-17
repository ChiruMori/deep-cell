# 深度学习细胞生命游戏

一个以零玩家方式观察细胞演化的浏览器实验。玩家配置细胞类型、行为能力和全连接神经网络，启动后由模拟规则与策略梯度训练驱动细胞行动。

## 当前功能

- 配置细胞外观、生命、养料、感知、移动、免疫与能力，并设置网络隐层。
- 在浏览器画布运行模拟，查看细胞状态、网络连接权重、代际和训练损失。
- 选择简单、普通或困难病菌规则，暂停、继续、重置和调整模拟速度。
- 在 Web Worker 中训练网络，训练期间模拟继续使用上一代模型。
- 导出或导入包含细胞配置、模型和训练历史的 ZIP 存档。

游戏目前以内存中的浏览器模拟为主流程，无需启动 Python 服务。`core/` 中的 FastAPI 与训练代码是历史后端，尚未接入本游戏实验室。

## 环境与运行

需要 Node.js 和 pnpm。Python 部分的虚拟环境使用 uv 管理，项目 Python 依赖仍按仓库现有清单安装。

```powershell
pnpm install
pnpm dev
```

终端会显示本地访问地址。生产构建使用 `pnpm build`，本地预览使用 `pnpm preview`。

需要运行历史 Python 服务时，按现有 `requirements.txt` 安装依赖：

```powershell
uv venv
.\.venv\Scripts\Activate.ps1
uv pip install -r requirements.txt
python -m uvicorn core.main:app --reload
```

`pyproject.toml` 当前用于项目元数据，Python 依赖清单仍是 `requirements.txt`。游戏实验室当前不依赖历史服务。

## 检查与测试

```powershell
pnpm test
pnpm test:coverage
pnpm lint
pnpm build
```

测试为本地隔离单测，不连接外部服务。覆盖率用于审查参考，不设硬性门槛。Lint 当前仍包含未迁移的历史源码，若检查失败需区分本轮代码与历史问题。

## 参与开发

Codex 是本项目主要 AI 开发工具，开发协作使用中文。开始前阅读 [`AGENTS.md`](AGENTS.md)，再根据任务查看 [`docs/目录.md`](docs/目录.md) 指向的专题文档。较大功能通过 Speckit 在 `specs/` 中记录需求、方案、任务和进度，当前研发规范与架构说明维护在 `docs/`。

新增或修改业务代码时应同步补充隔离单测，并更新受影响的项目现状文档。分支与提交要求见 [`docs/Git协作规范.md`](docs/Git协作规范.md)。
