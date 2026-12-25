# 实现任务

**需求来源** `spec.md`

## 阶段一：奖励和策略模型测试

- [x] T001 在 `tests/game.test.ts` 增加奖励样本路由、缺少 pending 时延迟奖励、样本奖励封顶及死亡结算测试（FR-001、FR-003、FR-008）。
- [x] T002 增加攻击正常目标惩罚、清除威胁奖励及邻近防御细胞广播对象测试（FR-002、FR-003）。
- [x] T003 增加感染广播、养料转移按实际数量奖励、缺养死亡传递者惩罚与病原体到期惩罚测试（FR-003、FR-004、FR-006）。
- [x] T004 增加感染角色模型独立、策略输出维度、成功生成感染奖励和感染者被清除惩罚测试（FR-001、FR-005）。
- [x] T005 增加寿命抖动可复现、差分化祖先样本延迟结算且不重复提交测试（FR-004、FR-007）。
- [x] T006 在 `tests/trainer.test.ts` 增加感染模型一同原子训练、失败回滚和训练中新增奖励安全缓冲测试（FR-001、FR-007）。

## 阶段二：实现反馈与感染策略

- [x] T007 在 `src/game/types.ts`、`definitions.ts` 定义感染设置、策略键、奖励缓冲、分化信用和模型角色，并设置新细胞默认养料消耗为 1（FR-001、FR-005、FR-010、FR-011）。
- [x] T008 在 `src/game/mechanics.ts` 实现各角色样本奖励归属、延迟反馈、邻近选择、终止奖励和有界移动目标反馈（FR-002、FR-003、FR-008）。
- [x] T009 在 `src/game/abilities.ts` 实现带目标类别反馈的杀伤、按实际数量奖励的转移和感染宿主尝试生成病原体（FR-002、FR-005、FR-006）。
- [x] T010 在 `src/game/world.ts` 实现寿命抖动、有限病原体寿命、感染策略决策/样本和困难模式行为传播，替换原定时感染扩散（FR-001、FR-004、FR-005）。
- [x] T011 在 `src/game/trainer.ts` 保障延迟样本在训练批次冻结期间不会被清除或写入不可变批次（FR-001、FR-007）。
- [x] T012 在 `src/game/archive.ts` 存档、导入感染宿主配置及新增模型，同时兼容缺失新配置的格式 1 存档（FR-001、FR-010）。

## 阶段三：界面只读浏览和可观察性

- [x] T013 在 `tests/app.test.tsx` 覆盖实验启动后可切换细胞类型浏览、所有编辑控件只读、感染设置可见和默认养料消耗值为 1（FR-009、FR-010、FR-011）。
- [x] T014 在 `src/lab/Designer.tsx` 分离类型浏览与编辑禁用状态，并为感染宿主增加实验前配置面板（FR-009、FR-010）。
- [x] T015 在 `src/lab/Inspector.tsx`、`NetworkDiagram.tsx`、`WorldCanvas.tsx` 展示感染定义、独立感染网络和训练损失纵轴刻度（FR-005、FR-011）。
- [x] T016 在 `src/App.tsx` 核验并实现暂停恢复不重建 Trainer、不清空批次或在途训练任务，接通感染配置归档和选中查看（FR-009、FR-010）。
- [x] T017 在 `e2e/laboratory.spec.ts` 验证暂停期间模拟时间/画布停止、训练状态保留、配置保持禁用，恢复后继续推进（FR-009）。

## 阶段四：移除 Python 辅助运行时
- [x] T018 将 `.specify/scripts/powershell/markdown_sections.py` 和 `common.ps1` 内的 Python/YAML 处理迁移到仓库 Node.js 辅助脚本，并为解析与 Markdown 区段替换添加隔离单测。
- [x] T019 删除 `pyproject.toml`、`uv.lock`、`.python-version` 与仅服务于 Speckit 的 PyYAML 环境，更新 Speckit 集成清单中迁移文件的校验摘要，并验证 PowerShell Speckit 模板解析流程。

## 阶段五：当前状态文档与验证

- [x] T020 更新 `AGENTS.md`、`README.md`、`.specify/memory/constitution.md`、模板与相关 `docs/`，说明 Node.js 工具链、角色策略和样本结算（FR-012）。
- [x] T021 运行 `pnpm test`、`pnpm test:coverage`、`pnpm lint`、`pnpm build` 和 `pnpm test:e2e`，记录验收结果，覆盖率仅作为报告项。
