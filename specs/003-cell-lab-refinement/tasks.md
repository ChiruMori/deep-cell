# 实施任务

**需求** `spec.md`

## 阶段一：规则与视图测试

- [x] T001 在 `tests/game.test.ts` 验证六种玩家贴图可唯一分配、默认新类型选择空闲样式，并拒绝重复贴图（FR-005）。
- [x] T002 在 `tests/game.test.ts` 验证自定义病原体速度/半径影响生成和接触范围，但其能力与免疫属性固定（FR-004）。
- [x] T003 在 `tests/game.test.ts` 与 `tests/trainer.test.ts` 验证训练批次选项影响触发间隔，训练中世界仍推进（FR-001、FR-003）。
- [x] T004 在存档测试中验证新增配置往返与旧版字段缺失时回退默认值（FR-006）。
- [x] T005 在 `e2e/laboratory.spec.ts` 验证运行中的模拟时间变化与 Canvas 帧像素更新（FR-001、FR-002）。

## 阶段二：实现游戏与设计器

- [x] T006 将固定步长与主线程模拟周期调整为一致的 50 ms，Canvas 订阅模拟版本并在训练期间继续绘制（FR-001、FR-002）。
- [x] T007 增加全局训练批次选项并贯穿样本采集、训练协调、ZIP 存档和恢复（FR-003、FR-006）。
- [x] T008 增加病原体配置数据及受限编辑面板，保证特殊能力、免疫和病原体寿命规则固定（FR-004）。
- [x] T009 增加三种细胞贴图并保证 SVG 预览、Canvas 绘制和类型间唯一性一致（FR-005）。

## 阶段三：清理服务端与收尾

- [x] T010 删除独立未使用的 `core/` 服务端和 `requirements.txt`，将 PyYAML 纳入 uv 项目元数据（FR-007）。
- [x] T011 更新 README、`AGENTS.md`、`.specify/memory/constitution.md` 与 `docs/项目结构与运行流程.md` 的应用依赖和运行说明（FR-007）。
- [x] T012 运行 `pnpm test`、`pnpm test:coverage`、`pnpm lint`、`pnpm build`、`pnpm test:e2e`，修复本轮回归并记录覆盖率结果（SC-001 至 SC-004）。单元测试 25 项通过，语句覆盖率 87.67%。Playwright 使用本机已有 Chromium 路径完成验收。
