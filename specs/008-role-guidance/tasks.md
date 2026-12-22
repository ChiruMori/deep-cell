# 实施任务

## 1. 角色目标与移动动作对齐

- [x] T001 [FR-001] 编写运动采样动作与实际速度方向一致的测试，定位于 `tests/entities.test.ts`。
- [x] T002 [FR-002] 为生产者、运输者、免疫细胞、病原体、宿主的最近目标与威胁规避场景编写测试。
- [x] T003 [FR-001][FR-002] 在 `src/game/world.ts` 和必要的 mechanics 模块实现角色引导向量，并让采样动作控制实际运动。
- [x] T004 [FR-003] 增加逐轴方向匹配奖励测试，并在 `src/game/world.ts` 写入有界移动 action reward。

## 2. 能力约束与训练反馈

- [x] T005 [FR-004] 编写 B 细胞无目标不释放、近距离有效释放和冷却测试。
- [x] T006 [FR-004] 在 `src/game/types.ts`、`mechanics.ts`、`world.ts` 和 `abilities.ts` 实现独立能力冷却与命中条件。
- [x] T007 [FR-005] 回归验证免疫T清除、病原体感染、宿主传播、资源吸收和运输行为反馈。
- [x] T008 [FR-006] 验证模型输入输出形状及旧权重结构未变化。

## 3. 文档和验证

- [x] T009 更新 `docs/项目结构与运行流程.md`。
- [x] T010 运行 `pnpm test`、`pnpm test:coverage`、`pnpm lint`、`pnpm build`、`pnpm test:e2e`、`git diff --check` 并记录结果。

## 验证结果

- `pnpm test`：通过，5 个测试文件、51 个测试。
- `pnpm test:coverage`：通过，语句覆盖率 89.92%。覆盖率用于参考，不设通过门槛。
- `pnpm lint`：通过。
- `pnpm build`：通过。
- `pnpm test:e2e`：通过，1 个浏览器验收场景。
- `git diff --check`：通过。Git 提示部分工作区文件可能在后续写入时转换换行符，不影响本次空白检查。
