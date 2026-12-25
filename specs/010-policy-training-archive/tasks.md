# 实施任务

- [x] T001 [FR-001][FR-002] 在 `tests/game.test.ts` 添加确定性策略梯度测试，覆盖正/负优势方向、输出奖励隔离及有限 loss。
- [x] T002 [FR-003] 在 `tests/game.test.ts` 添加训练概率边界与观察模式原始概率的测试边界。
- [x] T003 [FR-001][FR-002][FR-003][FR-004] 重构 `src/game/network.ts`，实现裁剪优势的策略梯度、熵正则和策略损失历史。
- [x] T004 [FR-003] 修改 `src/game/world.ts`，只在训练开启时对采样概率施加探索上下界，并保持动作记录与执行一致。
- [x] T005 [FR-004] 更新 `src/lab/Inspector.tsx` 的 loss 文案和 `docs/项目结构与运行流程.md` 的算法说明。
- [x] T006 [FR-005][FR-006] 扩展 `src/game/types.ts`、`src/game/archive.ts`，为档案新增可选进度字段并完成 round、time、stats、samples 往返测试。
- [x] T007 [FR-006] 修改 `src/App.tsx`，导入后恢复世界进度字段与待训练样本，兼容不含 progress 的旧档案。
- [x] T008 [FR-001][FR-003][FR-005] 运行受影响单测，完成全量测试、lint、build、E2E 与差异检查，记录实际结果。
