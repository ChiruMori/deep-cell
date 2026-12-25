# 实施任务

- [x] T001 [FR-001] 为 `tests/app.test.tsx` 增加导入后继续演化的回归测试，确认已有世界不会被新建并保留 `T+` 进度。
- [x] T002 [FR-002][FR-003] 为 `tests/game.test.ts` 增加非负 BCE loss、重复优化下降、正负优势方向和零方差输出隔离测试。
- [x] T003 [FR-004][FR-005] 为 `tests/game.test.ts` 增加训练引导概率、观察模式原始概率及关键反馈归因测试。
- [x] T004 [FR-001][FR-006] 修改 `src/App.tsx`、`src/game/archive.ts` 和 `src/game/types.ts`，修复继续运行分支并深拷贝恢复进度。
- [x] T005 [FR-002][FR-003] 重构 `src/game/network.ts`，实现奖励引导的有界 BCE 更新和可比较 loss 历史。
- [x] T006 [FR-004] 修改 `src/game/world.ts`，将环境目标作为训练期的有限采样引导，关闭训练时不使用引导。
- [x] T007 [FR-005] 修改 `src/game/mechanics.ts` 和必要的 `src/game/abilities.ts` 反馈尺度，保证即时塑形较小、结果奖励有边界且归因明确。
- [x] T008 [FR-007] 更新 `src/lab/Inspector.tsx` 与 `docs/项目结构与运行流程.md`，解释 BCE loss 和恢复后的继续训练行为。
- [x] T009 [FR-001][FR-002][FR-004][FR-005] 运行受影响单测及全量测试、lint、build、差异检查，记录真实结果并完成任务勾选。

