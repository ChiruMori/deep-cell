# 实施任务

- [x] T001 [FR1–5] 先更新 tests/game.test.ts、tests/entities.test.ts、tests/trainer.test.ts，新增 tests/diagnostics.test.ts，定义逐轴训练、真实供给、感染与协作、短期动画和限频验收。
- [x] T002 [FR1,5] 修改 src/game/network.ts、trainer.ts、types.ts、archive.ts，验证损失含义、稀有角色与新存档。
- [x] T003 [FR2,3] 修改 src/game/definitions.ts、mechanics.ts、world.ts、abilities.ts，拆出 supply.ts 与感知决策，验证养料守恒、导航、分裂、抗体归因、清除和感染。
- [x] T004 [FR4] 在 src/game/diagnostics.ts、src/App.tsx、src/lab/ 实现快照、绘制、控制台与界面，验证限频、重置和暂停。
- [x] T005 [FR1–5] 用 Node.js 固定种子模拟，检查训练与独立观察的差异，按测量结果调整并补充测试。
- [x] T006 [FR5] 同步 README.md、docs/项目结构与运行流程.md、docs/目录.md，执行计划中的测试、覆盖率、lint、构建、浏览器验收与差异检查，记录结果。


## 验证记录

- 受影响的策略、能力、供给、协调器、诊断和组件测试均通过。全量 `pnpm test:coverage` 共 6 个文件、64 个用例，行覆盖率 97.30%，分支覆盖率 90.59%。
- `pnpm lint`、`pnpm build`、`pnpm test:e2e` 及 `git diff --check` 通过。两项浏览器验收包含真实 Worker 训练、暂停和控制台首窗输出。
- 运行 `node specs/012-immune-supply-learning/evaluate.mjs 1000`。训练批次、三组对照、调参依据和局限见 [results.md](results.md)。
