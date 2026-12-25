# 实施计划

**迭代目录** `specs/005-fair-world-training`
**日期** 2026-12-18

## 技术方案

继续使用浏览器端 TypeScript 模拟与 Web Worker。`mechanics.ts` 统一环面距离和坐标折返，`world.ts` 在每步移动后执行确定性碰撞消解。碰撞以半径平方估算质量，沿最小环面位移分开个体，并只在双方接近时应用法向速度冲量。

训练器从世界活跃策略和缓存样本推导当前角色集合，将混合样本按角色独立统计。每角色最低配额为 `max(16, ceil(trainingBatchSize / roleCount))`，总配额至少达到全局批次大小。每角色等量 FIFO 样本提交 Worker，剩余样本留在世界缓冲。缺席且无缓冲的策略不更新，也不记空代。Worker 校验只对本批角色要求代数加一，其他模型必须保持不变。

训练在各角色内部按样本奖励计算基线，分别叠加逐动作奖励并得到有界 advantage。以 `clamp(p - (p - action) * 0.2 * advantage, 0, 1)` 调整软目标，使用 BCE 的误差反传更新全连接网络，并报告平均 BCE。算法说明明确该 loss 是拟合奖励引导行为的诊断值。

## 受影响模块

- `src/game/mechanics.ts` 环面距离、跨界初始坐标、接触和能力使用距离。
- `src/game/world.ts` 折返移动、跨界感知/追逐与碰撞处理、健康角色全灭换轮。
- `src/game/definitions.ts` 六类默认角色、唯一贴图、合法分化目标和默认值校验。
- `src/game/trainer.ts` 按角色门槛切批、保留余样、角色化代数验证及失败回滚。
- `src/game/network.ts` 角色内优势计算、软目标 BCE 梯度、空角色不增加代数。
- `src/App.tsx` 允许运行期间切换训练频率；关闭时 `Trainer.cancel` 终止 Worker 并回滚当前批次。训练关闭后继续推理与模拟，不采样或更新模型。ZIP 支持关闭值并保留各策略不同代数。
- `src/lab/WorldCanvas.tsx` 绘制跨界个体的对侧副本并按环面距离响应点击；`src/lab/Inspector.tsx` 解释新的 loss 指标。
- `tests/game.test.ts`、`tests/trainer.test.ts` 增加纯内存确定性规则测试。
- `tests/app.test.tsx` 验证开始实验后仍可切换训练模式。
- `docs/项目结构与运行流程.md` 更新世界几何、默认细胞和训练机制。

## 验证

- `pnpm test -- tests/game.test.ts tests/trainer.test.ts`
- `pnpm test -- tests/app.test.tsx`
- `pnpm test`
- `pnpm test:coverage`（输出覆盖率，不设阈值）
- `pnpm lint`
- `pnpm build`
- `git diff --check`

单元测试使用内存世界、固定随机数与 Worker stub，不启动浏览器 Worker、网络、数据库或容器。风险重点为环面最短向量符号、宽批次下角色门槛总和、worker 失败时未提交余样恢复，以及默认六网均满足神经元预算。
