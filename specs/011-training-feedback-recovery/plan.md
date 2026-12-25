# 实施计划

## 方案

先修复 App 的运行状态分支。`start` 在已经存在 `World` 时只切换 `running`，导入流程将 progress 深拷贝到新世界，并创建新的 `Trainer` 绑定同一世界。导出继续包含普通样本和正在 Worker 中的批次样本，避免导出窗口期间丢失待训练数据。

训练器保留按角色公平配额和 Worker 原子切换。`network.ts` 将优势转换为每个输出的有界动作目标，使用 BCE 对应的 logit 梯度更新网络。训练后在同一批次上重新计算平均 BCE 写入 history。优势为零的输出不产生梯度，从而隔离无关输出。记录值保持非负、有限且可跨代比较。

`world.ts` 在训练开启时把模型输出与 `movementGuidance` 产生的目标方向做有限混合，再经过探索概率边界采样。样本仍记录实际执行动作。即时方向奖励缩小为塑形项，结果奖励继续由 `abilities.ts` 和 `mechanics.ts` 归因到当前 sample。增加低幅生存反馈，使长期存活、资源维持和合理合作具有可学习信号。

## 影响文件

- `src/App.tsx`：修复新建与继续演化的生命周期分支，深拷贝导入 progress。
- `src/game/network.ts`：动作目标、BCE 梯度、非负 loss、行为引导概率。
- `src/game/world.ts`：训练采样时使用目标方向混合，并保留观察模式原始概率。
- `src/game/mechanics.ts`：缩小方向塑形奖励，统一生存与结果反馈边界。
- `src/game/types.ts`、`src/game/archive.ts`：兼容 progress 和训练历史字段。
- `src/lab/Inspector.tsx`、`docs/项目结构与运行流程.md`：同步 loss 和恢复说明。
- `tests/game.test.ts`、`tests/trainer.test.ts`、`tests/app.test.tsx`：新增恢复、loss、引导和反馈归因测试。

## 测试与验证

- 先运行 `pnpm test -- tests/game.test.ts tests/trainer.test.ts tests/app.test.tsx`。
- 再运行 `pnpm test`、`pnpm lint`、`pnpm build` 和 `git diff --check`。
- 浏览器依赖可用时运行 `pnpm test:e2e`。
- 所有测试使用固定随机数、内存 World 和 fake Worker，不连接网络或外部服务。

## 风险控制

- BCE 更新仍以中心化优势为方向信号，学习率、目标范围和梯度裁剪限制单批次变化。
- 环境引导只作用于训练采样，不改写模型输出，观察模式不会掩盖策略本身。
- 导入时对 progress 做结构化拷贝，避免后续 Worker 或 UI 修改原始档案对象。
- 旧档案缺少 progress 时使用既有初始进度默认值。

## 实际验证结果

- `pnpm test -- tests/entities.test.ts tests/game.test.ts tests/trainer.test.ts tests/app.test.tsx`：58 个测试通过。
- `pnpm test`：5 个测试文件、60 个测试通过。
- `pnpm test:e2e`：1 个浏览器流程测试通过。
- `pnpm lint`：通过。
- `pnpm build`：通过，TypeScript 检查和 Vite 构建成功。
- `git diff --check`：通过。Git 仅提示现有文件的 LF/CRLF 转换警告，没有差异格式错误。
