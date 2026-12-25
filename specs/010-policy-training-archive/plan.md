# 实施计划

## 方案

当前每个样本按角色存储 `reward` 与可选的 `actionRewards`。训练时先计算每个输出的回报，再按角色/输出计算批次基线和尺度，得到裁剪后的优势。以 Bernoulli policy-gradient 的 `-(action - probability) * advantage` 作为输出 logit 梯度，并叠加可控的熵正则。更新前向传播后续所有层，保留固定轮数 epoch、独立网络和代际 history。输出损失记录为带优势权重的策略目标加熵项，允许正负但必须有限。

训练运行期间，在 `world.trainingBatchSize > 0` 时将输出概率夹到有界区间再采样，给策略保留随机探索。训练关闭时直接按模型原始概率采样。实际样本保留网络输出对应的动作，不用环境导航覆盖动作，因此训练标签仍对应实际采样。

存档 manifest 增加可选 progress 对象，包含 `round`、`roundTime`、`time`、`stats` 和 `samples`。每个 model JSON 继续保存 shape、权重、generation 与 history。`createWorld` 后由 App 恢复进度字段和样本，场景实体按当前已保存轮次重新生成。旧档案没有 progress 时采用初始值。

## 影响文件

- `src/game/network.ts`：策略梯度、优势标准化、熵项、概率界限常量与训练损失。
- `src/game/world.ts`：训练/观察模式下策略概率采样。
- `src/game/types.ts`：存档 progress 类型。
- `src/game/archive.ts`：manifest 校验、进度打包与解析。
- `src/App.tsx`：导入后恢复模拟进度和样本缓冲。
- `src/lab/Inspector.tsx`：策略损失解释文案。
- `tests/game.test.ts`：正负动作优势、输出归因、探索概率相关验证、存档往返。
- `tests/trainer.test.ts`：公平配额与训练协议回归。
- `tests/app.test.tsx`：导入后界面进度恢复。
- `docs/项目结构与运行流程.md`：同步训练与存档当前行为。

## 测试与验证

- 新增测试全部为内存数据单测，Worker 使用既有 fake，不调用外部服务。
- 先运行 `pnpm test -- tests/game.test.ts tests/trainer.test.ts tests/app.test.tsx`。
- 再运行 `pnpm test`、`pnpm lint`、`pnpm build`、`pnpm test:e2e` 和 `git diff --check`。
- 验收策略更新使用确定性小网络和固定样本比较前后概率，不用长时随机模拟断言收敛。

## 风险控制

- 策略梯度样本相关且奖励稀疏，更新幅度可能过大或过小。使用每输出基线、标准化、优势裁剪、小步长和熵系数，并用固定小网络测试方向。
- 概率夹断仅改变采样分布，不改变推理前向值。训练关闭不夹断，保持观察时权重和策略分布不变。
- progress schema 对新字段设可选默认值，避免破坏现有 ZIP。
- 本次不改变输出维度，旧网络结构和模型权重可继续使用。

## 实际验证结果

- `pnpm test -- tests/game.test.ts tests/trainer.test.ts tests/app.test.tsx`：30 个测试通过。
- `pnpm test`：5 个测试文件、58 个测试通过。
- `pnpm lint`：通过。
- `pnpm build`：通过，TypeScript 检查及 Vite 构建成功。
- `pnpm test:e2e`：1 个浏览器流程测试通过。
- `git diff --check`：通过。

策略梯度的确定性测试验证了正优势提高对应动作概率、反向优势降低对应动作概率，且没有奖励的其他输出保持不变。存档测试验证了训练中的批次和缓冲样本、统计、轮次及模型历史往返，并验证缺少 progress 的旧档案可导入。
