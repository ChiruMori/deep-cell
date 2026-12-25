# 013 实施方案

## 约束与数据流

遵循项目宪章。React 与 Canvas 2D 展示，TypeScript 以 0.05 秒步进，Web Worker 调用现有加权 BCE 训练。沿用 Zod、fflate、Vitest、Testing Library、Playwright 与 Vite，不引入后端、运行时或在线依赖。

1. 在本轮 evaluate.mjs 中用 Vite 加载真实模块，固定训练种子和多个独立观察种子。先记录旧困难对照，调整后同流程测普通及其余难度。用真实 Trainer 和同步替身控制等待时间。75 秒看双方接触，150 秒以后看后代交付，180 秒看长期存活。按相同评价口径比较双方训练、初始及固定对手，区别于短期训练 loss。
2. definitions.ts、supply.ts 和 perception.ts 共用运输储备门槛。缺养空车优先补自身，兼顾装载和交付，允许在既有分裂规则内接续。分裂消耗与运输成本分别确认。
3. definitions.ts 集中难度参数。world.ts 按模拟时钟补充，perception.ts 依难度、视野、资源和冷却判定。abilities.ts 分离非致命攻击与清除，比例基于配置寿命，避免按剩余寿命无限衰减。T 有独立攻击间隔，标记提供距离和伤害协同，B 缩短限制和留场时间。统计攻击与清除。
4. 在 types.ts、definitions.ts 与 perception.ts 增加双方通用冲刺输出和局部输入。分别保留目标与避险方向，感知距离、相对运动和冷却。world.ts 在能力后应用冲刺，限制为一次决策。单独的机动模块按下一决策的相对位置比较普通与加速的有效进度，计入代价，反馈只归属冲刺输出。处理目标消失、感染与抗体等中断，避免与 mechanics.ts、trainer.ts 及延迟抗体重复收样。沿用现有网络训练。
5. archive.ts 新版 ZIP 校验实际网络尺寸和样本。App.tsx、src/lab/ 展示新难度、机动、受伤、货物与冷却，使用现有事件和 diagnostics.ts 计数通道。
6. 更新 README.md、docs/项目结构与运行流程.md、docs/目录.md 和本轮 results.md。关注运输过度繁殖、免疫消耗、宿主滚雪球和学习后双方机会变化。依据固定种子结果校准，记录局限。

## 验证

单测使用内存世界、固定随机源、替代 Worker、模拟 Canvas，不请求外部资源。按阶段运行 pnpm test tests/ecology.test.ts tests/entities.test.ts tests/game.test.ts 等相关文件。最终执行 pnpm test:coverage、pnpm lint、pnpm build、pnpm test:e2e、git diff --check。端到端测试单独使用本地浏览器。长时实验通过 node specs/013-adaptive-ecology/evaluate.mjs 300 normal 运行。

## 追加方案 R5

evaluate.mjs 逐批累计有逐动作反馈的样本量与总训练量，记录各角色更新次数。world.ts 根据场上威胁不足情况有间隔地补充病菌，仍受无菌区和容量限制，宿主必须由主动感染产生。mechanics.ts、trainer.ts 维护有效反馈门槛，针对代数落后的稀有角色使用小批量。后台推理期间保护稀有机会，保留配额、失败回滚、仅观察和正确的存档边界。使用 tests/trainer.test.ts、tests/ecology.test.ts 隔离验证。
