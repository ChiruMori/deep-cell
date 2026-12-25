# 技术方案

## 诊断与设计

旧版将总奖励复制到每个输出，批内中心化后用 0.5 加减优势作为软标签。输出概率为 0.5 时任意标签的 BCE 均为 ln(2)，接近 0.5 的软标签即使完全拟合也接近该值。随机动作、无关奖励和稀疏机会让跨代曲线难以解释。训练标签需要直接对应可感知的机会和实际结果。

1. 在 src/game/network.ts 采用有符号逐输出反馈加权的 BCE。正反馈保留动作，负反馈反转，零反馈屏蔽。记录同批更新前后误差和有效项数。样本不足的角色独立累积，Trainer 仍用 Web Worker、校验与回滚。新存档同步输入、历史和样本约束。
2. 在 src/game/supply.ts 处理生产者储备、局部直供、装载、独立货舱及按需求配送。生产者按速率补库，按实际交付量反馈。设资源安全线和类型密度限制，优先维持防御。原十个生产者每秒合成 20，十对 B/T 基础开销 31，先调平通量再验证。
3. 在 src/game 下分离感知、能力、生命周期与诊断。补充世界坐标方向、避险、资源与行动条件，训练时探索，观察时用模型。清除只选敌方，抗体短程发射后可推动，标记便于 T 清除。近程感染和困难宿主释放均需动作，限制冷却和成本。
4. 用 World 保存短期绘制事件和诊断计数，Canvas 按模拟时间绘制，App 定期输出窗口数据。更新 Designer、Inspector、README 及 docs/。浏览器端 React、Canvas、TypeScript、Vite、fflate、zod，无服务端、无新依赖。

## 验证与风险

先写 Vitest 场景，使用内存世界、可控随机数、假 Worker、模拟 Canvas 和控制台。先运行 pnpm test tests/game.test.ts tests/entities.test.ts tests/trainer.test.ts 及新增测试，再执行 pnpm test:coverage、pnpm lint、pnpm build、pnpm test:e2e、git diff --check。浏览器验收与单测隔离。另用 Node.js 固定随机种子训练后关闭引导观察，避免仅根据损失推断效果。关注资源过剩、角色失衡、稀有样本停训、延迟结果误归因、跨轮残留和高倍速刷屏。
