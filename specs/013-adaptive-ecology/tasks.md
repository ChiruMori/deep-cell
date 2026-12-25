# 013 实现进度

- [x] T01 R1–R3 建立 evaluate.mjs，运行旧困难的固定种子对照，先定义长期验证口径。
- [x] T02 R1–R2 在 tests/ecology.test.ts、tests/entities.test.ts、tests/game.test.ts 先定义繁衍、补给、伤害和难度边界。
- [x] T03 R1 在 src/game/definitions.ts、supply.ts、perception.ts 实现补给及运输者繁衍，运行对应测试。
- [x] T04 R2 在 src/game/definitions.ts、types.ts、world.ts、mechanics.ts、abilities.ts、perception.ts 实现难度和交战，验证计数、反馈与视野。
- [x] T05 R3–R4 在 tests/ecology.test.ts、tests/game.test.ts、tests/entities.test.ts、tests/app.test.tsx 先定义冲刺及输入输出、存档测试。
- [x] T06 R3–R4 实现 src/game/ 机动、感知和逐动作反馈，更新 archive.ts 与样本维度，运行针对性单测。
- [x] T06a R5 在 tests/trainer.test.ts、tests/ecology.test.ts 先定义稀有角色组批、补充和回滚规则。
- [x] T06b R5 在 src/game/world.ts、trainer.ts、mechanics.ts 实现受限补充和稀有角色训练，核实有效样本数和代差。
- [x] T07 R2–R4 用 tests/app.test.tsx、tests/diagnostics.test.ts、e2e/laboratory.spec.ts 覆盖界面、诊断和绘制，再同步 src/App.tsx、src/lab/。
- [x] T08 R1–R5 运行本轮 evaluate.mjs，检查多场训练和长时观察，依据结果调整并记录 results.md。
- [x] T09 R1–R5 更新 README.md 和 docs/ 的现状，执行 pnpm test:coverage、pnpm lint、pnpm build、pnpm test:e2e 与 git diff --check，核对验收。

## 验证记录

- 相关单测先行。补充验证生产者应急分配、低储备带货导航、冷却残差、队列满载回滚及目标相对运动。
- pnpm test:coverage 通过 7 个文件的 90 项单测。总体行覆盖率 97.50%，分支覆盖率 91.72%，函数覆盖率 76.25%。游戏模块行覆盖率 99.66%。
- pnpm lint、pnpm build、git diff --check 及 node --check specs/013-adaptive-ecology/evaluate.mjs 通过。pnpm test:e2e 的两项浏览器测试通过，包含真实 Worker。
- 长时对照、调参记录、有效样本与代差见 [results.md](results.md)。两组 300 批和一组 1000 批观察均有后代交付和双方对抗。宿主代差缩小，仍受主动感染次数限制。
