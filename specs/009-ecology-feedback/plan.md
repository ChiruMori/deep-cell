# 实施计划

## 现状与边界

项目使用浏览器端 React、TypeScript、Canvas 2D、Vitest、Playwright 和 Web Worker。loss 历史在 `src/game/network.ts` 截断为 100 点，`src/lab/Inspector.tsx` 又截断为 100 点。模拟新轮条件位于 `src/game/world.ts::stepWorld`。养料结构和感知、奖励辅助在 `src/game/types.ts` 与 `mechanics.ts`，生产及运输动作在 `src/game/abilities.ts`。样式枚举在 `types.ts`，校验与默认配置在 `definitions.ts`，SVG 预览及 Canvas 绘制在 `src/lab/cell-art.ts`。

## 设计

- 将网络历史上限与检查器可视窗口统一设为 1000。图表采样保持每代一个点，不引入降采样或新依赖。
- 抽出纯条件判断函数：训练启用时统计活细胞数与策略 ID 数，满足任何条件则开始新轮。策略 ID 按宿主独立策略识别，病原体计为一种。
- 为养料增加可选的来源策略样本引用。生产能力生成颗粒时记录当前决策样本。实体被吸收或运输交付时，仅当来源样本仍在待训练样本集合或来源细胞 pending 中，才写入小额有界使用反馈，避免修改已完成代际的数据。
- 运输能力采用同一输出控制阶段行为：未携带时为拾取，携带时只有动作开启且附近存在可接收养料的友方才交付，否则保留货物。交付将最多 50 养料转入目标存储并移除实体。按缺口决定部分/完整转移，不能超过接收上限。
- 运输者默认关闭分裂能力，避免默认角色目标和资源成本被增殖行为挤占。用户仍可在设计器自行开启。
- 有用的接收与生产结果分开归因到动作输出，不修改输入输出形状。补充辨识和受益行为测试，核对已有负值距离衰减输入。
- 贴图新增 pentagon、hexagon、heptagon、octagon 及一个异形 pathogen 样式。定义复用既有圆形/凸多边形绘制和 SVG 预览几何，默认玩家角色选择不同多边形，病原体采用异形和高对比颜色。保留旧枚举值以兼容已有设置档案。

## 主要修改文件

- `src/game/types.ts`、`definitions.ts`：样式枚举、来源样本字段、默认样式及运输者默认能力。
- `src/game/mechanics.ts`、`abilities.ts`：资源来源归因与直接交付闭环。
- `src/game/world.ts`：有条件的回合结束判断。
- `src/game/network.ts`、`src/lab/Inspector.tsx`：1000 代历史与图表。
- `src/lab/cell-art.ts`：Canvas 和 SVG 的新增几何。
- `tests/entities.test.ts`、`tests/game.test.ts`、`tests/trainer.test.ts`、`tests/app.test.tsx`：独立回归测试。
- `docs/项目结构与运行流程.md` 与 `specs/目录.md`：同步现状和迭代索引。

## 风险与控制

- 来源样本可能在多轮之后已训练完成。只对仍可变更的 pending 或未提交样本记账，避免伪称奖励影响过往模型。
- 交付成功的判断必须基于真实接收者缺口与货物数量，避免仅在接近时给运输者奖励。
- 回合触发阈值可能清除较小但仍可恢复的生态，因此只在训练开启时启用，并测试三个条件的边界。
- 扩充样式必须同步 Zod/archive 验证、默认样式、Designer 预览和 Canvas 绘制。
- loss 长曲线需检查小尺寸 SVG 的可读性，保留坐标刻度和首尾代数标注。

## 验证

- `pnpm test`
- `pnpm test:coverage`
- `pnpm lint`
- `pnpm build`
- `pnpm test:e2e`
- `git diff --check`
