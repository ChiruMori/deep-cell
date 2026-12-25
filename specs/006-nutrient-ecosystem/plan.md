# 实施计划

## 现状与边界
项目是 Vite + React + TypeScript 的浏览器端模拟，训练在 Web Worker 中完成。核心规则位于 `src/game/world.ts`、`src/game/mechanics.ts`、`src/game/abilities.ts`，定义和网络形状位于 `src/game/definitions.ts`、`src/game/network.ts`，画布和配置位于 `src/lab/WorldCanvas.tsx`、`src/lab/Designer.tsx`、`src/lab/Inspector.tsx`。本轮不引入后端、数据库或网络依赖。

## 设计
- 用 `Nutrient`、`Antibody` 和 `carriedNutrient` 表达世界实体与运输状态。世界步进统一更新实体生命周期、吸收和碰撞推动。
- 删除谱系字段、分化逻辑和相关模型输入。保留 `Sample` 的即时奖励与按动作奖励机制，抗体保存来源 `Sample` 引用，使延迟结果仍可归因。
- `CellDefinition` 增加能力成本和抗体配置字段，移除 `canDifferentiate`、`differentiationTargets` 和旧免疫枚举，使用 `immunity` 表达易感或不感染，使用 `canKill`、`canAntibody`、`canCarry` 表达能力。
- `sense` 以细胞当前速度方向作为零度，按扇区选择距离最近的细胞或养料实体，并将类型编码归一化到有限区间。
- 运动输出为水平和垂直两个 sigmoid 值。将其转换为单位方向并按输出强度插值速度范围。
- 病原体感染、宿主产菌、免疫T杀伤、免疫B抗体和养料行为均产生即时 action reward。死亡只结算当前决策和未完成样本，不再传递谱系信用。
- 选中绘制相对感知射线。抗体和受限描边在 `WorldCanvas` 中按环面副本绘制。

## 文件与测试
- `src/game/types.ts`、`definitions.ts` 调整数据结构、默认值、网络输入输出和限制。
- `src/game/mechanics.ts` 增加养料、抗体、感知编码、死亡结算，移除谱系。
- `src/game/abilities.ts` 重写生产、吸收/运输、分裂、杀伤、抗体行为。
- `src/game/world.ts` 更新生成、步进、碰撞、感染、实体处理和训练采样。
- `src/game/network.ts`、`archive.ts`、`src/lab/Designer.tsx`、`Inspector.tsx`、`App.tsx` 同步网络形状和配置。
- `src/lab/cell-art.ts`、`WorldCanvas.tsx` 实现圆形贴图、感知射线、抗体状态。
- `tests/game.test.ts` 覆盖默认类型、养料、分裂、运动、杀伤、抗体、感知和死亡。
- `tests/trainer.test.ts`、`tests/app.test.tsx`、`e2e/laboratory.spec.ts` 调整六策略模型和配置交互。

## 验证命令
- `pnpm test`
- `pnpm lint`
- `pnpm build`
- `pnpm test:coverage`
- `pnpm test:e2e`
- `git diff --check`

## 风险
- 旧存档中的字段和模型形状与新定义不兼容，需要导入时明确报错或按当前结构重建模型。
- 环面最短距离和方向锥判断容易出现跨边界符号错误，需要固定坐标测试。
- 延迟抗体奖励引用已收集样本时必须保持对象引用，不能复制样本。
