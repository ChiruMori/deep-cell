# 实施计划

**迭代目录** `specs/003-cell-lab-refinement`
**日期** 2026-12-18

## 实现策略

保留当前 React、TypeScript、Canvas 2D 与 Worker 架构。代码引用检查显示 `core/` 只被自身 Python 模块使用，浏览器实验室无 API/WebSocket 调用，因此删除该历史服务端及其 `requirements.txt`。Python 仅保留 Speckit 脚本依赖，通过 `pyproject.toml` 与 uv 管理 PyYAML。

## 模块与数据流调整

- `src/game/types.ts` 与 `definitions.ts` 增加六种贴图定义、病原体配置类型和唯一性/尺寸约束。
- `src/game/world.ts` 在世界实例中保留病原体可编辑基础配置与全局训练批次。`mechanics.ts`、`abilities.ts` 使用世界的病原体半径与其他基础参数，感染、免疫和能力仍由固定定义控制。
- `src/game/archive.ts` 导入导出病原体设置和训练频率。现有版本 1 存档缺少新字段时回落到固定默认配置与默认批次。
- `src/game/definitions.ts`、`mechanics.ts`、`world.ts` 将基础步长改为 50 ms，与 `App.tsx` 的 50 ms 推进周期一致。
- `src/App.tsx` 每次模拟推进增加视图版本，传入 `WorldCanvas`；画布绘制 Effect 订阅版本变化。
- `src/lab/Designer.tsx` 为病原体提供受限基础属性面板，并按可用贴图列表保证玩家细胞类型独一。
- `src/lab/cell-art.ts` 实现 SVG 预览和 Canvas 绘制对应的六种形状。
- `tests/` 为每个新增行为补隔离单测。`e2e/laboratory.spec.ts` 验证启动后模拟时间/画布推进；不依赖远端服务。
- 删除 `core/` 与 `requirements.txt`，调整 README、`AGENTS.md`、`.specify/memory/constitution.md` 和 `docs/项目结构与运行流程.md`，明确应用无服务端运行依赖，uv 仅管理 Speckit YAML 工具依赖。

## 测试与验证

先增加确定性游戏规则、贴图唯一、存档兼容和运行中的渲染/训练推进测试。使用内存世界、stub Worker 与 Canvas 上下文，不调用真实后端或网络。验证命令为 `pnpm test`、`pnpm test:coverage`、`pnpm lint`、`pnpm build` 和 `pnpm test:e2e`。

## 风险与控制

- 降低步长会改变单位真实时间内的积分步数。训练、感染和生成间隔都按 `LIMITS.dt` 累加，测试边界应随步长验证。
- 病原体感知方向影响既有网络维度。导入时必须依据病原体配置校验模型 shape，配置缺失时使用默认值。
- 新增贴图需同步实现 Canvas 与 SVG 几何，纯函数测试检查样式表完整且唯一。
- Worker 训练仍可能造成主线程竞争，但 Canvas 每次模拟推进必须继续绘制。默认批次取较低频选项，并允许用户调整批次规模。
- 现有未使用前端 Pixi/WebSocket 源码仍依赖 npm 包，因此本轮不删这些 npm 依赖或历史前端目录。
