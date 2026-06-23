# 把代码信息写进 book(自包含)

> 状态:**执行中**。目标:把 `refactor/docs/` 里关于代码的信息**写进**
> `refactor/manual/book/`,使书 **self-contained**——读者读书即可理解代码,
> 无需翻 docs,也不在书里链接 docs。

## 0. 目标与非目标

**目标。** 让书自包含地携带代码层面的事实:关键模块、关键函数、它们算什么、
边界与护栏。读者站在任一定义/定理处,就地看见「它在代码里是什么」。

**非目标。**

- 不在书里链接 docs,不让书依赖 docs(书必须独立成立)。
- 不把 docs 的协议散文整段照搬;按书的讲义体改写,只取代码事实。

## 1. 现状:整合通道已存在,只是不系统

书里每条定义/定理后已有一句「代码中即 …」锚点(`lower_runtime_plan`、
`combine_requirements`、`weighted_gather_sum`、`field_matvec_batched`、
`run_steps`、`state_update` …),第 1–9 章均有,但**临时、不统一、不完整**。
本工作是把这条已有通道做满:补足、统一、并把更多代码事实就地写进书。

`docs/` 仍保留,作为实现者的工程契约(更细的协议/签名);但它与书各自独立,
书不引用它。

## 2. 核心原则

> **书自包含。代码信息直接写进书,用书的讲义体,放在定义/定理旁的「注/锚点」里。**

- 写进去的是**代码事实**:模块路径、关键符号、它做什么、它的边界/护栏。
- 用书的腔调改写(陈述句、冷静、精确;不写「是一个持有…的类」)。
- 不链接 docs;书内可互链(章节、`claims.md`)。

## 3. 三种载体(代码信息进书的形态)

1. **行内锚点**:定义/定理后一句 `代码中即 <模块>::<符号>`,统一格式、补齐缺失。
2. **「落到代码」注**:需要交代「这段物理在代码里怎么落地」时,加一条 `> **注(落到代码).**`
   ,就地写清模块/函数/边界——这是把成段代码事实写进书的主要载体。
3. **Claims 表 `Code:` 字段**:`book/claims.md` 每条 Claim 增列实现它的模块+符号
   (顺带把已过时的双手册 `Theory§/User§` 编号迁成合并后的单一 `§N.k`)。

## 4. 纪律

### 4.1 双语同步

每改一个 `book/*.md` 必须同步 `book/*.en.md`;符号名与代码事实逐字一致。

### 4.2 锚点防腐(建议)

书里点名的符号一旦改名即失真。建议加一个轻量测试:断言书中(或 `claims.md`
的 `Code:`)点名的符号都真实可导入/可在源码 grep 到,使这条信息随重构受守护。

## 5. 章 ↔ 代码子系统映射

| 章 | 主题 | 主要代码子系统(docs 同名目录有对应说明) | Claim |
|---|---|---|---|
| 1 | 总思想 | `model`/`operators`/`backend`/`runtime`/`sharding` 分层 | — |
| 2 | 状态与模型 | `model`(StateAxes、storage、FieldState、分层护栏) | 2.1 |
| 3 | 离散化与布局 | `sharding`(ShardingLayout、AxisPartition、resolve)、`mesh` | 3.1 |
| 4 | 算符 | `operators`/`math_ops`/`kinetic`(CommunicationPlan、combine_*) | 4.1, 4.2 |
| 5 | FCI 几何 | `kinetic/terms`(static_vlasov:weighted_gather_sum、prefac_*) | 5.1 |
| 6 | 场求解 | `field_solver`(field_matvec_batched、GMG、ohm) | 6.1 |
| 7 | 降低 | `backend`(lower_*、CommunicationAdapter、ExecutableStage) | 7.1–7.3 |
| 8 | 时间推进 | `timestep`(stage_input_builder、state_update、tableau) | 8.1 |
| 9 | 运行时/事件/观察者 | `runtime`/`io`(run_steps、RuntimeEvent、observers) | 9.1–9.3 |
| 10 | 验证 | `validation`(test_run_workflow、MMS、import guard) | 10.1, 10.2 |

## 6. 每章「完成」的定义

1. 该章每条定义/定理旁,有自包含的代码事实(锚点或「落到代码」注),不依赖 docs;
2. 该章涉及的每条 Claim 在 `claims.md` 有 `Code:` 字段;
3. `.md` 与 `.en.md` 一致;
4. (若已加 §4.2 测试)符号校验通过。

## 7. 不做什么

- 不在书里链接 docs、不依赖 docs。
- 不整段照搬 docs 协议散文;按书的体例改写。
- 不删 docs(它仍是实现者更细的工程契约,独立存在)。

## 8. 推进顺序

按章顺序 1 → 10 整合,每章先补「落到代码」注与锚点,再补该章 Claim 的 `Code:`;
最后统一迁移 `claims.md` 编号。
