# 共享断言表 (Claims Registry)

每条断言是关于系统的一个**可检验事实**。编号唯一,在三处出现并保持一致:本书正文里的一条**定理**、一句**朴素承诺**,和一个**可执行测试**。本表为每条登记它落在哪一节、哪个测试、由哪段代码实现、以及它的误差性质。

格式:

> **Claim N.k** — 朴素一句话。
> - **§**: 正文所在节(定理与承诺同处一节)。
> - **Test**: 验证它的测试。
> - **Code**: 实现它的模块 / 符号(`genejax_refactor` 内,自包含,不外链 docs)。
> - **误差**: 等式精确,还是 `+O(h^k)`,还是 lax 不等式。

`Code` 字段使本表的绑定一路扎到源码:书里点名的符号一旦改名,本表即应随之更新(建议以一个轻量测试断言这些符号可导入)。

---

## 第 2 章 — 状态与模型

> **Claim 2.1** — 状态与静态模型不依赖后端,也不依赖任何坐标选择。
> - §2.5 · Test: `test_architecture_layers` · Code: `model.StaticModel`、`state.DynamicState`、`state.LocalArrayView`(护栏 `test_case_state_model_contract_boundaries`)· 误差: 精确(结构性)

## 第 3 章 — 离散化与布局

> **Claim 3.1** — 单进程运行是布局的一个特例(所有分区数为 1),不是另一套架构。
> - §3.2 · Test: `test_sharding_*` · Code: `sharding.single_process_layout`、`sharding.resolve_sharding_layout`、`sharding.ShardingLayout`/`AxisPartition` · 误差: 精确

## 第 4 章 — 算符

> **Claim 4.1** — 算符名称不编码执行变体(无 `sharded`/`spmd`/`window`/后端名)。
> - §4.1 · Test: `test_no_legacy_genejax_imports` / `test_architecture_layers` · Code: `kinetic.terms.*`(算符名只含物理)· 误差: 精确(结构性)

> **Claim 4.2** — 算符随身携带自己的通信需求;串联时需求合并(绝不多于各部分之并)。
> - §4.3 · Test: `test_kinetic_communication_contract` · Code: `sharding.requirements`(`CommunicationPlan`、`combine_requirements`)· 误差: lax 不等式

## 第 5 章 — FCI 几何

> **Claim 5.1** — 平行算符 `b·∇` 坐标无关:在固定 R-Z-φ 网格上经场线映射重建,不需要 field-aligned 坐标。
> - §5.2–5.3 · Test: `test_static_vlasov_term` / MMS · Code: `kinetic.terms.static_vlasov`(`coefficients` + `math_ops.interpolation.weighted_gather_sum`、`advection` + `math_ops.stencils`)、`prefac_cd_y` · 误差: `+O(h^k)`

## 第 6 章 — 场求解

> **Claim 6.1** — 场求解是给定算符的不动点;求解策略(GMG 等)是独立变化轴,不改变所解方程。
> - §6.2 · Test: `test_gmg_field_solver_mms` · Code: `field_solver.equations.field_matvec_batched`、`field_solver.gmg.solve_field_operator_gmg_batched` · 误差: 收敛容差

## 第 7 章 — 降低

> **Claim 7.1** (拼装自由) — 把整个右端项降低 = 把每项分别降低再相加。
> - §7.2 · Test: `test_backend_lowering` · Code: `backend.lower`、`backend.build_executable_stage`、`backend.lower_dynamic_state` · 误差: 精确(加性)

> **Claim 7.2** (布局无关) — 先分片再推进 = 先推进再分片。
> - §7.3 · Test: `test_sharding_*` · Code: `backend.lower`(共轭于 `arrange_ℓ`)、`backend.lower_runtime_plan` · 误差: 精确(精确算术);两边只差 `O(ε_machine)`,来自并行归约的加法重排序。两边相对真值各带同一 `+O(h^k)`,在比较中相消。

> **Claim 7.3** (通信携带) — 算符链的通信需求是各算符需求的合并(并半格同态)。
> - §7.4 · Test: `test_kinetic_communication_contract` · Code: `backend.lower_communication_plan`、`backend.schedule_communication_actions`、`CommunicationAdapter` · 误差: lax 不等式

## 第 8 章 — 时间推进

> **Claim 8.1** — 时间积分器与所积分的 RHS 项解耦;换 stepper 不改算符,换算符不改 stepper。
> - §8.3 · Test: `test_timestep_rk_contract` · Code: `timestep.rk.build_stage_term`、`timestep.rk.step_kinetic_field_rk`、注入的 `state_update`(`numerics.time_integration.ExplicitRungeKutta`)· 误差: 精确(结构性)

## 第 9 章 — 运行时 / 事件 / 观察者

> **Claim 9.1** — 观察者只读事件流,从不影响计算(不回流)。
> - §9.3 · Test: `test_runtime_observers_contract` · Code: `runtime.ObserverSet`、`runtime.EventRecorder`、`runtime.EventCounter`(同态,出自 `Event*`)· 误差: 精确(结构性)

> **Claim 9.2** — production / profiling / memory 共用同一条运行路径,只在观察者上不同。
> - §9.1 · Test: `test_runtime_execution` · Code: `runtime.execution.run_steps`、`runtime.execution.run_one_step` · 误差: 精确(结构性)

> **Claim 9.3** — 目标 run path 可由 refactor 的 workflow 入口解析为同一组 case、mesh、state、runtime 产物。
> - §9.1 · Test: `test_run_workflow` · Code: `workflows.RunRequest.from_paths`、`workflows.run_case` · 误差: 精确(结构性)

## 第 10 章 — 验证

> **Claim 10.1**(回归/审计) — refactor 复现目标离散格式,故选定输出落入声明的同格式误差预算:对 GENEX direct 输出夹具(生产审计),及对活 GeneJAX 的迁移期回归切片。
> - §10.1 · Test: `test_run_workflow`(GENEX direct 十步 milestone + 活 GeneJAX 一步切片)· Code: `workflows.run_case`、`io.reports`(milestone gate `test_tcv_direct_10step_genex_milestone_gate`)· 误差: GENEX direct 十步 checkpoint / fields `1e-10`(BGK 缓存语义下收紧至分布 `1e-12`、`phi` `3e-12`、`apar` `2e-11`);同格式,非 `O(h^k)`

> **Claim 10.2**(收敛) — 该离散格式以 `O(h^k)` 收敛到真解(人造解 / 解析解);GMG 不用 GENEX GMRES/GSRB 输出作 oracle,而用 MMS 守护自身 solver 质量。
> - §10.1 · Test: `test_gmg_field_solver_mms` / MMS · Code: `field_solver.gmg.solve_field_operator_gmg_batched`(MMS 守护)· 误差: `+O(h^k)`
