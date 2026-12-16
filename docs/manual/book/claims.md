# 共享断言表 (Claims Registry)

每条断言是关于系统的一个**可检验事实**。编号唯一,在 Theory 手册(定理)、User 手册(朴素承诺)、测试(可执行证明)三处出现并保持一致。

格式:

> **Claim N.k** — 朴素一句话。
> - **Theory**: 形式陈述所在节。
> - **User**: 朴素承诺所在节。
> - **Test**: 验证它的测试。
> - **误差**: 等式精确,还是 `+O(h^k)`。

状态:`DRAFT` 编号占位,陈述待定稿。

---

## 第 2 章 — 状态与模型

> **Claim 2.1** — 状态与静态模型不依赖后端,也不依赖任何坐标选择。
> - Theory §2.5 · User §2.5 · Test: `test_architecture_layers` · 误差: 精确(结构性)

## 第 3 章 — 离散化与布局

> **Claim 3.1** — 单进程/单设备运行是统一布局的一个特例(所有分区数为 1,`PhiSpeciesSharding.single_device`),不是另一套架构。
> - Theory §3.2 · User §3.4 · Test: `test_sharding_resolution`, `test_operators::test_operator_driven_lowering_communication_and_unified_layout` · 误差: 精确

## 第 4 章 — 算符

> **Claim 4.1** — 算符名称不编码执行变体(无 `sharded`/`spmd`/`window`/后端名)。
> - Theory §4.1 · User §4.x · Test: `test_architecture_layers`, `test_operators`, `formal/Formal/Lowering.lean` · 误差: 精确(结构性)

> **Claim 4.2** — 算符随身携带自己的通信需求;串联时需求累加(绝不少于各部分之和)。
> - Theory §4.3 · User §4.3 · Test: `test_operators`, `test_sharding_requirements`, `formal/Formal/Lowering.lean` · 误差: lax 不等式

## 第 5 章 — FCI 几何

> **Claim 5.1** — 平行算符 `b·∇` 坐标无关:在固定单层 R-Z-φ 网格上经场线映射重建,不需要 field-aligned 坐标。
> - Theory §5.2 · User §5.3 · Test: `test_static_vlasov_term`, `test_circular_mms_gpu`, `formal/Formal/SkewSymmetric.lean` · 误差: `+O(h^k)`

## 第 6 章 — 场求解

> **Claim 6.1** — 场求解是给定算符的不动点;求解策略(单层 HYPRE BoomerAMG / 带状直接求解 oracle)是独立变化轴,不改变所解方程。
> - Theory §6.1 · User §6.3–6.4 · Test: `test_hypre_field_solver` · 误差: 收敛容差

## 第 7 章 — 降低

> **Claim 7.1** (拼装自由) — 把整个右端项降低 = 把每项分别降低再相加。
> - Theory §7.2 · User §7.2 · Test: `test_operators`, `test_owned_tiles`, `formal/Formal/Lowering.lean` · 误差: 精确(加性)

> **Claim 7.2** (布局无关) — 先分片再推进 = 先推进再分片。
> - Theory §7.3 · User §7.3 · Test: `test_kinetic_pallas`, `test_owned_tiles`, `test_lsrk54`, `formal/Formal/Lowering.lean` · 误差: 精确(精确算术);两边只差 `O(ε_machine)`,来自并行归约的加法重排序。两边相对真值各带同一 `+O(h^k)`,在比较中相消。

> **Claim 7.3** (通信累加) — 算符链的通信需求是各算符需求的合并,并在降低时解析为对应布局的 collective 调度。
> - Theory §7.4 · User §7.4 · Test: `test_operators::test_operator_driven_lowering_communication_and_unified_layout`, `formal/Formal/Lowering.lean` · 误差: lax 不等式

## 第 8 章 — 时间推进

> **Claim 8.1** — 时间积分器(`RK4Integrator`, `FERK4Integrator`, `FeLsrk54Integrator`)与所积分的 RHS 项解耦;换 stepper 不改算符,换算符不改 stepper。
> - Theory §8.1–8.3 · User §8.x · Test: `test_timestep_rk_stage_integration`, `test_integrators_and_observers`, `formal/Formal/TimeIntegration.lean` · 误差: 精确(结构性)

## 第 9 章 — 运行时 / 事件 / 观察者

> **Claim 9.1** — 观察者只读事件流,从不影响计算(不回流)。
> - Theory §9.3 · User §9.3 · Test: `test_runtime_observers_contract`, `test_integrators_and_observers` · 误差: 精确(结构性)

> **Claim 9.2** — production / profiling (`--profile` / `GENEJAX_TIMING=1`) / memory 共用同一条运行路径,只在观察者(`NullObserver` / `TimingObserver` / `ProfilingObserver`)上不同。
> - Theory §9.1 · User §9.1 · Test: `test_runtime_hardening`, `test_step_profiling`, `test_integrators_and_observers` · 误差: 精确(结构性)

> **Claim 9.3** — 工作流入口(`RunRequest.from_paths`, `run_case`)将案例配置解析为统一的 case、单层 mesh、state、runtime 产物并写出标准输出。
> - Theory §9.1 · User §9.1 · Test: `test_run_workflow` · 误差: 精确(结构性)

## 第 10 章 — 验证

> **Claim 10.1**(回归/审计) — 生产路径(HYPRE + Pallas-Triton)复现直接求解与纯 JAX 参考离散格式,差异落入浮点舍入与迭代容差预算。
> - Theory §10.1 · User §10.1 · Test: `test_run_workflow`, `test_hypre_field_solver`, `test_kinetic_pallas`, `test_owned_tiles` · 误差: 同格式舍入 + 迭代容差,非 `O(h^k)`

> **Claim 10.2**(收敛) — 离散格式以 `O(h^k)` 收敛到解析真解(环形域椭圆 MMS 与耦合电磁 BGK 圆形 MMS)。
> - Theory §10.1 · User §10.1 · Test: `test_hypre_field_solver` (Annulus MMS), `test_circular_mms_gpu` (Circular MMS + restart) · 误差: `+O(h^k)`
