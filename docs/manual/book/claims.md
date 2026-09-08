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

> **Claim 3.1** — 单进程运行是布局的一个特例(所有分区数为 1),不是另一套架构。
> - Theory §3.2 · User §3.4 · Test: `test_sharding_*` · 误差: 精确

## 第 4 章 — 算符

> **Claim 4.1** — 算符名称不编码执行变体(无 `sharded`/`spmd`/`window`/后端名)。
> - Theory §4.1 · User §4.x · Test: `test_source_does_not_import_retired_solver_modules` / 架构测试 · 误差: 精确(结构性)

> **Claim 4.2** — 算符随身携带自己的通信需求;串联时需求累加(绝不少于各部分之和)。
> - Theory §4.3 · User §4.3 · Test: `test_kinetic_communication_contract` · 误差: lax 不等式

## 第 5 章 — FCI 几何

> **Claim 5.1** — 平行算符 `b·∇` 坐标无关:在固定 R-Z-φ 网格上经场线映射重建,不需要 field-aligned 坐标。
> - Theory §5.2 · User §5.3 · Test: `test_static_vlasov_term` / MMS · 误差: `+O(h^k)`

## 第 6 章 — 场求解

> **Claim 6.1** — 场求解是给定算符的不动点;求解策略(GMG 等)是独立变化轴,不改变所解方程。
> - Theory §6.1 · User §6.4 · Test: `test_gmg_field_solver_mms` · 误差: 收敛容差

## 第 7 章 — 降低

> **Claim 7.1** (拼装自由) — 把整个右端项降低 = 把每项分别降低再相加。
> - Theory §7.2 · User §7.2 · Test: `test_backend_jax_runner` · 误差: 精确(加性)

> **Claim 7.2** (布局无关) — 先分片再推进 = 先推进再分片。
> - Theory §7.3 · User §7.3 · Test: `test_sharding_*` · 误差: 精确(精确算术);两边只差 `O(ε_machine)`,来自并行归约的加法重排序。两边相对真值各带同一 `+O(h^k)`,在比较中相消。

> **Claim 7.3** (通信累加) — 算符链的通信需求是各算符需求的合并。
> - Theory §7.4 · User §7.2 · Test: `test_kinetic_communication_contract` · 误差: lax 不等式

## 第 8 章 — 时间推进

> **Claim 8.1** — 时间积分器与所积分的 RHS 项解耦;换 stepper 不改算符,换算符不改 stepper。
> - Theory §8.1 · User §8.x · Test: `test_timestep_rk_stage_integration` · 误差: 精确(结构性)

## 第 9 章 — 运行时 / 事件 / 观察者

> **Claim 9.1** — 观察者只读事件流,从不影响计算(不回流)。
> - Theory §9.3 · User §9.3 · Test: `test_runtime_observers_contract` · 误差: 精确(结构性)

> **Claim 9.2** — production / profiling / memory 共用同一条运行路径,只在观察者上不同。
> - Theory §9.1 · User §9.1 · Test: `test_runtime_hardening` · 误差: 精确(结构性)

> **Claim 9.3** — 当前 Python GeneJAX 的 run path 可由 solver 的 workflow 入口解析为同一组 case、mesh、state、runtime 产物。
> - Theory §9.1 · User §9.1 · Test: `test_run_workflow` · 误差: 精确(结构性)

## 第 10 章 — 验证

> **Claim 10.1**(回归/审计) — solver 复现目标离散格式,故选定输出落入声明的同格式误差预算:对 GENEX direct 输出夹具(生产审计),及对活 GeneJAX 的迁移期回归切片。
> - Theory §10.1 · User §10.1 · Test: `test_run_workflow`(GENEX direct 十步 milestone + 活 GeneJAX 一步切片) · 误差: GENEX direct 十步 checkpoint / fields `1e-10`;同格式,非 `O(h^k)`

> **Claim 10.2**(收敛) — 该离散格式以 `O(h^k)` 收敛到真解(人造解 / 解析解);GMG 不用 GENEX GMRES/GSRB 输出作 oracle,而用 MMS 守护自身 solver 质量。
> - Theory §10.1 · User §10.1 · Test: `test_gmg_field_solver_mms` / MMS · 误差: `+O(h^k)`
