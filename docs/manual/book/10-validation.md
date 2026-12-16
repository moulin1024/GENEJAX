# 第 10 章 · 验证

> 本章整合 User §10 与 Theory §10:朴素的话领路,定义与定理在该结晶处结晶。

## 10.1 两种正确:回归与收敛

"它对吗?"这个问题,其实有两个意思,答案也不同,各带不同的误差预算。须分立陈之。

**一,它复现了目标实现的离散输出吗?(回归 / 审计)** GENEX 与 GeneJAX 计算同一套离散格式——同一张单层 FCI 网格、同样的 stencil。同格式比较时,差异仅来自浮点舍入、归约次序与迭代求解容差,**不是** $O(h^k)$ 截断。

**二,这套离散格式逼近真实物理吗?(收敛)** 离散求解器与连续真解之间存在 $O(h^k)$ 截断误差($\mathrm{sample}_g$、FCI stencil)。通过人造解(MMS)验证:挑定解析场与分布,代入连续算子求出对应源项,再求解并检验 $O(h^k)$ 收敛(`test_hypre_field_solver.py` 的环形域椭圆 MMS 与 `test_circular_mms_gpu.py` 的全电磁 BGK 圆形 MMS)。

> **定理 10.1(同格式回归,Claim 10.1).** solver 与同格式参照(直接求解 oracle 或 GENEX direct 离散输出)只差浮点舍入、归约次序与迭代容差:$\|\text{solver}-\text{reference}\|=O(\varepsilon_{\text{machine}} + \text{tol})$,而非 $O(h^k)$。守护:`test_run_workflow.py`、`test_hypre_field_solver.py`、`test_kinetic_pallas.py`、`test_owned_tiles.py`。

> **定理 10.2(收敛,Claim 10.2).** 离散格式相对真解的误差为 $\|\text{discrete}-\text{truth}\|=O(h^k)$。守护:`test_hypre_field_solver.py`(环形域 MMS)与 `test_circular_mms_gpu.py`(耦合电磁 BGK MMS + 重启)。

二者不可混同。回归比较两个**同格式**的离散量,其差只在浮点舍入与归约次序;收敛比较离散量与**连续真值**,其差是 $\mathrm{sample}_g$ 与 FCI stencil 的截断 $O(h^k)$。

> **注.** 全书自第一章起的 $+O(h^k)$ 记账,专指定理 10.2 那道缝——离散与真值之间。定理 10.1 的回归,则是忠实复现一套**固定格式**:参照不是真值,只是同一格式的另一实现,故缝仅为舍入。这与第 7.3 节"布局无关精确、仅差 $O(\varepsilon)$"是同一种诚实:凡比较只跨重排或同格式者精确,凡跨越采样向真值者方带 $O(h^k)$。

## 10.2 oracle 策略:直接求解 oracle、HYPRE MMS 与 Pallas 对齐

带状直接场求解器(`field_solver/stage/direct.py`)与纯 JAX 动理学参考算子(`kinetic/terms/`)作为同格式精确验证 oracle。生产 HYPRE BoomerAMG 同时由直接求解对比与环形域 MMS 守护(`test_hypre_field_solver.py`);原生 Pallas-Triton GPU 融合核由纯 JAX 参考核对比守护(`test_kinetic_pallas.py`、`test_owned_tiles.py`);耦合电磁时间推进由圆形 BGK MMS 守护(`test_circular_mms_gpu.py`)。

> **注(oracle 与形式验证边界).** 生产包 `src/genejax` 绝不导入退役模块(`test_source_does_not_import_retired_solver_modules`)。结构不变量——算符命名、通信并半格、降低自然性、斜对称平行能量守恒与 FERK4/FE-LSRK54 外推阶条件——均在 Lean 4(`formal/Formal/`)中完成机器验证。

要把同格式回归压到舍入级,意味着连那些不起眼的运行时语义都得分毫不差地复现,这里有一个真实的例子值得记下。

> **注(一处实战诚实:BGK 库仑对数缓存).** GENEX 的 BGK 碰撞项,其库仑对数是**从初始分布算一次、整次运行复用**的缓存。若 solver 每步重算它,第一步仍对得上,可从第二步起,`phi` 会以约 $10^{-6}$ 的幅度平滑漂移。运行时现已采用 GENEX 的缓存语义,十步门禁随之收紧为:末步 checkpoint 分布 `1e-12`、`phi` `3e-12`、`apar` `2e-11`。这恰是定理 10.1 的注脚——"同格式到舍入级"要求复现的,是整套格式,连一次性缓存这种语义也在内。

依赖外部夹具的十步生产测试现已从测试套件中移除。

## 10.3 断言-测试对应:全书的闭合

回想开篇就定下的格局:两本手册,逐章对应,由一张编号的断言表绑在一起;每条断言出现在三处——一条定理、一句朴素承诺、一个测试。这一章,正是那个结构在自己身上闭合的地方。

> **注(三方对应).** 每条 `Claim N.k` 在三处出现并须一致:定理、朴素承诺、可执行证明。断言表([claims.md](claims.md))为每条登记此三者。本书不止**声称**其设计,而为每一声称指出验证它的代码。
> $$\text{定理}\quad\xleftrightarrow{\ \text{指称}\ }\quad\text{承诺}\quad\xleftrightarrow{\ \text{守护}\ }\quad\texttt{test\_*}$$

最后再沿脊椎走一遍,作为一列断言,各带其测试:

| 断言 | 内容 | 测试 / 形式证明 |
|---|---|---|
| 2.1 | 模型/状态与后端、坐标无涉 | `test_architecture_layers` |
| 3.1 | 单进程是 1 分区布局 | `test_sharding_*`、`test_operators` |
| 4.1 / 4.2 | 算符名无执行变体 / $\sigma$ lax | `test_architecture_layers`、`test_operators`、`formal/Formal/Lowering.lean` |
| 5.1 | 坐标无关 FCI 平行算符 | `test_static_vlasov_term`、`test_circular_mms_gpu`、`formal/Formal/SkewSymmetric.lean` |
| 6.1 | 求解器与方程正交(HYPRE / direct) | `test_hypre_field_solver` |
| 7.1 / 7.2 / 7.3 | 拼装自由 / 布局无关 / $\sigma$ 携带 | `test_operators`、`test_kinetic_pallas`、`test_owned_tiles`、`formal/Formal/Lowering.lean` |
| 8.1 | stepper 与 term 解耦 | `test_timestep_rk_stage_integration`、`test_integrators_and_observers`、`formal/Formal/TimeIntegration.lean` |
| 9.1 / 9.2 / 9.3 | 观察者不回流 / 一条路径 / 入口解析 | `test_runtime_observers_contract`、`test_runtime_hardening`、`test_step_profiling`、`test_run_workflow` |
| 10.1 / 10.2 | 回归 / 收敛 | `test_run_workflow`、`test_hypre_field_solver`、`test_circular_mms_gpu` |

全书始于一句话:**把"什么是真的"和"它怎么被表示"分开描述;然后保证这两者永不矛盾,除了一个截断误差。** 此后每一章,都是它的展开:$\mathbf{Phys}$(真的)对 $\mathbf{Lay}/\mathbf{Exec}$(表示),由 $\pi_\Lambda=\mathrm{arrange}_\ell\circ\mathrm{sample}_g$ 与函子 $\Pi_\Lambda$ 相连;那道缝在每一步都被诚实命名——凡跨越 $\mathrm{sample}_g$ 处带 $O(h^k)$,凡只经 $\mathrm{arrange}_\ell$(重排)处精确;支集 $\sigma$ 以并半格 lax 携过;自然性令物理对布局精确无关。两层坐标无关——物理的 FCI 与计算的降低——是同一个自然性用了两次。而这一路上的每个承诺,都被检验着。这就是整本书:一个念头,两本手册,和一张把它们摁在这念头上的断言表。
