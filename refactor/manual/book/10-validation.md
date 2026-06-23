# 第 10 章 · 验证

> 本章整合 User §10 与 Theory §10:朴素的话领路,定义与定理在该结晶处结晶。

前九章一条一条搭起了脊椎,每节都甩下一句"这由某个测试守着"。这一章把那些零散的承诺收拢,讲清楚我们到底凭什么相信这套设计是对的。中心是一个分别:"对"有两个意思——**复现**目标格式(回归/审计)和**逼近**真解(收敛),两者误差预算不同、oracle 不同、测试不同,混为一谈就什么都说不清。讲清这两种"对"之后,本章回到开篇那张断言表,看整本书如何在自己身上闭合:每条 Claim,定理、承诺、测试三方对得上。

## 10.1 两种正确:回归与收敛

"它对吗?"这个问题,其实有两个意思,答案也不同,各带不同的误差预算。须分立陈之。

**一,它复现了目标实现的离散输出吗?(回归 / 审计)** GENEX 和当前 Python GeneJAX 都算的是一套特定的离散格式——同一张 FCI 网格、同样的 stencil。refactor 算的是同一套格式。所以同格式比较时,差异应当来自舍入、归约次序和实现细节,**不是** $O(h^k)$ 截断。当前 Python GeneJAX 用来守住迁移期的一步内部回归;真正的十步生产审计对象,是 GENEX direct 输出夹具。GENEX 的 GMG 路径使用 GMRES/GSRB 求解策略,不作为 refactor 的 BiCGSTAB/JAX GMG 数值 oracle。

**二,这套离散格式逼近真实物理吗?(收敛)** refactor 和老代码都只是离散化,两者都跟真实连续解差一个截断误差 $O(h^k)$($\mathrm{sample}_g$、FCI stencil)。要查这个,你得有一道**知道真answer**的题——人造解(MMS):挑一个解析的场,代进算子,看它要什么源,然后解出来、查你是不是把那个解析场又找回来了,并盯着误差随网格加密以 $h^k$ 缩小。

> **定理 10.1(同格式回归,Claim 10.1).** refactor 与同格式参照(当前 Python GeneJAX,或同一 GENEX direct 离散输出面)只差浮点舍入与归约次序:$\|\text{refactor}-\text{reference}\|=O(\varepsilon_{\text{machine}})$,而非 $O(h^k)$。守护:`test_run_workflow` 的活 GeneJAX 一步切片,与 GENEX direct 十步 checkpoint/em_fields 里程碑。

> **定理 10.2(收敛,Claim 10.2).** 离散格式相对真解的误差为 $\|\text{discrete}-\text{truth}\|=O(h^k)$。守护:`test_gmg_field_solver_mms` / MMS。

二者不可混同。回归比较两个**同格式**的离散量,其差只在浮点舍入与归约次序;收敛比较离散量与**连续真值**,其差是 $\mathrm{sample}_g$ 与 FCI stencil 的截断 $O(h^k)$。

> **注.** 全书自第一章起的 $+O(h^k)$ 记账,专指定理 10.2 那道缝——离散与真值之间。定理 10.1 的回归,则是忠实复现一套**固定格式**:参照不是真值,只是同一格式的另一实现,故缝仅为舍入。这与第 7.3 节"布局无关精确、仅差 $O(\varepsilon)$"是同一种诚实:凡比较只跨重排或同格式者精确,凡跨越采样向真值者方带 $O(h^k)$。

为什么非把这两种"对"分开不可?因为它们错的时候,该查的地方完全不同。回归对不上(同格式却差了远超舍入的量),说明你的实现**写错了**——某个 stencil 系数抄错、某次归约漏了一项;该去查代码,而不是加密网格。收敛不对(误差不随 $h^k$ 下降),说明你的**格式**有问题——离散化本身不收敛,或阶数不对;该去查数值格式,而不是查实现 bug。把两者混着看,你会拿"加密网格"去治一个实现 bug(白费),或拿"查代码"去治一个格式问题(找不到)。所以这一章开篇就把它们劈成两条定理:10.1 管"实现忠不忠实",10.2 管"格式收不收敛"——各有各的 oracle,各有各的误差预算。

## 10.2 oracle 策略:GENEX direct 是生产审计对象

GENEX direct 输出夹具是生产审计 oracle。GMG 的生产质量由 MMS 守护,因为 GENEX GMG 和 refactor GMG 的 Krylov/smoother policy 不同。当前 Python GeneJAX **只**被当作迁移期回归参照,而**绝不**被当作 refactor 去 import 的依赖(第一章、README 导入规则)。

> **注(oracle 边界).** direct 生产审计经文件(签入的 GENEX checkpoint、em_fields);GMG 收敛审计经 MMS;迁移回归可在测试里跑活的 current GeneJAX 再比数组——`test_run_workflow` 只在测试内部 import `genejax`,而 `src` 包从不 import 它。架构守卫(import guard)确保这条线。这保住了独立性:若 refactor import 了老代码,"复现老代码"就成了循环论证,重写也就不再独立。

这条"绝不 import 老代码"的纪律,值得再说透,因为它是整个重写**有没有意义**的命门。重写的目标是"独立地复现老代码的数值结果";可如果你 import 了老代码、调它的函数,那你复现的就不是"老代码算什么",而是"老代码这次跑了什么"——你把待证的东西当成了前提,循环论证。要让"复现"真有说服力,refactor 必须从**文件**(签入的 GENEX checkpoint、`em_fields.nc`)去比,或在测试的子进程里跑一遍老 GeneJAX 再比数组,而 `src` 包里**一行** `import genejax` 都不许有。这条线由架构测试 `test_no_legacy_genejax_imports` 把着——不是靠自觉,是靠一个会 fail 的测试。允许的用法(读老代码理解算法、比对签入夹具、子进程跑回归)与禁止的用法(import 老代码、包装老运行时)之间,这条测试划下硬界。

要把同格式回归压到舍入级,意味着连那些不起眼的运行时语义都得分毫不差地复现,这里有一个真实的例子值得记下。

> **注(一处实战诚实:BGK 库仑对数缓存).** GENEX 的 BGK 碰撞项,其库仑对数是**从初始分布算一次、整次运行复用**的缓存。若 refactor 每步重算它,第一步仍对得上,可从第二步起,`phi` 会以约 $10^{-6}$ 的幅度平滑漂移。运行时现已采用 GENEX 的缓存语义,十步门禁随之收紧为:末步 checkpoint 分布 `1e-12`、`phi` `3e-12`、`apar` `2e-11`。这恰是定理 10.1 的注脚——"同格式到舍入级"要求复现的,是整套格式,连一次性缓存这种语义也在内。当前生产审计门禁:

```bash
GENEJAX_REFACTOR_GENEX_MILESTONE=1 \
  python -m pytest tests/test_run_workflow.py::test_tcv_direct_10step_genex_milestone_gate -q
```

## 10.3 断言-测试对应:全书的闭合

回想开篇就定下的格局:两本手册,逐章对应,由一张编号的断言表绑在一起;每条断言出现在三处——一条定理、一句朴素承诺、一个测试。这一章,正是那个结构在自己身上闭合的地方。

> **注(三方对应).** 每条 `Claim N.k` 在三处出现并须一致:定理、朴素承诺、可执行证明。断言表([claims.md](../claims.md))为每条登记此三者。本书不止**声称**其设计,而为每一声称指出验证它的代码。
> $$\text{定理}\quad\xleftrightarrow{\ \text{指称}\ }\quad\text{承诺}\quad\xleftrightarrow{\ \text{守护}\ }\quad\texttt{test\_*}$$

那些贯穿全书的 import 护栏——model 不许碰 backend、kinetic 不许碰 field_solver、advection 不许碰插值——不是写在注释里的劝诫,而是一整类**架构测试**在守。`test_architecture_layers` 把每一条分层边界写成一个断言:`math_ops` 不许 import 运行时/后端/网格;`kinetic` 不许 import 场求解/运行时/后端;`field_solver` 不许 import timestep/运行时;`runtime.execution` 是**唯一**许 import 后端降低的运行时模块;`backend` 自己在桩阶段都不许 import JAX;连每个文件的行数都有预算。这些测试不验证任何数值,它们只守边界——可正是它们,让前九章那些"某层不知道某层"的话,从设计意图变成编译/测试期就钉死的事实。第二章那条护栏、第四章那条依赖方向、第五章那四个窄模块的隔离,全在这一类测试里有名有姓。

最后再沿脊椎走一遍,作为一列断言,各带其测试:

| 断言 | 内容 | 测试 |
|---|---|---|
| 2.1 | 模型/状态与后端、坐标无涉 | `test_architecture_layers` |
| 3.1 | 单进程是布局 | `test_sharding_*` |
| 4.1 / 4.2 | 算符名无执行变体 / $\sigma$ lax | 架构 / 通信契约 |
| 5.1 | FCI 平行算符 | `test_static_vlasov_term` / MMS |
| 6.1 | 求解器与方程正交 | `test_gmg_field_solver_mms` |
| 7.1 / 7.2 / 7.3 | 拼装自由 / 布局无关 / σ 携带 | `test_backend_lowering`、`test_sharding_*`、通信契约 |
| 8.1 | stepper 与 term 解耦 | `test_timestep_rk_contract` |
| 9.1 / 9.2 / 9.3 | 观察者不回流 / 一条路径 / 入口解析 | observers、execution、`test_run_workflow` |
| 10.1 / 10.2 | 回归 / 收敛 | `test_run_workflow`、MMS |

这张表不是装饰,它是本书"诚实"二字的总账。每一行,左边是一句关于系统的承诺,右边是一个会跑、会 fail 的测试;中间那条定理给出"为什么该这样"。三者同号同源,改一处、另两处就对不上。于是这本书不是一篇"我们打算这么设计"的宣言,而是一份"我们这么设计、且这里是证据"的契约——你可以不信任何一句散文,只去跑那一列测试。

全书始于一句话:**把"什么是真的"和"它怎么被表示"分开描述;然后保证这两者永不矛盾,除了一个截断误差。** 此后每一章,都是它的展开:$\mathbf{Phys}$(真的)对 $\mathbf{Lay}/\mathbf{Exec}$(表示),由 $\pi_\Lambda=\mathrm{arrange}_\ell\circ\mathrm{sample}_g$ 与函子 $\Pi_\Lambda$ 相连;那道缝在每一步都被诚实命名——凡跨越 $\mathrm{sample}_g$ 处带 $O(h^k)$,凡只经 $\mathrm{arrange}_\ell$(重排)处精确;支集 $\sigma$ 以并半格 lax 携过;自然性令物理对布局精确无关。两层坐标无关——物理的 FCI 与计算的降低——是同一个自然性用了两次。而这一路上的每个承诺,都被检验着。这就是整本书:一个念头,两本手册,和一张把它们摁在这念头上的断言表。
