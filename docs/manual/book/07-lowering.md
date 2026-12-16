# 第 7 章 · 降低

> 本章整合 User §7 与 Theory §7:朴素的话领路,定义与定理在该结晶处结晶。

## 7.1 降低做什么:把算符摊到布局上

第一章给过脊椎的样子:

```text
operator = StaticRhs(model)
layout   = RuntimeLayout(sharding)
lowered  = backend.lower(operator, layout, policies)
state    = stepper.apply(lowered, state)
```

前六章一直在搭前两行:算符(第四章,配方加支集)和布局(第三章,$\mathbf{Lay}$)。这一章站到第三行—— `backend.lower`。降低拿三样东西,造出可运行的代码:算符、布局、和一个策略(选哪个后端、它有什么能力);产出是一个可执行的 stage——一段核,给它摊开了的状态,它算出摊开了的右端项。

> **定义 7.1(降低).** 给定算符 $\mathsf{op}=([\![\mathsf{op}]\!],\sigma)$(`GyrokineticRhsOperator`)、统一布局 $\Lambda$(`PhiSpeciesSharding` / `RZSharding`,单设备为 1 分区特例 `PhiSpeciesSharding.single_device`)与策略 $p$(`ExecutionPolicies`),$\Pi_\Lambda(\mathsf{op},p)=\texttt{LoweredStageBundle}$,由在 $\mathcal{S}_\Lambda$ 上实现 $[\![\mathsf{op}]\!]$ 的可执行动理学核、场耦合桥(`JaxFieldBridge`)以及经校验的通信调度组成。代码入口:`lower_gyrokinetic_stage_bundle` + `resolve_operator_communication` → `JaxLoweredStageBundle`。

> **注(后端边界).** 这是后端专属之物(JAX 编译、`shard_map`、Pallas-Triton GPU 核、HYPRE XLA FFI、device mesh、partition spec)的**唯一**容身处(第一章、设计准则)。它之上,物理层(`operators/`、`kinetic/`、`model/`)一无所知;它之下,有的也就只是这些。降低,就是物理意图与执行细节交汇的那一个点。$\mathbf{Phys}$ 与 $\mathbf{Lay}$ 不携带其中任何一项。

> **注(生产 JAX + Pallas-Triton 实现).** 生产 JAX 后端通过 `OwnedTileKernels` / `RZTileKernels`(原生 JAX Pallas-Triton 融合 GPU 核 + 纯 JAX 回退)与 `JaxFieldBridge`(经 XLA FFI 绑定的 HYPRE BoomerAMG)直接实现 `LoweredStageBundle`。单设备运行同样走 `PhiSpeciesSharding` 的 1 分区布局(`is_single_device=True`),免除 `shard_map` 开销的同时保持同一表示。守护:`test_operators.py`、`test_kinetic_pallas.py`、`test_owned_tiles.py`,并已在 `formal/Formal/Lowering.lean` 中机器证明。

本章其余三节,是降低必须守住的三个承诺:拼装自由(§7.2)、布局无关(§7.3)、通信照带(§7.4)。正是这三条,让"一条运行路径"成为可能。

## 7.2 拼装自由:函子性与加性

第四章 §4.4 许过一个诺:降低会尊重那个加号。这里把诺还上,再添一个同样的——关于复合。**加性**:把静态、碰撞、感应各自降低再相加,和把整个和一次降低,是同一回事;道理朴素——把数组摊到布局上,和把数组加起来,可交换次序(摊开只是重排,而重排对加法透明)。**函子性**:一串接续的 stage 降下来,就是先做降好的 $f$、再做降好的 $g$。

> **定理 7.1 (Claim 7.1:拼装自由).** $\Pi_\Lambda$ 既加性又函子:$\Pi_\Lambda(f+g)=\Pi_\Lambda(f)+\Pi_\Lambda(g)$,$\Pi_\Lambda(0)=0$;$\Pi_\Lambda(g\circ f)=\Pi_\Lambda(g)\circ\Pi_\Lambda(f)$,$\Pi_\Lambda(\mathrm{id})=\mathrm{id}$。误差:精确(结构性)。守护:`test_operators.py`、`test_owned_tiles.py` 与 `formal/Formal/Lowering.lean`。

> **证明.** 在算符上,降低取共轭形 $\Pi_\Lambda(\,\cdot\,)=\mathrm{arrange}_\ell\circ(\,\cdot\,)_g\circ\mathrm{arrange}_\ell^{-1}$,$(\,\cdot\,)_g$ 为网格层离散算子,$\mathrm{arrange}_\ell$ 为线性同构(§3.1)。线性给出加性;共轭给出函子性($\mathrm{arrange}_\ell^{-1}\mathrm{arrange}_\ell=\mathrm{id}$ 相消)。全程精确:$\mathrm{arrange}_\ell$ 无损,此比较不跨 $\mathrm{sample}_g$(两边同一网格 $g$)。证毕。$\qquad\blacksquare$

回报就是"拼装自由"。既然 $+$ 和 $\circ$ 都安然穿过降低,你就可以随你方便地重组这些项与 stage:为诊断拆开看每项贡献,为融合并成一个大核,为剖析分别计时——而结果一字不差地相同,且这"相同"是**精确**的(说的是数组怎么相加、复合,而这是精确的)。正是这一条,让生产、剖析、内存共用同一条运行路径(Claim 9.2)。

## 7.3 布局无关:自然性

这是全书一路走来要抵达的那一条,也是脊椎的右半与第一章承诺的会合处。

**陈述。** 拿一次重分片——从一个布局换到另一个,比如把某根轴切到更多进程上。那么"先重分片,再走一步",和"先走一步,再重分片",给出**同一个结果**。

> **定理 7.2 (Claim 7.2:布局无关 / 自然性).** 对 $\mathbf{Lay}$ 中每个重分片 $\rho:\Lambda\to\Lambda'$,$R_\rho\circ\Pi_\Lambda(\mathsf{op})=\Pi_{\Lambda'}(\mathsf{op})\circ R_\rho$。即 $\Pi_{(-)}(\mathsf{op})$ 是布局函子上的自然变换——降低对 $\mathbf{Lay}$ 自然。误差:精确算术下精确;两边只差 $O(\varepsilon_{\text{machine}})$,来自非结合的浮点归约。

$$
\begin{array}{ccc}
\mathcal{S}_\Lambda & \xrightarrow{\ \Pi_\Lambda(\mathsf{op})\ } & \mathcal{S}_\Lambda\\[2pt]
{\scriptstyle R_\rho}\big\downarrow & & \big\downarrow{\scriptstyle R_\rho}\\[2pt]
\mathcal{S}_{\Lambda'} & \xrightarrow{\ \Pi_{\Lambda'}(\mathsf{op})\ } & \mathcal{S}_{\Lambda'}
\end{array}
$$

> **证明.** 由 §3.2 群胚 $R_\rho=\mathrm{arrange}_{\ell'}\circ\mathrm{arrange}_\ell^{-1}$;由 §7.2,$\Pi_\Lambda(\mathsf{op})=\mathrm{arrange}_\ell\circ A_g\circ\mathrm{arrange}_\ell^{-1}$。两边各约化为 $\mathrm{arrange}_{\ell'}\,A_g\,\mathrm{arrange}_\ell^{-1}$,故相等。两边出现同一个 $A_g$(同一网格 $g$),故 $\mathrm{sample}_g$ 的截断为两边共有,不进入此等式。证毕。$\qquad\blacksquare$

**为什么精确,而非 $O(h^k)$。** 重分片是纯搬动、什么都不丢(§3.1);两种次序用的是同一张网格,所以那一步带的离散化误差,两边是同一个,一比较就抵消了。两个答案不是"接近",是**相等**。要老实补的只是一句很小的:真实浮点里,两边可能差到最后一两个比特,因为不同布局的 halo 求和、gather 把一串数按不同次序相加,舍入略有不同——这是 $O(\varepsilon_{\text{machine}})$,不是 $O(h^k)$。

> **注(脊椎).** 这是中心定理。降低 $\Pi_{(-)}:\mathbf{Phys}\to[\mathbf{Lay},\mathbf{Exec}]$ 对 $\mathbf{Lay}$ 自然;而自然性正是"不依赖选择"的范畴论名称。它是第一、五章坐标无关的上移一层——且**精确**,连截断阶都不差。物理是真的不知道、也真的不在乎自己跑在几张 GPU 上、你切了哪根轴。落到实处:你可以在一个进程上调试,而信任一千个进程上的答案;串行与并行逐比特相符(`test_sharding_*`)是它经验侧的面孔。

## 7.4 通信的携带:lax 相容

两个承诺还完了,都在**值**这一侧。第三个,关乎算符的**另一半**——支集 $\sigma$(第四章)。降低拿过 $\sigma$,把它变成这个布局下一份实际的通信调度:每条 halo 变成相邻进程间的交换,每条 reduction 变成 all-reduce,每条 gather 变成 gather。布局知道谁跟谁相邻(第三章),$\sigma$ 知道该送什么,降低把两边撮合到一起。

> **定义 7.2($\sigma$ 的降低).** $\Pi_\Lambda^{\sigma}:\text{CommPlans}\to\text{Schedules}_\Lambda$,把每条 halo/reduction/gather 需求按布局 $\Lambda$ 的进程拓扑(§3.4)解析为一次 collective。代码中即 `resolve_operator_communication`。

> **定理 7.3 (Claim 7.3:lax 相容).** $\Pi_\Lambda^{\sigma}$ 是并半格同态:$\Pi_\Lambda^{\sigma}(p\vee q)=\Pi_\Lambda^{\sigma}(p)\vee\Pi_\Lambda^{\sigma}(q)$,$\Pi_\Lambda^{\sigma}(\bot)=\varnothing$。故复合算符的通信无论"先并再降"还是"先降再并"得同一调度,且 §4.3 的 lax 不等式被照实携带:$\Pi_\Lambda^{\sigma}(\sigma(g\circ f))\sqsubseteq\Pi_\Lambda^{\sigma}(\sigma(g))\vee\Pi_\Lambda^{\sigma}(\sigma(f))$。误差:降低本身精确;lax 自 §4.3 继承。守护:`test_operators.py` 与 `formal/Formal/Lowering.lean`。

> **证明.** 解析逐需求进行,需求的并集映为已解析 collective 的并集(去重保留),$\bot$ 映为空调度,故为并半格同态。$\sqsubseteq$ 由 $\sigma(g\circ f)\le\sigma(g)\vee\sigma(f)$(§4.3)与单调性得。证毕。$\qquad\blacksquare$

> **注(算符 × 布局 = 和,通信侧).** 物理声明 $\sigma$,布局供给拓扑(谁与谁相邻),降低且唯有降低将二者解析相接。$\sigma$ 从不打听进程拓扑,$\Lambda$ 从不打听 stencil——前者是网格/stencil(第四、五章),后者是进程拓扑(第三章)——二者仅在降低处相遇。这是中心设计原理在通信一侧的实例。

三个承诺都还上了——拼装自由、布局无关、通信照带。合起来,它们说的是一句话:**降低保住了算符的全部**。配方过去了(精确、可重组),布局无关过去了(精确),通信过去了(按 lax 的并)。二元组 $([\![\mathsf{op}]\!],\sigma)$ 的两半,都完好抵达可执行的那一侧。脊椎的右半,到此立稳。剩下的,是去**驱动**它:让时间步把降好的 stage 接续起来(第八章),让运行时跑那个循环、并把进程汇报出来(第九章)。
