# 第 4 章 · 算符

> 本章整合 User §4 与 Theory §4:朴素的话领路,定义与定理在该结晶处结晶。

## 4.1 算符:意图加支集

第一章说过,一个物理算符"说它算什么、要哪些相邻数据"。那句话里的"且"字,这一章要把它正经拆开。一个算符其实是两样东西捆在一起:一份**配方**——什么数算出来;和一段**触及范围**——为了算它,得看哪些邻居的数据。

配方这一半,代码里很直白。一个项拿到 `KineticTermInputs`——分布函数、它要用的那几个场、一些静态数组——吐出一个 `KineticTermResult`:对 $\partial f/\partial t$ 的一份贡献,外加一点诊断。这就是"算什么"。触及范围那一半容易被忽略,却同样要紧:同一个项,它自己知道,为了在某根轴上求那个四阶导,它得往左够两格、往右够两格。这段"够多远",就是要正式命名的**支集**($\sigma$)——而且它是**声明出来的**,不是算的时候才发现的;正因如此,第三章的 halo 才能在项跑起来之前就备好。

> **定义 4.1(算符).** 一个算符是二元组 $\mathsf{op}=([\![\mathsf{op}]\!],\sigma(\mathsf{op}))$,其中指称 $[\![\mathsf{op}]\!]:\mathcal{S}\to\mathcal{S}$ 是 $\mathbf{Phys}$ 的态射,即"算什么";支集 $\sigma(\mathsf{op})$ 是局部性资料,记它在每根轴上够多远、因而需要哪些通信。代码里,配方是一个 `KineticTermInputs → KineticTermResult` 的构造器,支集是挂在该项契约上的 `CommunicationPlan`。

为什么非把两半捆在一起?因为触及范围和配方一样,是算符自身的属性。第七章的降低两样都要:配方告诉它算什么,支集告诉它通信什么。少了任何一半,降低都无从落地。

从这个二元组,立刻能读出一条结构性命题。算符的名字只说它是哪段物理,绝不说它怎么被执行——你在这套代码里找不到 `static_rhs_phi_shard`,也找不到 `static_rhs_spmd`。

> **定理 4.1 (Claim 4.1:名字只含物理).** 算符的名字只编码物理意图,不含 `sharded`、`spmd`、`window`、`chunk` 或后端名。误差:精确(结构性)。

> **证明.** 设想两个仅在执行方式上有别的"算符"——同一物理项的分片版与非分片版。它们的指称 $[\![\mathsf{op}]\!]$ 同为 $\mathbf{Phys}$ 的同一态射(分片是 $\mathbf{Lay}$ 的数据,$\mathbf{Phys}$ 里没有它);它们的支集 $\sigma$ 也同(支集是 stencil 跨度,与切不切无关)。故二者在 $\mathbf{Phys}$ 中是同一个算符。执行变体在 $\mathbf{Phys}$ 里并不构成不同的箭头;给它们起不同的名字,就是给不存在的区别命名。于是 $P$ 段物理对应 $P$ 个算符,而非 $P\times S\times K$。证毕。$\qquad\blacksquare$

这条命题的分量在于:它不是靠命名自律,而是范畴本身使然——$\mathbf{Phys}$ 里根本没有执行变体可命名。

## 4.2 三个 RHS 项

$\partial f/\partial t$ 的总右端,是三份贡献相加。它们各是一个算符,我们逐个认。

**静态 Vlasov** 是无碰撞、非感应的那一部分——粒子在给定电磁场里怎么运动。它含三样:沿磁场的流动(平行那一段,正是第五章用 FCI 重建的)、横越磁场的各种漂移(由 $\phi$ 给的 $E\times B$,以及磁场弯曲带来的)、还有沿磁场的加速。它要用三个场:$\phi$、$A_\parallel$、$B_\parallel$。叫它"静态",是因为它不含任何"场随时间变"的那一项——那归感应。**碰撞**是粒子彼此散射:它把分布往局部麦克斯韦拉,同时守住粒子数、动量、能量;它作用在速度空间,把不同物种拴在一起,用的是分布函数自己的几个矩。**感应**是电磁的、真正随时间动的那一项:平行电场 $E_\parallel$ 沿磁场加速粒子,右端因此添上正比于 $E_\parallel\,\partial f/\partial v_\parallel$ 的一份。

> **定义 4.2(三个动理学项).** 总 RHS 是 $\mathbf{Phys}$ 中三个态射之和 $[\![\mathcal{L}]\!]=[\![\mathcal{L}_{\mathrm{sv}}]\!]+[\![\mathcal{C}]\!]+[\![\mathcal{L}_{\mathrm{ind}}]\!]$,三项各以自己的方式尊重 §2.2 的因子结构:$\mathcal{L}_{\mathrm{sv}}$ 在 mesh 与 $\varphi$ 上局部、在 $v_\parallel$ 上微分,读 $\phi,A_\parallel,B_\parallel$;$\mathcal{C}$ 作用于速度因子、在 species 上块耦合,由 $f$ 的矩构成;$\mathcal{L}_{\mathrm{ind}}$ 在 $v_\parallel$ 上微分,读 $E_\parallel$。代码中每项以 `KineticTermRequest(name, required_fields, math_ops)` 声明接口。

这三项怎么分组,不是随手划的,而是有因果的。

> **注(因果分组).** 记 $[\![\mathcal{L}_{\mathrm{pre}}]\!]=[\![\mathcal{L}_{\mathrm{sv}}]\!]+[\![\mathcal{C}]\!]$,$[\![\mathcal{L}]\!]=[\![\mathcal{L}_{\mathrm{pre}}]\!]+[\![\mathcal{L}_{\mathrm{ind}}]\!]$。动前部分 $\mathcal{L}_{\mathrm{pre}}$ 必须先得:因为 $E_\parallel$ 并非独立场,而是由广义 Ohm 定律解出(第六章),其源恰为 $\mathcal{L}_{\mathrm{pre}}$ 的 RHS。故依赖链为 $\mathcal{L}_{\mathrm{pre}}\to E_\parallel\to\mathcal{L}_{\mathrm{ind}}$——这不是 $\mathbf{Phys}$ 内的态射复合,而是跨越场求解的耦合,第六章将其写成动理学与场之间的适配器。

## 4.3 支集 σ 与 lax 复合

到现在,$\sigma$ 我们只见过一种样子:stencil 够多远,也就是 halo(第三章)。那是一种需求。可一旦开始切轴,算符还会以另外两种方式要到远处进程的数据,$\sigma$ 把三种都管起来:**halo** 是 stencil 的那圈边;**reduction**(归约)是要一整根被切轴上的总和(或最大、最小)——取 $f$ 的矩、查守恒量,落在这一类;**gather**(收集)是要把一整根轴收到一处——场求解器想要收齐的场,就是一次 gather。

> **定义 4.3(支集).** 算符的支集 $\sigma(\mathsf{op})$ 是一个有限的通信需求集合,每条属三类之一:halo$(\text{axis},\text{width},\text{boundary})$、reduction$(\text{axis},\text{op})$、gather$(\text{axis},\text{target})$。代码中即 `CommunicationPlan`。在需求集合上引入精化序 $P\le Q$(当且仅当 $Q$ 满足 $P$ 的每条需求),合并 $\vee$ 取并集并去重(代码里的 `combine_requirements`),空计划 $\bot$ 为下界。$(\,\text{CommPlans},\vee,\bot\,)$ 是一个**并半格**——$\vee$ 幂等、交换、结合。

现在说那条 lax 律——第一章就预告、一直没兑现的那个。把两个算符串起来,或加起来,合起来要什么?至多是各部分所要的并集。

> **定理 4.2 (Claim 4.2:lax 复合).** 对算符 $f,g$,$\sigma(g\circ f)\le\sigma(g)\vee\sigma(f)$,$\sigma(f+g)\le\sigma(f)\vee\sigma(g)$。误差:lax 不等式(非等式)。

> **证明.** 复合(或和)所读取的数据,无非 $f$ 与 $g$ 各自读取之并。故其每条通信需求必被 $\sigma(f)$ 或 $\sigma(g)$ 满足,从而被连接 $\sigma(f)\vee\sigma(g)$ 满足。不等可严格:连接是高估——重复的、被覆盖的、乃至相消的需求会令真实需求更小。$\vee$ 的幂等/交换/结合,来自 `combine_requirements` 的并集去重。证毕。$\qquad\blacksquare$

为什么是 $\le$ 而不是 $=$?因为并集是一个偏安全的高估:合起来的算符真正要的绝不超过它,运行时就按它来备。多备了通信无非浪费一点,少备了就错了。第一章说"全书只有这一处记账是 lax 的",指的正是这里。

## 4.4 相加组合:RHS 的拼装

我们一直说总 RHS 是"三项之和"。现在该看看那个加号本身了,它扛的分量比看上去重。

RHS 的各项是**相加**的:每个项交回一个数组——它那份 $\partial f/\partial t$——你把这几份加起来,就完了。代码里 `combine_pre_dynamic` 把静态和碰撞加起来,`finish_rhs_with_dynamic` 再把感应加上去;这些记录把每一份(static、collision、pre_dynamic、dynamic、total)都留着,好让诊断看见每个项各贡献了多少。

> **定义 4.4(相加拼装).** RHS 贡献在加法 $+$ 下构成交换幺半群(实则一个实向量空间),零元为零贡献。总算符 $[\![\mathcal{L}]\!]=[\![\mathcal{L}_{\mathrm{sv}}]\!]+[\![\mathcal{C}]\!]+[\![\mathcal{L}_{\mathrm{ind}}]\!]$;部分和由 `combine_pre_dynamic_terms` 与 `finish_rhs_with_dynamic` 实现,并在 `KineticRHSComponents` 中保留各加项。支集对相加 lax 加性:$\sigma(\sum_i\mathcal{L}_i)\le\bigvee_i\sigma(\mathcal{L}_i)$。

算符凑到一起有两种方式:这里是把它们**相加**(并排跑、把结果加起来),还有一种是**复合**(一个接一个地跑,那是时间步做的事,第八章)。这一章说的是加号。

> **注(拼装自由,接第七章).** 第七章的 Claim 7.1 会要求降低尊重此加法:$\Pi_\Lambda(f+g)=\Pi_\Lambda(f)+\Pi_\Lambda(g)$。因 $+$ 结合且交换、$\Pi_\Lambda$ 又与之相容,各加项可任意重组而结果不变——这就是"拼装自由"。一个能随意挪动的加号,正是"一条运行路径同时服务生产、剖析、融合"(第七、九章)的根。

至此算符已描述齐全:配方、支集、加性结构俱在。第五章细看 $\mathcal{L}_{\mathrm{sv}}$ 在 $(\text{mesh},\varphi)$ 上那段平行流动,即 FCI;第六章给出解出 $E_\parallel$ 的场求解;第七章把 $[\![\mathsf{op}]\!]$ 与 $\sigma$ 一并带往 $\mathbf{Exec}$。
