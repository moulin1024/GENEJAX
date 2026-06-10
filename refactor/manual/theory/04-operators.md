# 第 4 章 · 算符:$\mathbf{Phys}$ 的态射与支集 $\sigma$

> 镜像:[User §4](../user/04-operators.md)

## 4.1 算符:意图加支集

第一章把算符记作 $\mathbf{Phys}$ 的态射 $[\![\mathsf{op}]\!]:\mathcal{S}\to\mathcal{S}$,并已两次提到:算符还随身带着一个支集 $\sigma$。本节把这件事正式定下来。一个算符不是单一映射,而是一个二元组——它的指称,加上它的支集。

> **定义 4.1(算符).** 一个算符是二元组
> $$\mathsf{op}=\big([\![\mathsf{op}]\!],\ \sigma(\mathsf{op})\big),$$
> 其中指称 $[\![\mathsf{op}]\!]:\mathcal{S}\to\mathcal{S}$ 是 $\mathbf{Phys}$ 的态射,即"算什么";支集 $\sigma(\mathsf{op})$ 是局部性资料,记它在每根轴上的 stencil 跨度、因而需要哪些通信。代码中,指称是一个 `KineticTermInputs → KineticTermResult` 的构造器,支集是该项契约上的 `CommunicationPlan`。

为何须捆为二元组,§3.3 已给出答案:halo 的宽度由 $\sigma$ 定,而非由布局定;布局只承接。降低(第七章)两者皆取——以 $[\![\mathsf{op}]\!]$ 决定算什么,以 $\sigma$ 决定通信什么。$\sigma$ 的形式结构留到 §4.3;本节先确立它是算符身份的一部分,而非外加之物。

由此可立刻得到一条结构性命题:算符的名字不编码执行变体。

> **定理 4.1 (Claim 4.1).** 算符的名字只编码物理意图,不含 `sharded`、`spmd`、`window`、`chunk` 或后端名。形式:算符是 $\mathbf{Phys}$ 的箭头,而由定义 1.1,$\mathbf{Phys}$ 不含 $\mathbf{Lay}$ 或 $\mathbf{Exec}$ 数据。误差:精确(结构性)。

> **证明.** 设想两个仅在执行方式上有别的"算符"——例如同一物理项的分片版与非分片版。它们的指称 $[\![\mathsf{op}]\!]$ 同为 $\mathbf{Phys}$ 的同一态射,因为分片是 $\mathbf{Lay}$ 的数据,$\mathbf{Phys}$ 里没有它;它们的支集 $\sigma$ 也同,因为支集是 stencil 跨度,与切不切无关。故二者在 $\mathbf{Phys}$ 中是同一个算符。执行变体在 $\mathbf{Phys}$ 里并不构成不同的箭头;给它们起不同的名字,就是给不存在的区别命名。于是 $P$ 段物理对应 $P$ 个算符,而非 $P\times S\times K$。证毕。

## 4.2 三个 RHS 项

总 RHS 是 $\mathbf{Phys}$ 中三个态射之和,

$$
[\![\mathcal{L}]\!]=[\![\mathcal{L}_{\mathrm{sv}}]\!]+[\![\mathcal{C}]\!]+[\![\mathcal{L}_{\mathrm{ind}}]\!],
$$

相加的意义见 §4.4。三项各以自己的方式尊重第二章 §2.2 的因子结构。

> **定义 4.2(三个动理学项).** 设
> - $\mathcal{L}_{\mathrm{sv}}$(静态 Vlasov):无碰撞、非感应的 Vlasov 算符——沿场流动、横场漂移、沿场加速。在 mesh 与 $\varphi$ 上局部(平行梯度,第五章),在 $v_\parallel$ 上微分;读取场 $\phi,A_\parallel,B_\parallel$。
> - $\mathcal{C}$(碰撞):Fokker–Planck–Landau 算符,把分布向局部麦克斯韦弛豫,守恒粒子数、动量、能量。作用于速度因子 $v_\parallel,\mu$,在 species 上块耦合;由 $f$ 自身的矩(沿速度因子的偏迹)构成。
> - $\mathcal{L}_{\mathrm{ind}}$(感应):动态电磁项,正比于 $E_\parallel\,\partial_{v_\parallel}f$。在 $v_\parallel$ 上微分;读取场 $E_\parallel$。
>
> 代码中,每项以 `KineticTermRequest(name, required_fields, math_ops)` 声明接口;`required_fields` 即其指称所读取的场。

三项的分组带有因果,而不止是记号上的归类。记

$$
[\![\mathcal{L}_{\mathrm{pre}}]\!]=[\![\mathcal{L}_{\mathrm{sv}}]\!]+[\![\mathcal{C}]\!],
\qquad
[\![\mathcal{L}]\!]=[\![\mathcal{L}_{\mathrm{pre}}]\!]+[\![\mathcal{L}_{\mathrm{ind}}]\!].
$$

动前部分 $\mathcal{L}_{\mathrm{pre}}$ 必须先得:因为 $E_\parallel$ 并非独立场,而是由一条广义 Ohm 定律解出(第六章),其源恰为 $\mathcal{L}_{\mathrm{pre}}$ 的 RHS。故依赖链为 $\mathcal{L}_{\mathrm{pre}}\to E_\parallel\to\mathcal{L}_{\mathrm{ind}}$:感应项依赖一个由动前 RHS 解出的场。这一依赖不是 $\mathbf{Phys}$ 内部的态射复合,而是跨越场求解的耦合,第六章将其写成动理学与场之间的适配器。本节只标明这条因果,使 §4.4 的相加分组有所依凭。

## 4.3 支集 σ 与 lax 复合

§4.1 把 $\sigma$ 立为算符身份的一半,但只在 halo 一种样子下见过它。本节给出 $\sigma$ 的一般形式,并证明它对算符复合是 lax 的——这正是第一章预告、第三章在 halo 上初遇的那条 laxness。

> **定义 4.3(支集).** 一个算符的支集 $\sigma(\mathsf{op})$ 是一个有限的通信需求集合,每条需求属三类之一:halo$(\text{axis},\text{width},\text{boundary})$、reduction$(\text{axis},\text{op})$、gather$(\text{axis},\text{target})$。代码中即 `CommunicationPlan`,由 `requires_halo` / `requires_reduction` / `requires_gather` 构成。三类各对应 §4.2 一项的需求:halo 来自静态 Vlasov 的平行 stencil;reduction 来自沿被切轴的矩与碰撞;gather 来自场求解的耦合(第六章)。

在通信需求集合上引入精化序:$P\le Q$,当且仅当 $Q$ 满足 $P$ 的每一条需求(即 $Q$ 不弱于 $P$)。合并 $\vee$ 取并集并去重(代码中的 `combine_requirements`),空计划 $\bot$ 为下确界。$(\,\text{CommPlans},\vee,\bot\,)$ 是一个并半格——$\vee$ 幂等、交换、结合。

> **定理 4.2 (Claim 4.2:lax 复合).** 对算符 $f,g$,
> $$\sigma(g\circ f)\ \le\ \sigma(g)\vee\sigma(f),\qquad \sigma(f+g)\ \le\ \sigma(f)\vee\sigma(g).$$
> 误差:lax 不等式(非等式)。

> **证明.** 复合 $g\circ f$(或和 $f+g$)所读取的数据,无非 $f$ 与 $g$ 各自读取的数据之并。故其每一条通信需求,必被 $\sigma(f)$ 或 $\sigma(g)$ 满足,从而被连接 $\sigma(f)\vee\sigma(g)$ 满足。于是 $\sigma(g\circ f)\le\sigma(f)\vee\sigma(g)$。不等可严格:连接是高估——重复的、被覆盖的、乃至相消的需求,会令真实需求更小。$\vee$ 的幂等、交换、结合,来自 `combine_requirements` 的并集去重。证毕。

> **注.** 这条 laxness 不是缺陷,而是把通信需求作为算符一部分携带、并安全地过度估计的代价。运行时按连接 $\bigvee$ 备通信:高估至多浪费冗余通信,绝不损正确性。第七章的 Claim 7.3 将证明降低把 $\sigma$ 原样带过,即 $\Pi_\Lambda$ 对这一并半格结构相容——这正是"算符 × 布局 = 和"在通信一侧的体现:物理声明需求,布局解析为 collective,二者于降低处相接而不彼此渗透。

## 4.4 相加组合:加性与第七章

总 RHS 由相加拼成。本节看清这个加法的代数,因为它正是第七章要求降低保持的结构之一。

> **定义 4.4(相加拼装).** RHS 贡献在加法 $+$ 下构成交换幺半群(实则一个实向量空间),零元为零贡献。总算符为
> $$[\![\mathcal{L}]\!]=[\![\mathcal{L}_{\mathrm{sv}}]\!]+[\![\mathcal{C}]\!]+[\![\mathcal{L}_{\mathrm{ind}}]\!];$$
> 部分和 $[\![\mathcal{L}_{\mathrm{pre}}]\!]=[\![\mathcal{L}_{\mathrm{sv}}]\!]+[\![\mathcal{C}]\!]$ 与 $[\![\mathcal{L}]\!]=[\![\mathcal{L}_{\mathrm{pre}}]\!]+[\![\mathcal{L}_{\mathrm{ind}}]\!]$,由 `combine_pre_dynamic_terms` 与 `finish_rhs_with_dynamic` 实现,并在 `KineticRHSComponents` 中保留各加项。

支集对相加是 lax 加性的(§4.3):$\sigma\big(\sum_i\mathcal{L}_i\big)\le\bigvee_i\sigma(\mathcal{L}_i)$。于是拼装 RHS 的同时,也(以连接)拼装了通信。

> **注(第七章将要求什么).** 第七章的 Claim 7.1 要求降低尊重此加法,$\Pi_\Lambda(f+g)=\Pi_\Lambda(f)+\Pi_\Lambda(g)$。因 $+$ 结合且交换、$\Pi_\Lambda$ 又与之相容,各加项可任意重组而结果不变——这就是 Claim 7.1 的"拼装自由"。生产、剖析、融合(第九章)正因此可以重组各项,却共用同一条代码路径。

> **注(两种结构).** 算符携带两种合成:加法 $+$(并排的 RHS 拼装,本章)与复合 $\circ$(阶段的接续,第八章)。降低须对二者皆相容,第七章对两者分别证明。

至此算符已描述齐全:指称、支集、加性结构俱在。第五章细看 $\mathcal{L}_{\mathrm{sv}}$ 在 $(\text{mesh},\varphi)$ 上的局部结构,即 FCI 平行梯度;第六章给出解出 $E_\parallel$ 的 gather 耦合;第七章则是把 $[\![\mathsf{op}]\!]$ 与 $\sigma$ 一并带往 $\mathbf{Exec}$ 的降低。