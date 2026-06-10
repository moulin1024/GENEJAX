# 第 6 章 · 场求解:作为不动点态射

> 镜像:[User §6](../user/06-field-solve.md)

## 6.1 场是粒子造出来的:耦合

第 2.3 节指出场由粒子产生,$\mathcal{V}_{\text{fields}}$ 是 $\mathcal{V}_{\text{dist}}$ 丢掉速度与物种因子后的剩余;第 4.2 节指出 $E_\parallel$ 由场求解得出。本节把这一耦合写成两个映射,场求解夹在其间。

**往下:矩映射。** 从 $f$ 到场源,是对速度因子求积、对物种因子求和:

> **定义 6.1(矩映射).** $M:\mathcal{V}_{\text{dist}}\to\mathcal{V}_{\text{fields}}$,沿速度因子 $\mathbb{R}^{N_{v_\parallel}}\otimes\mathbb{R}^{N_\mu}$ 与物种因子 $\mathbb{R}^{N_{\mathrm{sp}}}$ 取(加权)偏迹,得位形空间上的源,如电荷密度 $\sum_s q_s\int f_s\,\mathrm{d}v$。代码中即 `reduce_species_velocity` 配 `velocity_area_weights`。

这正是 §2.3 所言"沿速度因子的偏迹"。它把五维降到三维,落在 $\mathcal{V}_{\text{fields}}$。

**往上:提升映射。** 解出的场须作用回五维的 $f$。场是位形空间的函数,经回旋平均(§2.2 圆环所感)与沿速度、物种的广播,抬回作用于 $\mathcal{V}_{\text{dist}}$:

> **定义 6.2(提升映射).** $\Gamma:\mathcal{V}_{\text{fields}}\to\mathrm{End}(\mathcal{V}_{\text{dist}})$,把一个场送成作用在分布上的系数(回旋平均 + 广播)。代码中即动理学项读取场时所用的回旋平均/插值适配器。

于是耦合是 $M$、场求解、$\Gamma$ 三者相接:$f\xrightarrow{M}\text{源}\to\text{解}\to\text{场}\xrightarrow{\Gamma}$ 作用回 $f$。这一耦合并非 $\mathbf{Phys}$ 内的态射 $\mathcal{S}\to\mathcal{S}$,而是**经由低维 $\mathcal{V}_{\text{fields}}$ 与一次求解的分解**;代码里 `field_solver/ohm/kinetic_adapter` 与 `inputs/builders` 实现 $M$ 与源装配。

第 4.2 节的因果链 $\mathcal{L}_{\mathrm{pre}}\to E_\parallel\to\mathcal{L}_{\mathrm{ind}}$ 正是此回路的一段:$E_\parallel$ 在本章被造出。§6.2 给出"给定源求场"的不动点结构,§6.3 是其几何多重网格解法,§6.4 是解出 $E_\parallel$ 的 Ohm 定律。

## 6.2 场方程作为不动点

§6.1 把源 $b$ 经矩映射 $M$ 送到 $\mathcal{V}_{\text{fields}}$。本节给出"由源求场"的算子结构。

> **定义 6.3(场方程,matrix-free).** 一个场方程是 $\mathcal{V}_{\text{fields}}$ 上的线性算子 $A$,呈守恒型变系数椭圆(Helmholtz)形:
> $$A=-\nabla\!\cdot\!(c\,\nabla\,\cdot\,)+\lambda,$$
> 在极向网格上以五点 stencil 由系数 $(\text{co},\text{xi},\lambda)$ 实现。它是 matrix-free 的:只计算作用 $u\mapsto A\,u$(`field_matvec_batched`),从不组装矩阵。场是方程 $A\,u=b$ 的解 $u=A^{-1}b$,其中 $b$ 由 $M(f)$ 装配(§6.1)。

代码以三个实例实现此形:`quasineutrality`($\to\phi$)、`ampere`($\to A_\parallel,B_\parallel$)、`ohm`($\to E_\parallel$);三者同形,仅 $(\text{co},\text{xi},\lambda,b)$ 不同(`FieldEquationKind`)。

> **定理 6.1 (Claim 6.1:求解器与方程正交).** 方程确定二元组 $(A,b)$,从而确定解 $u$;求逆 $A^{-1}$ 由一个求解策略实现(§6.3),该策略以容差、扫数、精度为参数,而这些都不属于 $(A,b)$。更换策略,既不改 $(A,b)$,也不改 $u$——至多差一个求解容差。误差:求解容差。

> **注.** 这是设计中"求解器"那根变化轴:$A$ 是算子,GMG/BiCGSTAB 是求解策略。二者之积不被逐点列举;求解策略对任意 $A$ 一律适用。这与第一章"避免 operator × solver × … 之积"完全同构——只是这里的对象是椭圆算子,而非动理学算符。

## 6.3 几何多重网格 GMG

GMG 是 §6.2 那根求解器轴的具体实例:把 $A^{-1}$ 实现为一个由几何多重网格 V-cycle 预条件的 BiCGSTAB。

> **定义 6.4(GMG 求解策略).** 在重离散层级 $\{A_\ell\}_{\ell=0}^{L}$ 上,V-cycle 算子 $M^{-1}$ 如下:于层 $\ell<L$,以加权 Jacobi 光滑器 $S_\ell$ 前光滑,作残差 $r=b_\ell-A_\ell x$,限制 $R\,r$ 到层 $\ell+1$,递归求修正,延拓 $P$ 加回,再后光滑;于最粗层 $\ell=L$,多次 Jacobi 扫。完整求解为 $\mathrm{BiCGSTAB}(A,\,M^{-1})$。代码:`solve_field_operator_gmg_batched`、`_gmg_vcycle_preconditioner_batched`。

其所以为 $O(N)$,在于频谱分工:光滑器 $S_\ell$ 迅速收缩高频误差子空间;而重离散层级间的限制/延拓,把低频子空间映为下一更粗层的高频子空间。故 V-cycle 每轮收缩整个误差谱,且收缩率与 $N$ 无关。

V-cycle $M^{-1}$ 仅是 $A^{-1}$ 的近似,故外裹 Krylov:$\mathrm{BiCGSTAB}(A,M^{-1})$ 把残差收敛到所求容差,且对 $M^{-1}$ 之不精确稳健。

> **注(皆为策略).** 扫数、cycle 形状、容差、以及 float32/float64 的精度切分,皆为策略参数,不在 $(A,b)$ 之中。故 Claim 6.1:解 $u$ 由 $(A,b)$ 定到容差,与策略无关。又:每个 $A_\ell$ 皆 matrix-free(`level_field_matvec_batched`)且几何重离散,故整个求解器始终不组装矩阵。

## 6.4 Ohm 定律与 $E_\parallel$

三个场方程中,Ohm 一例处于第四章因果链的铰链处。它合上 $\mathcal{L}_{\mathrm{pre}}\to E_\parallel\to\mathcal{L}_{\mathrm{ind}}$。

> **定义 6.5(Ohm 方程).** Ohm 是定义 6.3 在 `FieldEquationKind = "ohm"` 下的实例:$A_{\mathrm{ohm}}\,u=b_{\mathrm{ohm}}$,其中 $u=E_\parallel$。其系数 $\lambda_{\mathrm{ohm}}$ 与源 $b_{\mathrm{ohm}}$ 由动前 RHS $\mathcal{L}_{\mathrm{pre}}(f)$ 与 $\partial_{v_\parallel}f$ 装配(`build_ohm_inputs_from_distribution`),并由 §6.3 的 GMG 求解。

于是 §4.2 的因果链得以具体实现:

$$
\mathcal{L}_{\mathrm{pre}}(f)\ \xrightarrow{\ \text{装配 }b_{\mathrm{ohm}}\ }\ \text{源}\ \xrightarrow{\ A_{\mathrm{ohm}}^{-1}\ }\ E_\parallel\ \xrightarrow{\ \Gamma\ }\ \mathcal{L}_{\mathrm{ind}}.
$$

> **注(重申 §2.3 的修正).** $E_\parallel$ 是此广义 Ohm 定律的解,而非代数式 $-\partial_\parallel\phi-\partial_t A_\parallel$。后者是物理出处,前者是实际确定方式。Ohm 定律物理上表达决定 $E_\parallel$ 的平行力/电流平衡,即电磁问题的感应闭合。

> **注(通信).** 源装配携带归约($M$ 沿速度、物种因子的偏迹,若分片则为跨轴归约);求解作用于位形网格,经 `RuntimeShardContext` 消费收齐的场。这是 §4.3、§5.3 的 gather 与 reduction 在场求解一幕的体现。

$E_\parallel$ 解出后,$\mathcal{L}_{\mathrm{ind}}$ 可得,总 RHS $[\![\mathcal{L}]\!]$ 完整。纵观本章:场求解是回路中唯一**走出 $\mathbf{Phys}$** 的一段——非第四章 $\mathcal{S}\to\mathcal{S}$ 的动理学态射,而是经 §6.1 的 $M$–求解–$\Gamma$ 分解、落在求解器轴(§6.2–6.3)上的另一类算子。右端项至此完整;第七章将 $[\![\mathcal{L}]\!]$ 连同其支集 $\sigma$ 一并降低至 $\mathbf{Exec}$。
