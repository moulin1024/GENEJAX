# 第 6 章 · 场求解

> 本章整合 User §6 与 Theory §6:朴素的话领路,定义与定理在该结晶处结晶。

## 6.1 场是粒子造出来的:耦合

第二章说过,场是粒子造出来的;第四章说过,$E_\parallel$ 不是天上掉的,而是解出来的。这一章把那个闭环摆到台面上。

场不是独立的输入。它们由分布函数 $f$ 自洽地定出来:每一个时间步,先从当下的 $f$ 算出场,场再回头进入推动 $f$ 的那些动理学项。一个闭合的回路。要把它看清,得分两个方向,而这两个方向恰好就是 §2.3 那个维数落差所定的两个映射。

> **定义 6.1(矩映射,往下).** $M:\mathcal{V}_{\text{dist}}\to\mathcal{V}_{\text{fields}}$,沿速度因子与物种因子取(加权)偏迹,得位形空间上的源,如电荷密度 $\sum_s q_s\int f_s\,\mathrm{d}v$。代码中即 `reduce_species_velocity` 配 `velocity_area_weights`。它把五维降到三维,落在 $\mathcal{V}_{\text{fields}}$。

> **定义 6.2(提升映射,往上).** $\Gamma:\mathcal{V}_{\text{fields}}\to\mathrm{End}(\mathcal{V}_{\text{dist}})$,把一个场送成作用在分布上的系数——经回旋平均(§2.2 圆环所感的不是某点的场,而是它那一圈环上的平均)与沿速度、物种的广播,抬回五维。

于是耦合是 $M$、场求解、$\Gamma$ 三者相接:$f\xrightarrow{M}\text{源}\to\text{解}\to\text{场}\xrightarrow{\Gamma}$ 作用回 $f$。

> **注(走出 $\mathbf{Phys}$).** 这一耦合并非 $\mathbf{Phys}$ 内的态射 $\mathcal{S}\to\mathcal{S}$,而是**经由低维 $\mathcal{V}_{\text{fields}}$ 与一次求解的分解**。这正是为什么场求解是单独一章、单独一类算子,而非第四章那种 $\mathcal{S}\to\mathcal{S}$ 的 RHS 项。代码里 `field_solver/ohm/kinetic_adapter` 与 `inputs/builders` 实现 $M$ 与源装配。

第四章那条因果链 $\mathcal{L}_{\mathrm{pre}}\to E_\parallel\to\mathcal{L}_{\mathrm{ind}}$,正是这个回路的一段:$E_\parallel$ 就是在这一章里被造出来的。§6.2 说清场求解到底解什么,§6.3 是解它的几何多重网格,§6.4 是那个闭合动态环、解出 $E_\parallel$ 的 Ohm 定律。

## 6.2 场方程作为不动点

§6.1 说了:源往下、求解、场往上。现在看中间那个"求解"。解的是什么方程?

场方程,骨子里是极向平面上的一个**椭圆方程**——和泊松方程是近亲。给定一个源 $b$(比如取矩得到的电荷密度),找出那个场 $u$,使得 $A\,u=b$。

> **定义 6.3(场方程,matrix-free).** 一个场方程是 $\mathcal{V}_{\text{fields}}$ 上的线性算子 $A$,呈守恒型变系数椭圆(Helmholtz)形 $A=-\nabla\!\cdot\!(c\,\nabla\,\cdot\,)+\lambda$,在极向网格上以五点 stencil 由系数 $(\text{co},\text{xi},\lambda)$ 实现。它是 **matrix-free** 的:只计算作用 $u\mapsto A\,u$(`field_matvec_batched`),从不组装矩阵。场是方程 $A\,u=b$ 的解 $u=A^{-1}b$,其中 $b$ 由 $M(f)$ 装配。

matrix-free 这件事值得停一下:$A$ 是一个巨大的矩阵——每个网格节点一行,节点成千上万——你**从不**把它建出来,需要的永远只是**作用**它(给一个 $u$,产出 $A\,u$);而作用一个五点 stencil,无非是每个节点跟邻居做个加权和,便宜、局部、内存里没有那庞然大矩阵。"算子以一个动作 $u\mapsto A\,u$ 的形式活着,而不是一堆存下来的数。"

代码以三个实例实现此形:`quasineutrality`($\to\phi$)、`ampere`($\to A_\parallel,B_\parallel$)、`ohm`($\to E_\parallel$),三者同形,仅 $(\text{co},\text{xi},\lambda,b)$ 不同。而解,是一个**不动点**:那个让 $A\,u$ 恰好等于 $b$ 的 $u$。

> **定理 6.1 (Claim 6.1:求解器与方程正交).** 方程确定二元组 $(A,b)$,从而确定解 $u$;求逆 $A^{-1}$ 由一个求解策略实现(§6.3),该策略以容差、扫数、精度为参数,而这些都不属于 $(A,b)$。更换策略,既不改 $(A,b)$,也不改 $u$——至多差一个求解容差。误差:求解容差。

这是设计中"求解器"那根变化轴:$A$ 是算子,GMG/BiCGSTAB 是求解策略,二者之积不被逐点列举,求解策略对任意 $A$ 一律适用。它与第一章"避免 operator × solver × … 之积"完全同构,只是这里的对象是椭圆算子,而非动理学算符。

## 6.3 几何多重网格 GMG

$A\,u=b$ 到底怎么解?这个程序用几何多重网格,值得弄懂它为什么这么干——多重网格是数值计算里真正漂亮的几个想法之一。

先从最朴素的松弛(Jacobi)说起:猜一个 $u$,反复把每个节点往"满足自己那条 stencil 方程"的方向推。它有个软肋:特别擅长抹掉**锯齿状、短波长**的误差,可**长波长**的误差——整个区域上一道平缓的倾斜——几乎不动。多重网格的想法是个换视角的把戏:一个在细网格上看着平缓的长波长误差,搬到**粗网格**上看就变尖锐了(点少了,同一道倾斜跨的格子少了)。于是:在细网格上扫几下抹掉锯齿,把剩下的(此刻以光滑误差为主)搬到更粗网格上,在那儿它又成了锯齿,再扫;一路递归到一张小得几乎不花钱就能解的网格,再把修正一层层带回来,边带边扫。下去,再上来——这就是 V-cycle。

> **定义 6.4(GMG 求解策略).** 在重离散层级 $\{A_\ell\}_{\ell=0}^{L}$ 上,V-cycle 算子 $M^{-1}$:于层 $\ell<L$,以加权 Jacobi 光滑器前光滑,作残差 $r=b_\ell-A_\ell x$,限制 $R\,r$ 到层 $\ell+1$,递归求修正,延拓 $P$ 加回,再后光滑;于最粗层多次 Jacobi 扫。完整求解为 $\mathrm{BiCGSTAB}(A,\,M^{-1})$。代码:`solve_field_operator_gmg_batched`。

其所以为 $O(N)$,在于频谱分工:光滑器迅速收缩高频误差,而重离散层级间的限制/延拓把低频映为下一更粗层的高频,故 V-cycle 每轮收缩整个误差谱、收缩率与 $N$ 无关。V-cycle 仅是 $A^{-1}$ 的近似,故外裹 Krylov:$\mathrm{BiCGSTAB}(A,M^{-1})$ 把残差收敛到所求容差,对 $M^{-1}$ 的不精确稳健。

> **注(皆为策略).** 扫数、cycle 形状、容差、以及 float32/float64 的精度切分,皆为策略参数,不在 $(A,b)$ 之中。故 Claim 6.1:解 $u$ 由 $(A,b)$ 定到容差,与策略无关。又:每个 $A_\ell$ 皆 matrix-free 且几何重离散,故整个求解器始终不组装矩阵。这整台精巧的机器,只是求解器那根轴上的一个点;它产出的 $u$,和任何正确求解器会产出的 $u$,是同一个。

## 6.4 Ohm 定律与 $E_\parallel$

三个场方程里,Ohm 这个最特别,因为它正卡在第四章那条因果链的铰链上。回想 §4.2:总 RHS = 动前(静态+碰撞) + 感应;感应要 $E_\parallel$;而 $E_\parallel$ 由 Ohm 定律解出,这条定律的源,正是动前 RHS。所以 Ohm 不是孤立的一个解,它接在动前之后、感应之前。

> **定义 6.5(Ohm 方程).** Ohm 是定义 6.3 在 `FieldEquationKind = "ohm"` 下的实例:$A_{\mathrm{ohm}}\,u=b_{\mathrm{ohm}}$,$u=E_\parallel$。其系数 $\lambda_{\mathrm{ohm}}$ 与源 $b_{\mathrm{ohm}}$ 由动前 RHS $\mathcal{L}_{\mathrm{pre}}(f)$ 与 $\partial_{v_\parallel}f$ 装配(`build_ohm_inputs_from_distribution`),并由 §6.3 的 GMG 求解。于是 §4.2 的因果链得以具体实现:
> $$\mathcal{L}_{\mathrm{pre}}(f)\ \xrightarrow{\ \text{装配 }b_{\mathrm{ohm}}\ }\ \text{源}\ \xrightarrow{\ A_{\mathrm{ohm}}^{-1}\ }\ E_\parallel\ \xrightarrow{\ \Gamma\ }\ \mathcal{L}_{\mathrm{ind}}.$$

Ohm 方程的**形状**,和 §6.2 那两个一模一样;它的**特别之处在源**。

> **注(重申 §2.3 的修正).** $E_\parallel$ 是此广义 Ohm 定律的解,而非代数式 $-\partial_\parallel\phi-\partial_t A_\parallel$。后者是物理出处(感应由来),前者是实际确定方式。物理上,这条定律表达决定 $E_\parallel$ 的平行力/电流平衡,即电磁问题的感应闭合。

> **注(通信).** 源装配携带归约($M$ 沿速度、物种因子的偏迹,若分片则为跨轴归约);求解作用于位形网格,经 `RuntimeShardContext` 消费收齐的场。这是 §4.3、§5.3 的 gather 与 reduction 在场求解一幕的体现。

$E_\parallel$ 一解出来,感应项就齐了,总 RHS 也就拼全了。纵观本章:场求解是这个回路里唯一一段**走出 $\mathbf{Phys}$** 的路——它不是第四章那种动理学态射,而是经 §6.1 的 $M$–求解–$\Gamma$ 分解、落在求解器轴上的另一类算子。如今右端项已然完整;把它降低,是第七章的事。
