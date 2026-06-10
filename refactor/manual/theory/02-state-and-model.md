# 第 2 章 · 状态与模型:$\mathbf{Phys}$ 的对象

> 镜像:[User §2](../user/02-state-and-model.md)

## 2.1 对象与其上的点

第一章把 $\mathcal{S}$ 叫做 $\mathbf{Phys}$ 的对象,把算符 $[\![\mathsf{op}]\!]:\mathcal{S}\to\mathcal{S}$ 叫做它的态射。这里头藏着一个还没点破的区分:对象,和对象上的点,不是一回事。算符是 $\mathcal{S}$ 上的自同态,把空间里的一点送到另一点;所以在谈任何算符之前,$\mathcal{S}$ 本身得先定下来。定下它的,就是模型。

> **定义 2.1(模型与状态空间).** 模型 $M$ 是定出状态空间的那份资料:几何、速度网格的范围与分辨、粒子种类、差分的阶。它给出对象
> $$M\;\longmapsto\;\mathcal{S}(M),$$
> 而系统的动力学,住在这对象的自同态里,
> $$[\![\mathsf{op}]\!]\;\in\;\mathrm{End}\big(\mathcal{S}(M)\big).$$
> 状态是 $\mathcal{S}(M)$ 里的一个元素。

这就看出模型和状态身份不同:状态是 $\mathcal{S}(M)$ 里沿轨道走的一个点;模型是把范畴对象参数化的资料,它不被动力学作用,而是动力学能定义出来的前提。换句话说,沿任意一条时间轨道,状态在变,模型不变——模型是这条轨道的常量。代码里从 `CaseSpec` 到 `StaticModel` 那一步,做的正是"给定输入,把对象 $\mathcal{S}(M)$ 定出来";之后流动的 `DynamicState`,是这对象上一个接一个往前走的点。

这个看着不起眼的区分,是 Claim 2.1 的入口。既然算符只是 $\mathcal{S}(M)$ 的自同态,它就天生只认得 $M$ 给的物理结构,认不得任何执行层面的资料——那些东西属于 $\mathbf{Lay}$ 和 $\mathbf{Exec}$,跟 $\mathcal{S}(M)$ 怎么定义没关系。第 2.5 节会把这层无关写成定理;这里先把它的根埋下:模型只定"物理上的对象",不定"它怎么被表示"。

## 2.2 分布函数与相空间:$\mathcal{V}_{\text{dist}}$ 的张量积结构

第 2.1 节把 $\mathcal{S}$ 分成分布和场两半,$\mathcal{S}=\mathcal{V}_{\text{dist}}\times\mathcal{V}_{\text{fields}}$。这一节剖开前一半。回旋动理学把六维相空间约化成五维之后(物理见 User 手册同节),分布函数成了五个自变量上的函数——环向角、粒子种类、极向网格、平行速度、磁矩。离散之后,装它的空间,是五个单轴空间的张量积。

> **定义 2.2(分布空间).**
> $$\mathcal{V}_{\text{dist}}\;\cong\;\mathbb{R}^{N_\varphi}\otimes\mathbb{R}^{N_{\mathrm{sp}}}\otimes\mathbb{R}^{N_{\mathrm{mesh}}}\otimes\mathbb{R}^{N_{v_\parallel}}\otimes\mathbb{R}^{N_\mu}.$$

这个张量积是本章——其实是全书后半——最要紧的结构。它有两层意思,值得分开说清。

第一层,是五个因子并不一个脾气。张量积在记号上让它们平起平坐,可它们扛的数学结构差得远。$\mathbb{R}^{N_\varphi}$ 和 $\mathbb{R}^{N_{\mathrm{mesh}}}$ 上有微分结构,平行梯度就在它们上头靠 stencil 和场线映射搭起来(第五章);$\mathbb{R}^{N_{v_\parallel}}$ 上也有微分,对应平行加速;$\mathbb{R}^{N_\mu}$ 上一个导数都没有,$\mu$ 作为绝热不变量,只是给一族互不相干的纤维编号;$\mathbb{R}^{N_{\mathrm{sp}}}$ 是个有限标号,算符在它上头是分块的,块与块只由碰撞和场耦合。所以 $\mathbf{Phys}$ 的态射,并不是张量积上随便什么线性映射,而是那些尊重这套因子结构的:在 mesh 和 $\varphi$ 上局部,在 $v_\parallel$ 上微分,在 $\mu$ 上对角,在 species 上分块。第四章会把"尊重因子结构"这件事,正式写成算符的支集 $\sigma$。

第二层更深一点:这个张量积,正是下一章 $\pi_\Lambda$ 和 $\mathbf{Lay}$ 要攥住的把手。一个布局 $\Lambda$ 做的事,就是一根因子一根因子地拿主意:这根轴切不切、切几片、摆哪儿。因为五个因子彼此独立,在某根因子上怎么拿主意,不牵动别的因子。这份因子之间的独立,正是第七章"算符 × 布局 = 和,不是积"那条定理的种子:物理结构沿着这些因子分开,执行的选择也沿着同一组因子分开,两边各走各的,到降低那一刻才碰头。这一节只把种子埋下,第三章让它生根,第七章让它结果。

## 2.3 场:$\mathcal{V}_{\text{fields}}$

第 2.1 节把 $\mathcal{S}$ 分成两半,本节看后一半 $\mathcal{V}_{\text{fields}}$。它装的是粒子赖以运动、又由粒子自身产生的电磁场:静电势 $\phi$、平行矢势 $A_\parallel$、平行磁扰动 $B_\parallel$、平行电场 $E_\parallel$。物理上各场的角色见 User 手册同节;这里只关心它住在什么空间里。

> **记号.** 环向角写 $\varphi$,静电势写 $\phi$。代码中二者皆名 `phi`,务必由上下文区分:作轴时是 $\varphi$,作场时是 $\phi$。

和分布函数不同,场只活在位形空间上——没有速度轴,也没有粒子种类轴(场是各物种共用的集体量)。于是每个场都是位形网格(环向角 × 极向网格)上的一个函数,而 $\mathcal{V}_{\text{fields}}$ 是四个场分量的直和。

> **定义 2.3(场空间).**
> $$\mathcal{V}_{\text{fields}}\;\cong\;\bigoplus_{c\,\in\,\{\phi,\,A_\parallel,\,B_\parallel,\,E_\parallel\}}\big(\mathbb{R}^{N_\varphi}\otimes\mathbb{R}^{N_{\mathrm{mesh}}}\big).$$

把它和 $\mathcal{V}_{\text{dist}}$ 摆在一起,差别一目了然:场空间正是分布空间"丢掉速度两因子 $\mathbb{R}^{N_{v_\parallel}}\otimes\mathbb{R}^{N_\mu}$、再丢掉物种因子 $\mathbb{R}^{N_{\mathrm{sp}}}$"之后剩下的东西。这个维数落差不是记账细节,而是 $f$ 与场之间耦合的全部要害,它定出两个方向的映射。从 $f$ 到场,是把速度两因子求和掉——即取矩,数学上是沿那两个因子的偏迹;从场到 $f$,是回旋平均加广播——把一个位形空间上的函数,沿速度与物种因子按结构抬回五维。这一上一下,正是第六章场求解、以及动理学与场之间适配器的种子。本节先点明这对映射的类型,留待第六章给出其算子形式。

## 2.4 逻辑轴与物理存储

前两节把状态空间写成张量积与直和,看起来已经很像数组形状了。但这里必须停一下,把两个层面分开。张量积因子给的是逻辑轴:哪一根轴表示 $\varphi$,哪一根表示 species,哪一根表示 mesh,哪一根表示 $v_\parallel$ 或 $\mu$。逻辑轴属于 $\mathbf{Phys}$ 的对象描述。数组在内存里怎么排、某根轴是否被切片、切片以后每个 rank 只看见哪一段,则属于 $\mathbf{Lay}$ 与 $\mathbf{Exec}$。

> **定义 2.4(逻辑轴).** 一个状态数组的逻辑轴,是从数组维度到物理因子的命名:
> $$
> \mathrm{axes}_{f}=(\varphi,\mathrm{species},\mathrm{mesh},v_\parallel,\mu),
> \qquad
> \mathrm{axes}_{\mathrm{field}}=(\varphi,\mathrm{mesh}).
> $$
> 逻辑轴只说明"这一维是什么",不说明"这一维存在哪里"。

这一定义解释了代码里 `StateAxes` 的地位。它不是后端布局,也不是设备布局;它只是把数组维度和物理因子绑在一起。`DynamicState.distribution` 可以是普通 host array,也可以是 local shard,以后还可以是 backend array;只要它仍声明同一组逻辑轴,它就是同一个 $\mathcal{V}_{\text{dist}}$ 的某种表示。`StateAxes.storage` 与 `sharding_layout` 记录的是表示的种类,而不是状态空间本身的定义。

于是有一个小而关键的投影:
$$
U_{\mathrm{state}}:
(\text{array},\mathrm{axes},\mathrm{storage},\Lambda)
\longmapsto
(\text{array},\mathrm{axes}).
$$
它忘掉 storage 与布局,只留下物理可解释的轴。第 3 章会把被忘掉的那部分正式组织成 $\mathbf{Lay}$;本节只指出它不属于 $\mathbf{Phys}$ 对象的身份证明。换句话说,局部数组、全局数组、backend array 是同一个状态在不同表示层里的样子;它们并不是三个不同的物理状态空间。

> **注.** 这不是说 storage 不重要。相反,一旦进入执行,storage 决定能不能本地求导、需不需要 halo、场求解是否要 gather。但这些都是降低以后的事实。若把它们塞进模型或状态的物理定义里,第 7 章的自然性命题就会在起点处失效。

## 2.5 后端与坐标的无涉

> **定理 2.1 (Claim 2.1).** 状态与静态模型不依赖后端,也不依赖任何坐标选择。形式:存在 forgetful 结构,使 $\mathbf{Phys}$ 的对象不携带 $\mathbf{Lay}$ 或 $\mathbf{Exec}$ 数据。误差:精确(结构性)。

**证明.** 先看后端。模型 $M$ 定出 $\mathcal{S}(M)$ 所需的资料,在第 2.1 节已列明:几何、速度网格、物种、离散阶数和数值策略。这里没有 device,没有 process index,没有 collective primitive,也没有 backend array 类型。状态作为 $\mathcal{S}(M)$ 的点,由分布函数、场、时间标量和逻辑轴组成;第 2.4 节的遗忘映射 $U_{\mathrm{state}}$ 把 storage 与布局忘掉以后,仍保留完整的物理解释。因此后端信息不是 $\mathbf{Phys}$ 对象的组成部分,而是降低后附加的执行资料。

代码里的依赖方向正对应这个论证。`state` 与 `model` 可以命名 `sharding` 的布局描述,因为布局是第 3 章要施加的外部表示选择;但它们不得导入 `backend`、`runtime`、`kinetic`、`field_solver`、`timestep` 或 `cli`。这条限制由 `test_architecture_layers.py` 中的 `test_case_state_model_contract_boundaries` 检验。测试不是定理的替代品,而是它在代码层面的护栏:一旦模型层开始知道后端怎样执行,Claim 2.1 就被破坏。

再看坐标。这里的"不依赖坐标"有两层。第一层是几何坐标:模型可以持有几何对象,但不把某套 field-aligned 坐标当作物理状态的定义。状态空间只说场和分布住在位形空间与速度空间上;至于平行导数如何由 R-Z-$\varphi$ 网格、场线映射和插值重建,是算符的事,不是状态对象的事。第二层是执行坐标:同一根逻辑轴可以全局存储,可以沿 $\varphi$ 分片,也可以以后放进 JAX device placement;这些选择改变 $\Lambda$,不改变 $\mathcal{S}(M)$。

形式上,存在一个遗忘函子
$$
U:\mathbf{Exec}\longrightarrow\mathbf{Phys},
$$
它把一个带布局的对象 $\mathcal{S}_\Lambda$ 连同其上的可执行核、storage、process 拓扑、device placement 一并忘掉,只留下"它是哪一个 $\mathcal{S}(M)$ 的表示"这一对象身份。换一种布局 $\Lambda$,只是换 $\mathbf{Exec}$ 里的一个对象;沿 $U$ 看过去,单进程态与多 rank 态落在同一个 $\mathbf{Phys}$ 对象上。此处没有数值近似,因此误差为精确的结构性等式。

> **注(与第一章无伴随的分际).** $U$ 遗忘的是表示装饰与对象身份,而不是把离散数组重建为连续态。把离散值接回连续 $\mathcal{S}(M)$ 的那座桥,是第三章那个有损的采样映射 $\pi_\Lambda$,其逆不存在(第一章)。本节的等式是结构性的,落在对象层,不跨越 $\pi_\Lambda$,故不带 $+O(h^k)$;截断误差只在第三章引入 $\pi_\Lambda$ 作用于具体数值之后才出现。两者并不矛盾:一个说"是哪个物理对象"精确可辨,另一个说"连续态无法从采样精确复原"。

证毕。
