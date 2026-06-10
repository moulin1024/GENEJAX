# 第 3 章 · 离散化与布局:$\pi_\Lambda$ 与 $\mathbf{Lay}$

> 镜像:[User §3](../user/03-discretization-and-layout.md)

## 3.1 离散化:采样与排布

离散化映射 $\pi_\Lambda$ 在第一章已命名。本节把它分解,因为它的两个因子行为迥异,而全书对误差的记账,全靠把这两者分清。

> **定义 3.1(离散化).** 一个离散化 $\Lambda=(g,\ell)$ 由一个网格 $g$(每根轴上采样点的数目与位置)与一个布局 $\ell$(采样数组如何切分、如何摊到各设备上)组成。离散化映射分解为
> $$\pi_\Lambda=\mathrm{arrange}_\ell\circ\mathrm{sample}_g,$$
> 其中 $\mathrm{sample}_g:\mathcal{S}\to\mathcal{S}_g$ 把连续状态采样到网格上,$\mathrm{arrange}_\ell:\mathcal{S}_g\to\mathcal{S}_\Lambda$ 把采样数组重排为已摊开的形态。

> **注(有损与无损).** $\mathrm{sample}_g$ 有损:它没有逆(第一章),凡跨越它的等式都带 $+O(h^k)$。$\mathrm{arrange}_\ell$ 是同构:它只对数组元素作置换与切分,不丢信息,$\mathrm{arrange}_\ell^{-1}$ 精确存在。这正是第 2.5 节那条分际的精确形态——布局可被精确遗忘,采样不能。全书的截断误差,全部住在 $\mathrm{sample}_g$ 里;第七章的自然性,全部住在 $\mathrm{arrange}_\ell$ 里。

这一分解决定了本章的重心。网格 $g$ 大体由模型(第二章)与网格生成所定:它决定 $\mathcal{S}_g$ 的维数,也决定那个无可回避的截断阶。真正可变、也真正需要被组织起来的,是布局 $\ell$。第二章 §2.2 留下的那粒种子——分布空间沿因子分解、各因子彼此独立——在此处生根:$\ell$ 正是逐因子地裁定每根轴如何切分与摆放,而因子的独立性保证这些裁定互不牵动。

往下三节展开 $\ell$。§3.2 给出分片的请求形式 `ShardingSpec`,并证明单进程是其中分区数全为一的特例(Claim 3.1)。§3.3 给出 halo,即一根被切分的轴所需的邻域宽度,它来自算符的支集 $\sigma$(第四章),是物理在布局上的落地。§3.4 把全部布局打包成范畴 $\mathbf{Lay}$:对象是布局,态射是重分片 $\rho:\Lambda\to\Lambda'$;这正是第七章自然性所遍历的范畴。

## 3.2 分片:沿轴切分

布局 $\ell$ 的核心是分片:沿哪些轴切、各切几片。

> **定义 3.2(分片请求).** 一个分片请求给每根轴 $a$ 指定一个片数 $p_a\in\mathbb{N}_{\ge 1}$,默认 $p_a=1$(该轴复制,不切),并附一个 halo 宽度(见 §3.3)。代码中即 `ShardingSpec`,由若干 `AxisShardingSpec(axis, parts, halo_width)` 组成。

第二章 §2.2 已证分布空间沿轴分解为张量积 $\mathcal{V}_{\text{dist}}\cong\bigotimes_a\mathbb{R}^{N_a}$。分片请求正是逐因子地作用其上:把因子 $\mathbb{R}^{N_a}$ 细分为 $p_a$ 个相邻块,与其余因子无关。进程则排成这些逐轴分区的笛卡尔积,故其总数为

$$
P=\prod_a p_a.
$$

轴的张量积,由此被进程的笛卡尔积所镜像;正是这一镜像,从结构上保证了不同轴上的选择互不干涉。一根全局尺寸为 $N_a$、切成 $p_a$ 片的轴,每个进程持有一个相邻块;在解析后的布局(§3.4)里,这记作区间 $[\text{local\_start},\text{local\_end})$ 连同 $\text{global\_size}=N_a$。本地形状是各轴块长之积,全局形状是各 $N_a$ 之积。

> **注(当前实现).** 笛卡尔积 $P=\prod_a p_a$ 是 `ShardingSpec`(逐轴 `AxisShardingSpec`)所容许的一般设计。当前的 `resolve_sharding_layout` 只实现其一个切片:至多一根轴被切分,且该轴 $p_a$ 须等于 `process_count`,否则抛 `NotImplementedError`。多轴笛卡尔网格是设计契约,代码尚未补齐。本书按设计契约陈述,实现切片在此注明——这是"文档先于代码"立场的一处具体兑现。

由 §3.1,每个 $\mathrm{arrange}_\ell$ 都是同构——它只重排与切分数组元素,不丢信息。于是重分片 $\rho:\Lambda\to\Lambda'$ 皆可逆($\rho^{-1}$ 即反向的 gather/scatter),范畴 $\mathbf{Lay}$ 是一个**群胚**:任意两个布局都经某个重分片彼此同构。Claim 3.1 由此得一个干净的陈述。

> **定理 3.1 (Claim 3.1:单进程是一个布局).** 单进程执行,是所有 $p_a=1$ 的那个分片请求。它是 $\mathbf{Lay}$ 的一个对象,而非另一种构造;在群胚 $\mathbf{Lay}$ 中它与每个布局同构。误差:精确(结构性)。

> **证明.** 取所有 $p_a=1$。则 $P=\prod_a p_a=1$,每根轴的区间为 $[0,N_a)$,本地形状等于全局形状,$\mathrm{arrange}_\ell=\mathrm{id}$,故 $\pi_\Lambda=\mathrm{sample}_g$:单进程布局在采样之上一无所加。又因 $\mathbf{Lay}$ 是群胚,任一布局 $\Lambda'$ 经某个可逆重分片与单进程对象相连。故单进程不是独立的架构,而是这一群胚中 $\mathrm{arrange}=\mathrm{id}$ 的那个区分点。此处不跨越 $\mathrm{sample}_g$,无数值近似,等式为精确的结构性等式。证毕。

## 3.3 Halo:差分要邻居

切分一根轴,使算符的 stencil 在块的边缘够到邻进程的数据。halo 是为此而设的虚格边。

> **定义 3.3(Halo).** 设算符在轴 $a$ 上的 stencil 跨度为 $w_a$。在一根被切分的轴上,它需要宽度 $w_a$ 的 halo:每个本地块 $[s,e)$ 被扩成 $[s-w_a,\,e+w_a)$,新增的项为虚格。在进程边界处,虚格由相邻进程的交换填充;在区域边界处,由边界模式填充(如 $\varphi$ 的周期绕回)。宽度 $w_a$ 是算符支集 $\sigma$ 的资料(第四章),而非布局的资料。

> **注(物理在布局上落地).** halo 是 $\sigma$(物理)与 $\ell$(布局)第一次具体相遇。算符声明它的跨度,布局分配虚格并调度交换。代码中,这一声明是一个 `CommunicationPlan`,由若干 `requires_halo(axis, width, boundary)` 组成。

虚格是冗余的:它们是被持有数据(连同边界模式)的函数,不携带新信息。因此带 halo 的 $\mathrm{arrange}_\ell$,仍是到无虚格数组的同构——§3.1 的无损性、§3.2 的群胚结构不受 halo 干扰。halo 是执行时的便利,不是状态空间的扩充。

> **注(lax 复合).** 算符串联时,halo 需求合并:每根轴上所需宽度取最大(对不同的邻域集合则取并),即 $\sigma(g\circ f)\le\sigma(g)\star\sigma(f)$。这正是第一章预告的 laxness,第四章将其写精确。

## 3.4 布局范畴 Lay:重分片作为态射

前三节做完了布局 $\ell$ 的全部选择。本节把它们收成一个范畴。

> **定义 3.4(范畴 Lay).** $\mathbf{Lay}$ 的对象是解析后的布局:一个布局给每根轴一个分区 $\mathrm{AxisPartition}(\text{global\_size},\text{local\_start},\text{local\_end},\text{halo\_width})$,连同一个进程网格 $(\text{process\_index},\text{process\_count}=\prod_a p_a)$。其态射是重分片 $\rho:\Lambda\to\Lambda'$,即把数据从一种分区重分布到另一种的映射;恒等态射是空操作,复合是重分布的接续。由 §3.2,每个态射可逆,故 $\mathbf{Lay}$ 是群胚。

请求与对象须分开。请求是 `ShardingSpec`(§3.2),只说"把 $\varphi$ 切 4 片"这一层意图。解析则把请求、网格尺寸、进程信息三者合成一个对象:

$$
\texttt{resolve\_sharding\_layout}:(\texttt{ShardingSpec},\ \{N_a\}_a,\ \texttt{ProcessInfo})\longmapsto \texttt{ShardingLayout}\in\mathbf{Lay}.
$$

`ShardingSpec` 是语法,$\mathbf{Lay}$ 中的 `ShardingLayout` 才是对象。每个 `AxisPartition` 记一个 `halo_width`,布局所留的 halo 须满足算符在 §3.3 所声明的需求;算符的通信需求本身——`CommunicationPlan`,即第四章的支集 $\sigma$——并不熔进布局,而是与布局并列,一道绑在下面的运行时上下文里。

> **注(运行时契约).** 把解析后的 `ShardingLayout` 连同其 `CommunicationPlan` 绑在一起,即 `RuntimeShardContext`——这是运行时、观察者、IO 所共同消费的那一个对象。运行时须在状态分配、编译、推进、输出之前先收到它(第九章);下游各处不得各自从临时元数据里重新发明分片信息。一个解析好的布局,贯穿整条运行路径。

至此 $\pi_\Lambda$ 的两个因子各归其位:有损的 $\mathrm{sample}_g$ 由模型(第二章)与网格生成所定,无损的 $\mathrm{arrange}_\ell$ 由本章的群胚 $\mathbf{Lay}$ 所组织。脊椎的左半——离散化与布局——到此立稳。右半是降低 $\Pi_\Lambda:\mathbf{Phys}\to\mathbf{Exec}$,它以 $\Lambda\in\mathbf{Lay}$ 为参数;第七章的中心命题"降低对 $\mathbf{Lay}$ 自然",正是一个以本章所构造的群胚为指标的自然变换。本章造好了那个指标范畴,命题留待第七章。
