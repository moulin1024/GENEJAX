# 第 7 章 · 降低

> 本章整合 User §7 与 Theory §7:朴素的话领路,定义与定理在该结晶处结晶。

前六章把脊椎的左半搭齐了:算符(第四章的二元组)、布局(第三章的 $\mathbf{Lay}$)、还有走出 $\mathbf{Phys}$ 的场求解(第六章)。这一章站到脊椎的右半——降低 $\Pi_\Lambda$,那个把物理意图与执行细节撮合到一起的唯一碰头处。它要守三条承诺:拼装自由、布局无关、通信照带(§7.2–7.4)。其中第二条是全书的中心定理——第一章那句"换布局物理不变",在这里被证成一条自然性。读这一章,等于看脊椎合龙。

本章四节,正好是降低必须守住的三条承诺加一个总览:§7.1 把降低这条装配线摊开(它造出哪些后端朝向的记录、边界画在哪);§7.2 是拼装自由(降低尊重加法与复合,故你能为诊断拆开、为融合并拢而结果不变);§7.3 是布局无关(全书的中心定理:换布局物理精确不变,连截断阶都不差);§7.4 是通信携带(支集那一半经降低把并半格结构原样带过去)。前两条半在**值**那一侧(配方 $[\![\mathsf{op}]\!]$),最后一条在**通信**那一侧(支集 $\sigma$)——正好对应第四章那个二元组的两半,各自过关。

## 7.1 降低做什么:把算符摊到布局上

第一章给过脊椎的样子:

```text
operator = StaticRhs(model)
layout   = RuntimeLayout(sharding)
lowered  = backend.lower(operator, layout, policies)
state    = stepper.apply(lowered, state)
```

前六章一直在搭前两行:算符(第四章,配方加支集)和布局(第三章,$\mathbf{Lay}$)。这一章站到第三行—— `backend.lower`。降低拿三样东西,造出可运行的代码:算符、布局、和一个策略(选哪个后端、它有什么能力);产出是一个可执行的 stage——一段核,给它摊开了的状态,它算出摊开了的右端项。

回头看第一章那四行脊椎,降低正是第三行那个动词。第一行 `operator = StaticRhs(model)` 造算符($\mathbf{Phys}$,第四章);第二行 `layout = RuntimeLayout(sharding)` 造布局($\mathbf{Lay}$,第三章);第三行 `lowered = backend.lower(operator, layout, policies)` 把这两条独立的线、加上一个后端策略,撮合成可执行的 stage;第四行 `stepper.apply(lowered, state)` 才驱动它(第八章)。注意前两行彼此不看一眼——算符不知布局、布局不知算符——它们头一次相遇,就在第三行这个 `lower`。所以降低不是"又一个处理步骤",它是整个设计里**唯一**一处让物理意图与执行表示对上号的地方;这也是为什么后端专属之物只配住在这里。

> **定义 7.1(降低).** 给定算符 $\mathsf{op}=([\![\mathsf{op}]\!],\sigma)$、布局 $\Lambda$、后端策略 $p$,$\Pi_\Lambda(\mathsf{op},p)=\texttt{ExecutableStage}$,由一段在 $\mathcal{S}_\Lambda$ 上实现 $[\![\mathsf{op}]\!]$ 的核,与一份在 $\Lambda$ 上实现 $\sigma$ 的通信调度组成。这正是第四章那个二元组的**两半**各自落地:指称变成核,支集变成通信调度。代码里是一条装配线:`lower_runtime_plan` + `lower_dynamic_state` + `lower_communication_plan` → `build_executable_stage`。

把这条装配线的每一道工序认一遍,降低就不抽象了。`lower_dynamic_state` 把动态态降成一组 `LoweredArray`——每个数组记下它的名字、storage 模式(local 还是 global)、轴名、**全局形状与本地形状**,外加载荷与布局。`lower_runtime_plan` 把运行计划降成 `LoweredRuntimePlan`,挂上 `BackendCapabilities`(后端是 fake 还是 jax、支不支持 halo/reduction/gather)。`lower_communication_plan` 把抽象的支集逐条降成 `LoweredCommunicationAction`。`schedule_communication_actions` 把这些动作排成有序的 `CommunicationSchedule`。最后 `build_executable_stage` 把这几样裹成一个 `ExecutableStage`——那个可执行边界。一条流水线,五道工序,各管二元组的一小块。

那几样记录里,有两处细节是"布局无关"在数据结构上的预备。其一,`LoweredArray` 同时带 `global_shape` 与 `local_shape`:一个数组既知道自己在全局有多大,也知道本进程手里这片多大——这两份形状的并存,正是降低把"语义上的整张数组"与"物理上本地这一片"对上的地方。其二,`storage` 模式记着这数组按本地存(每片一份)还是按全局存(逻辑整张):同一个语义数组,在不同布局下 storage 可以不同,而它的语义身份(名字、轴名)不变。这两处,都是为 §7.3 那条"换布局值不变"在记录层先把账记清。

把这五道工序按"二元组两半"重新归个类,降低的结构就清爽了:`lower_dynamic_state`(连同将来真后端编出的核)走的是**配方**那一半——把 $[\![\mathsf{op}]\!]$ 与它作用的状态摊到布局上、编成能跑的核(§7.2 管它的加性与函子性,§7.3 管它的布局无关);`lower_communication_plan` + `schedule_communication_actions` 走的是**支集**那一半——把 $\sigma$ 解析成有序的通信调度(§7.4 管它的并半格同态)。`lower_runtime_plan` 供给两半共需的后端策略与能力,`build_executable_stage` 把两半裹回一个 stage。所以这条流水线不是五个零散步骤,而是"配方一路、支集一路、各按各的律、最后合一"——正是第四章那个二元组在降低处分两路、又汇一处的具体走法。

> **注(后端边界).** 这是后端专属之物(`BackendKind`、`BackendCapabilities`:JAX 编译、device mesh、partition spec)的**唯一**容身处(第一章、设计准则)。它之上,物理一无所知;它之下,有的也就只是这些。降低,就是物理意图与执行细节这两条线交汇的那一个点——全书反复说的那个"碰头处"。$\mathbf{Phys}$ 与 $\mathbf{Lay}$ 不携带其中任何一项。

为什么后端专属之物**只**能住在这里,值得再钉一遍。`BackendKind`(fake/jax)、`BackendCapabilities`(支不支持各类 collective)、将来的 device mesh 与 partition spec——这些是执行的细节,$\mathbf{Phys}$ 里没有它们(算符不知道后端)、$\mathbf{Lay}$ 里也没有(布局只管谁与谁相邻、每片多大,不管用什么 collective 库去搬)。它们唯一的合法容身处,就是降低这一个点。这条纪律的回报是:你换后端(fake→jax→将来别的),改的全在这一层与那个适配器协议背后;它之上,物理一无所知;它之下,有的也就这些。把所有"易变、专属、会过时"的东西收进一个点,正是让其余九章能稳定不动的前提。

> **注(当前实现).** 目前后端是 "fake":一个契约层的降低,把这条边界和它要守的三条律(§7.2–7.4)都跑通、都测到;真正的 JAX 后端还是个桩。按"文档先于代码"的立场,降低边界与其三条定理已定义、已在契约层受测,JAX 的落地是后话。

"文档先于代码"这个立场,在降低这一层最该解释一句。降低是整个设计的承重点——三条定理(§7.2–7.4)全压在它身上;若等到真 JAX 后端写完才定义这条边界,那三条律就成了"实现完才发现对不对"的事后检查。反过来,先把边界和它要守的律定义清楚、在契约层(fake 后端)测到,真后端就只是"填进一个已经被定理约束住的形状"——它能不能跑对,有定理和测试兜着,而非靠写的人记性好。fake 后端不是占位的草稿,它是这条边界的**可执行规格**:`lower_*` 这条装配线、那个适配器协议、那三条律,都在它身上跑通、受测;JAX 落地时,照着这个规格填 collective 即可。

把降低的产物摊开看,它造出一组后端朝向的记录:`LoweredArray`(载荷、storage 模式、轴、全局/本地形状)、`LoweredState`(降好的分布与场)、`LoweredCommunicationAction`(一条 halo/reduction/gather 动作的声明)、`CommunicationSchedule`(一个 stage 的有序动作步)、`ExecutableStage`(那个可执行边界)。降低函数也一一对应:`lower_array_view`、`lower_dynamic_state`、`lower_runtime_plan`、`lower_communication_plan`、`schedule_communication_actions`。其中 `lower_communication_plan` 把抽象需求逐条映成动作:`HaloRequirement → halo_exchange`、`ReductionRequirement → reduction`、`GatherRequirement → gather`。

> **注(先验证,再构造可执行).** `build_executable_stage` 有一道硬闸:`validated` 必须为真,否则直接抛错("stage inputs must be validated before executable construction")。这把"降低"分成了泾渭分明的两段——先验证(形状、轴、能力对不对),再构造那个能跑的 stage。还有一道可选的能力闸:`_validate_capabilities` 把每条通信动作对着 `BackendCapabilities` 查一遍——后端若不支持 gather,带 gather 的 stage 就构造不出来。两道闸都在"造出可执行物之前"拦,而非让一个不合法的 stage 跑到一半才炸。这正是"碰头处"该有的纪律:物理意图与执行能力在这里对账,对不上就别往下走。

这条装配线上藏着第三章那条命题的一个最干净的实例。`schedule_communication_actions` 头一件事就是问:这个布局是不是单进程(`process_count == 1`)?若是,它**直接返回一个空调度**——一条通信动作都不排。想想这多漂亮:同一个算符、同一份支集 $\sigma$(它照样声明要 halo、要 reduction),降到单进程布局上,通信调度自然塌成空;降到多进程布局上,才解析出真正的 collective。算符那一侧一个字没改,通信的有无全由布局定。这就是 Claim 3.1"单进程是布局的一个特例(所有分区数为 1)"在降低处的样子:不是单进程走一条特制的无通信代码,而是同一条降低,在 $\text{process\_count}=1$ 这个特例上,通信项**恰好为空**。

那个 `ExecutableStage` 目前能"跑"到什么程度,也该老实说:它的 `run` 在 fake 后端只是返回降好的状态(或一个注入的结果)——并不真编译 JAX、不真发 collective。但这正是契约层要的:它让"降低产出一个可执行边界"这件事有了具体形状,让三条律有东西可测,而把"真把核编译出来、真把数据搬起来"留给后端适配器与将来的 JAX 落地。边界先立,执行后填——又一次"文档/契约先于实现"。

真正搬数据的那一层,藏在一个叫 `CommunicationAdapter` 的协议后面,它只声明四个方法:`exchange_halo`、`reduce`、`gather`、`broadcast`。不同后端实现这同一个协议:`FakeCommunicationAdapter` 只校验能力、返回元数据,不动数据(当前契约层用它);`LocalCommunicationAdapter` 用本地 numpy 真的搬;`JaxCommunicationAdapter` 是 JAX 载荷的原型。要紧的是:真实通信的新原型,只需实现这个适配器协议,而**不**去改运行时、状态、stage 或物理代码。这正是"碰头处"的边界纪律——把一切后端易变之物,关进这一个协议背后。

把这个协议的形状再看清:`CommunicationAdapter` 只声明四个方法——`exchange_halo`、`reduce`、`gather`、`broadcast`——每个吃一条 `LoweredCommunicationAction`、吐一份 `CommunicationAdapterResult`。三种实现各填这同一张表:`FakeCommunicationAdapter` 只 `require_action_support` 校验能力、返回元数据,半个数据都不动(契约层与文档先行用它);`LocalCommunicationAdapter` 用本地 numpy 在"假装多进程"的数组间真的搬(单机测多片语义);`JaxCommunicationAdapter` 把动作映成 JAX 的进程级 collective(`jax_process_halo_axis_array`、`jax_process_reduce_sum`、`jax_process_all_gather_axis_array`、`jax_broadcast_from_primary`)的原型。要害是:换后端、上真 collective,你**只**实现这一个协议的四个方法,而运行时、状态、stage、物理代码一行不动。一切后端易变之物——device mesh、partition spec、collective 怎么发——全关在这四个方法背后。

那个"单机就能逐位验证多片"的本事,具体靠的是一层"假装多进程"的本地搬运。`LocalCommunicationAdapter` 背后是一组在普通进程里、对一排"rank 数组"真的做搬运的函数:`exchange_halo_rank_arrays`(在相邻 rank 的数组间换边界层)、`reduce_rank_arrays`(把各 rank 的部分和加起来)、`gather_rank_arrays`(把各 rank 拼回整张)、`broadcast_global_array`(把整张发给各 rank)。它们不需要真起多进程、不需要 MPI——在一台机器上,把"如果切成 N 片、各片该看到什么"老老实实算出来。于是 `test_sharding_*` 能在单机上,把"假装 N 片"的结果与"真单片"的结果逐位比对,验证 §7.3 那条自然性。`apply_local_communication_actions`/`apply_jax_communication_actions` 则把适配器算出的结果搬回状态——这是降低产物真正"动起来"的那一层(本地 numpy 真动、JAX 原型半动、fake 不动)。

值得顺带一提:这些降低记录里的"附加信息"也都是**带类型**的——`LoweredRuntimePlan.metadata` 是一串带名的元组,`LoweredCommunicationAction.payload` 也是(halo 带 `width`/`boundary`,reduction 带 `operation`,gather 带 `target`)。这与第四章那个"诊断要带类型、不要随手字典"是同一种洁癖:降低产物里有什么、每项什么含义,在结构上就钉死,而非塞进一个谁也说不清键的自由字典。后端读这些 payload 去发对应的 collective 时,读到的是有名有姓的字段,不是猜键。

本章其余三节,是降低必须守住的三个承诺:拼装自由(§7.2)、布局无关(§7.3)、通信照带(§7.4)。正是这三条,让"一条运行路径"成为可能。

## 7.2 拼装自由:函子性与加性

第四章 §4.4 许过一个诺:降低会尊重那个加号。这里把诺还上,再添一个同样的——关于复合。**加性**:把静态、碰撞、感应各自降低再相加,和把整个和一次降低,是同一回事;道理朴素——把数组摊到布局上,和把数组加起来,可交换次序(摊开只是重排,而重排对加法透明)。**函子性**:一串接续的 stage 降下来,就是先做降好的 $f$、再做降好的 $g$。

> **定理 7.1 (Claim 7.1:拼装自由).** $\Pi_\Lambda$ 既加性又函子:$\Pi_\Lambda(f+g)=\Pi_\Lambda(f)+\Pi_\Lambda(g)$,$\Pi_\Lambda(0)=0$;$\Pi_\Lambda(g\circ f)=\Pi_\Lambda(g)\circ\Pi_\Lambda(f)$,$\Pi_\Lambda(\mathrm{id})=\mathrm{id}$。误差:精确(结构性)。守护:`test_backend_lowering`。

> **证明.** 在算符上,降低取共轭形 $\Pi_\Lambda(\,\cdot\,)=\mathrm{arrange}_\ell\circ(\,\cdot\,)_g\circ\mathrm{arrange}_\ell^{-1}$,$(\,\cdot\,)_g$ 为网格层离散算子,$\mathrm{arrange}_\ell$ 为线性同构(§3.1)。线性给出加性;共轭给出函子性($\mathrm{arrange}_\ell^{-1}\mathrm{arrange}_\ell=\mathrm{id}$ 相消)。全程精确:$\mathrm{arrange}_\ell$ 无损,此比较不跨 $\mathrm{sample}_g$(两边同一网格 $g$)。证毕。$\qquad\blacksquare$

这条证明短,可那个"共轭形"值得多嚼一口,因为加性与函子性都从它一句话流出。降低把算符写成 $\Pi_\Lambda(\,\cdot\,)=\mathrm{arrange}_\ell\circ(\,\cdot\,)_g\circ\mathrm{arrange}_\ell^{-1}$:先用 $\mathrm{arrange}_\ell^{-1}$ 把摊开的数组"理回"网格形状,在网格层做那个算子 $(\,\cdot\,)_g$,再用 $\mathrm{arrange}_\ell$ 摊回布局形状。**加性**来自 $\mathrm{arrange}_\ell$ 线性:摊开是纯重排,重排对加法透明,所以 $\Pi(f+g)=\Pi f+\Pi g$。**函子性**来自共轭相消:$\Pi(g)\circ\Pi(f)$ 中间夹着 $\mathrm{arrange}_\ell^{-1}\mathrm{arrange}_\ell=\mathrm{id}$,一抵消就成了 $\Pi(g\circ f)$。两条都精确,因为 $\mathrm{arrange}_\ell$ 无损、且这比较不跨 $\mathrm{sample}_g$(两边同一网格 $g$)。一个"无损重排 + 在网格层做事 + 摊回"的三明治,加法穿得过、复合穿得过——这就是拼装自由的全部机理。

回报就是"拼装自由"。既然 $+$ 和 $\circ$ 都安然穿过降低,你就可以随你方便地重组这些项与 stage:为诊断拆开看每项贡献,为融合并成一个大核,为剖析分别计时——而结果一字不差地相同,且这"相同"是**精确**的(说的是数组怎么相加、复合,而这是精确的)。正是这一条,让生产、剖析、内存共用同一条运行路径(Claim 9.2)。

> **例(拆开降 = 合起来降).** 静态、碰撞、感应三项,你有两种降法:(甲)把三项各自降低,得三个降好的核,运行时把三份摊开的 RHS 相加;(乙)先把三项之和当一个算符降低,得一个核。Claim 7.1 说甲、乙的结果**逐位相同**——因为降低对加法透明(摊开只是重排,重排不改加法)。这不是"近似相同",是数组逐元素相等。于是诊断模式(甲,看每项贡献)与生产融合模式(乙,少几趟内存往返)算出的总 RHS 一模一样,你不必为两种模式各写一套算符,也不必担心它们物理上会分叉。

> **注(零与恒等也守).** Claim 7.1 除了加性与函子性,还顺带两条平凡却有用的:$\Pi_\Lambda(0)=0$、$\Pi_\Lambda(\mathrm{id})=\mathrm{id}$。零守恒的现金价值在 §4.4 那个"开关物理"——关掉某项让它贡献零,降低后还是零,不必为"少一项"另写降低路径;恒等守恒则让"什么都不做的那一步"降下来仍是什么都不做。合起来,降低不只是个线性映射,它是一个**保结构**的映射:加法、零、复合、恒等,这套交换幺半群兼范畴的结构,一样不漏地被带到执行侧。

函子性($\Pi(g\circ f)=\Pi(g)\circ\Pi(f)$)这一半,回报在第八章才全显:时间步把一个个 stage **复合**起来(先做这一 stage、再做下一 stage),而 RK 的每一步又是状态与导数的仿射组合。既然降低尊重复合,"先把各 stage 降好再按 Butcher 表组合"就等于"先按表组合好再整体降低"——stepper 因此**白白继承**降低的函子性,不必自己证任何关于布局的定理。所以本章这条看似抽象的函子性,正是第八章 stepper 能落在脊椎之内、而非另立一套"分片版 stepper"的根。加性管第四章那个相加的 RHS,函子性管第八章那个复合的时间步——降低把两种凑法都原样带过去。

> **例(同一批零件,三种拼法).** 拿"剖析"当例子:你想给静态、碰撞、感应各自计时,看谁占大头。拼装自由让你直接拆开降好的三个核、分别计时、再相加——而算出的总 RHS 与生产时那个融合核**逐位相同**。所以剖析量到的,就是生产真会跑的那批零件,只是拼法不同(拆开计时 vs 融合跑)。诊断模式同理:拆开看每项贡献,不必另写算符。生产、剖析、诊断,共用同一批降好的零件,差的只是怎么拼——这正是第九章"一条运行路径"在算符侧的根。

举个"拼装自由"省事的实例。生产时,你想把静态、碰撞、感应融成一个大核,少几趟内存往返;诊断时,你想把三项拆开、各自算出来看谁贡献多少;剖析时,你想给每项单独计时。函子性与加性保证:这三种拼法,算出的总 RHS **逐位相同**(不是近似相同——是数组相加、复合的精确相同)。于是你不必为"诊断模式"另写一套算符、也不必担心"融合版"和"拆开版"会算出不同的物理。同一批降好的零件,爱怎么拼怎么拼,物理不变。这就是第九章"一条运行路径同时服务生产/剖析/内存"在算符侧的根:那条路径之所以能只有一条,正因为拼法的自由不改变结果。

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

把这条"精确"再放到第一章那个类比里,它就不只是个技术结论了。第一章说自然性是"不依赖基的选择"的范畴论名字,还举了 $V\cong V^{**}$ 那个不依赖挑哪组基的典范同构。布局无关是同一回事在执行侧的化身:降好的算符不依赖你切哪根轴、切几片——重分片 $R_\rho$ 只经 $\mathrm{arrange}$(无损),不跨 $\mathrm{sample}_g$(有损),所以"先重分片再走一步"与"先走一步再重分片"两条路在交换图里合龙,且合得**精确**。物理是真的不知道、也真的不在乎自己跑在几张 GPU 上——这不是工程上的乐观,是这条精确自然性的直接推论。

> **例(单机调试、千卡信任).** 这条自然性最实在的现金价值:你在一个进程上把一步算出来,再在一千个进程上把同一步算出来,两者**逐比特**相符——这正是 `test_sharding_*` 在做的(拿单机结果与多片结果逐位比对)。为什么敢这么信?因为多片无非是把同一张网格的数组按 $\mathrm{arrange}$ 切开、算完再拼回,而 $\mathrm{arrange}$ 无损、降低对它自然。唯一要老实补的是:真实浮点下,不同布局的 halo 求和、gather 拼接把一串数按不同次序相加,末一两个比特可能不同——那是 $O(\varepsilon_{\text{machine}})$(浮点加法非结合),不是 $O(h^k)$。所以严格说是"逐位相符到机器精度",而非数学上的逐位恒等;但这点末位差与离散化误差不在一个量级,也不随网格变细而变——它纯是求和次序的舍入足迹。

> **注(脊椎).** 这是中心定理。降低 $\Pi_{(-)}:\mathbf{Phys}\to[\mathbf{Lay},\mathbf{Exec}]$ 对 $\mathbf{Lay}$ 自然;而自然性正是"不依赖选择"的范畴论名称。它是第一、五章坐标无关的上移一层——且**精确**,连截断阶都不差。物理是真的不知道、也真的不在乎自己跑在几张 GPU 上、你切了哪根轴。落到实处:你可以在一个进程上调试,而信任一千个进程上的答案;串行与并行逐比特相符(`test_sharding_*`)是它经验侧的面孔。

为什么这条等号能是**精确**的、而全书别处那么多等号都带 $O(h^k)$?分水岭在它跨不跨 $\mathrm{sample}_g$。带 $O(h^k)$ 的那些等号(离散对真值),跨了采样——把连续的真东西压成网格上的有限样本,那一压必有截断。可布局无关这条等号,两边用的是**同一张网格** $g$:重分片只动 $\mathrm{arrange}_\ell$(把同一张网格的数组重新切片、无损),从不碰 $\mathrm{sample}_g$。同一个 $\mathrm{sample}_g$ 的截断在等号两边各出现一次、一比较就抵消,于是等号精确。一句话:凡只经重排者精确,凡跨越采样向真值者方带 $O(h^k)$——布局无关落在前者,这与第十章那条"回归比较精确、收敛比较带截断"完全同源。

那张交换图值得逐条读一遍,因为它就是"布局无关"四个字的全部内容。上排:在布局 $\Lambda$ 上走一步 $\Pi_\Lambda(\mathsf{op})$。左列与右列:重分片 $R_\rho$ 把状态从 $\Lambda$ 搬到 $\Lambda'$。下排:在布局 $\Lambda'$ 上走一步。图交换的意思是:从左上角出发,"先走一步($\Lambda$ 上)再重分片到 $\Lambda'$"(上排接右列),与"先重分片到 $\Lambda'$ 再走一步($\Lambda'$ 上)"(左列接下排),落到右下角是**同一个**状态。这就是为什么你能在小布局上算、信任大布局的结果:两条路殊途同归,且归得精确。范畴论把这种"对每个 $\rho$ 都交换"叫自然变换——降低 $\Pi_{(-)}(\mathsf{op})$ 对布局函子自然;而自然,正是"不依赖选择"的精确名字。

那个重分片 $R_\rho$ 本身也值得点一句,它来自第三章那个群胚:$R_\rho=\mathrm{arrange}_{\ell'}\circ\mathrm{arrange}_\ell^{-1}$——先用 $\mathrm{arrange}_\ell^{-1}$ 把布局 $\Lambda$ 的数组理回网格、再用 $\mathrm{arrange}_{\ell'}$ 摊成布局 $\Lambda'$。因为每个 $\mathrm{arrange}$ 都是无损同构,$R_\rho$ 也无损、且可逆($R_\rho^{-1}=R_{\rho^{-1}}$)——任何两个布局之间都有一条无损的重分片路,这些重分片在复合下构成群胚。证明里两边各自约化成 $\mathrm{arrange}_{\ell'}\,A_g\,\mathrm{arrange}_\ell^{-1}$ 而相等,靠的正是这个:$R_\rho$ 与 $\Pi_\Lambda$ 都由同一族 $\mathrm{arrange}$ 搭成,中间的 $\mathrm{arrange}_\ell^{-1}\mathrm{arrange}_\ell$ 一抵消,两条路就合成同一个表达式。布局之间的"换"是无损可逆的,这是布局无关能精确成立的群胚根基。

再说一句这条定理"精确"二字的分量,因为它和别处那些带 $O(h^k)$ 的等号不是一回事。布局无关是**精确**的(至多差浮点末位),而非收敛意义的近似——道理在 §3.1:重分片只经 $\mathrm{arrange}_\ell$(无损),不跨 $\mathrm{sample}_g$(有损)。这与第一章那个"自然 = 不依赖基的选择"的类比严丝合缝:正如 $V\cong V^{**}$ 不依赖你挑哪组基、是精确的典范同构,降好的算符也不依赖你切哪根轴、是精确地布局无关。于是"单机调试、千卡信任"不是工程上的乐观,是这条精确自然性的直接推论;`test_sharding_*` 拿单机与多片的结果逐位比对,正是它经验侧那张脸。

> **注(什么会毁掉自然性).** 这条精确自然性不是白来的,它依赖一个前提:那一步是**纯**的(第八章)——吃一个状态、产一个新状态,绝不原地涂改。设想 stepper 原地改了状态:那么"先重分片再走一步"会在 $\Lambda'$ 的副本上改,"先走一步再重分片"会在 $\Lambda$ 的副本上改,两者改的是不同的内存,交换图立刻塌。正因为每一步都产新状态、旧状态一根毫毛不动,$R_\rho$ 与 $\Pi_\Lambda$ 才能在图里自由对易。所以 §7.3 这条中心定理,暗暗欠着第八章那条"纯性"——这也是为什么本书在时间步那章会郑重其事地强调 `state = step_result.state` 是重绑、不是涂改。

这条定理在日常开发里的用法,朴素得几乎像作弊:你在一台机器、单进程上把物理调对、把数值看准,然后放心地把同一份算符、同一份模型,丢到几百上千个进程上去跑——你不必重新验证物理,因为布局无关保证了多进程算的就是单进程算的那同一件事(至多差浮点末位)。调试的难度因此与并行规模**解耦**:并行是布局的事(第三章),物理是算符的事(第四章),两者只在降低处相接,而降低对布局自然。把"能不能正确并行"从"物理对不对"里彻底摘出去,是这条定理给开发者最实在的礼物。

## 7.4 通信的携带:lax 相容

两个承诺还完了,都在**值**这一侧。第三个,关乎算符的**另一半**——支集 $\sigma$(第四章)。降低拿过 $\sigma$,把它变成这个布局下一份实际的通信调度:每条 halo 变成相邻进程间的交换,每条 reduction 变成 all-reduce,每条 gather 变成 gather。布局知道谁跟谁相邻(第三章),$\sigma$ 知道该送什么,降低把两边撮合到一起。

> **定义 7.2($\sigma$ 的降低).** $\Pi_\Lambda^{\sigma}:\text{CommPlans}\to\text{Schedules}_\Lambda$,把每条 halo/reduction/gather 需求按布局 $\Lambda$ 的进程拓扑(§3.4)解析为一次 collective。代码中即 `lower_communication_plan`。

把这个"并半格同态"落到代码,就是 `lower_communication_plan` 那几行:它遍历支集里的每条需求,`HaloRequirement` 映成一条 `halo_exchange` 动作、`ReductionRequirement` 映成 `reduction`、`GatherRequirement` 映成 `gather`——逐条、保结构地映。需求集合的并($\vee$,即第四章 `combine_requirements` 的去重并集)映成动作集合的并;空计划 $\bot$ 映成空动作元组。正因为它是逐条、保并的同态,"先把一串算符的支集合并、再降低"与"先各自降低、再合并动作"必得同一份调度——这就是 Claim 7.3 那句"先并再降 = 先降再并"。

> **定理 7.3 (Claim 7.3:lax 相容).** $\Pi_\Lambda^{\sigma}$ 是并半格同态:$\Pi_\Lambda^{\sigma}(p\vee q)=\Pi_\Lambda^{\sigma}(p)\vee\Pi_\Lambda^{\sigma}(q)$,$\Pi_\Lambda^{\sigma}(\bot)=\varnothing$。故复合算符的通信无论"先并再降"还是"先降再并"得同一调度,且 §4.3 的 lax 不等式被照实携带:$\Pi_\Lambda^{\sigma}(\sigma(g\circ f))\sqsubseteq\Pi_\Lambda^{\sigma}(\sigma(g))\vee\Pi_\Lambda^{\sigma}(\sigma(f))$。误差:降低本身精确;lax 自 §4.3 继承。守护:`test_kinetic_communication_contract`。

> **证明.** 解析逐需求进行,需求的并集映为已解析 collective 的并集(去重保留),$\bot$ 映为空调度,故为并半格同态。$\sqsubseteq$ 由 $\sigma(g\circ f)\le\sigma(g)\vee\sigma(f)$(§4.3)与单调性得。证毕。$\qquad\blacksquare$

那条 lax 不等式经降低还成立,靠的是降低的**单调性**:支集大的,解析出的调度也大(覆盖更多)。$\sigma(g\circ f)\le\sigma(g)\vee\sigma(f)$ 在算符侧成立,降低单调,故 $\Pi^\sigma(\sigma(g\circ f))\sqsubseteq\Pi^\sigma(\sigma(g))\vee\Pi^\sigma(\sigma(f))$ 在调度侧也成立——lax 不等式被原样继承,不被放大也不被收紧。这就是 §7.4 证明里那句"由单调性得"的分量:降低不替你优化通信(那会破坏可预测性),也不替你加码(那会浪费带宽),它只忠实地把算符侧的那条偏序搬到调度侧。诚实的搬运工,不是精明的优化器——这正是这一处 lax 该有的品格。

> **注(算符 × 布局 = 和,通信侧).** 物理声明 $\sigma$,布局供给拓扑(谁与谁相邻),降低且唯有降低将二者解析相接。$\sigma$ 从不打听进程拓扑,$\Lambda$ 从不打听 stencil——前者是网格/stencil(第四、五章),后者是进程拓扑(第三章)——二者仅在降低处相遇。这是中心设计原理在通信一侧的实例。

> **例(lax 照实带过去).** 设复合算符 $g\circ f$ 真实要的通信,严格少于 $\sigma(g)\vee\sigma(f)$(比如 $f$ 已 gather 收齐的 mesh,$g$ 要的现成,不必再要)。降低不会替你发现这种"可以更省"——它忠实地按你声明的 $\sigma$ 解析,$\sigma(g\circ f)\le\sigma(g)\vee\sigma(f)$ 这条 lax 不等式被原样带到调度上:你声明多少,它备多少。这正是第四章 §4.3 那句"全书唯一一处 lax 记账"的下游:lax 在算符那一侧定下(合起来绝不要更多,但可能更少),降低这一侧只忠实搬运,不偷偷优化、也不偷偷加码。多备安全(数据总归齐),少备就错——所以降低宁可照着那个偏安全的上界来。

那个调度是**有序**的(`CommunicationSchedule` 是一串带序号的 `CommunicationScheduleStep`),这点小事其实要紧:通信动作按确定的次序排、不重排,运行时就能可复现地一步步执行、可追踪地报告每步状态(pending/executed/skipped)。配合 §7.1 那道能力闸——带 gather 的调度落到不支持 gather 的后端就构造不出——降低这一侧既保证了"该备的通信都解析成了确定有序的动作",又保证了"后端真备得起这些动作"。`FakeCommunicationExecutor` 还能在契约层"假执行"一遍这串调度、留下一份 `CommunicationTrace`,供测试核对每步是否如期执行——这就是当前 fake 后端怎么在没有真 collective 的情况下,把第七章这三条律都测到的。

把 §7.4 收到第一章那条中心设计原理上:物理声明 $\sigma$(要哪类通信),布局供给拓扑(谁与谁相邻、每片多大),而降低——且唯有降低——把这两条独立的线解析相接。$\sigma$ 从不打听进程拓扑(它只知 stencil 跨度、矩要沿哪根轴取),$\Lambda$ 从不打听 stencil(它只知怎么切、谁邻谁);两者直到降低这一刻才相遇,被解析成一条 halo 变相邻进程交换、一条 reduction 变 all-reduce、一条 gather 变 gather 的具体调度。这与 §7.3 在值那一侧说的是同一件事:算符不知布局、布局不知算符,它们只在降低处会合。通信这一侧的会合,产出调度;值那一侧的会合,产出布局无关。一个碰头处,两侧各结一果。

把那三类动作各对应的 collective 与代价再认一眼(接 §4.3 那张表):`halo_exchange` 解析成与相邻进程交换那几层边界——只跟邻居换、通信量随 halo 宽度走,便宜;`reduction` 解析成 all-reduce——所有持有该轴片段的进程都参与、把部分和汇成一个数,中等;`gather` 解析成把一整根轴拼到一处——通信量随轴长走,最贵。降低把支集里声明的每一条,按布局的进程拓扑解析成代价相称的那一个 collective;算符当初挑 $\sigma$ 挑得准(能用 halo 就别升 gather,§4.3),降低这一步就省得多。这也是为什么"声明在前、解析在后"值得:算符只管诚实声明要什么,把"用哪个 collective、跟谁通"留给降低按布局定——同一份 $\sigma$,在不同布局下解析成不同的 collective 拓扑,而算符一个字不改。

把这三条承诺并排看,会发现它们其实是同一件事在两侧各说一遍。值那一侧(§7.2、§7.3):指称 $[\![\mathsf{op}]\!]$ 经降低,既尊重加法与复合(可重组),又对换布局精确不变。通信那一侧(§7.4):支集 $\sigma$ 经降低,把并半格的结构原样带过去(先并再降 = 先降再并),连那条 lax 不等式也照实继承。二元组 $([\![\mathsf{op}]\!],\sigma)$ 的两半,在降低这一关各走各的、却都完好过关——指称那一半精确,支集那一半 lax,而这正是它们在第四章被定义时各自的性质。降低没有偷偷给算符添什么、也没漏掉什么:它只是把 $\mathbf{Phys}$ 里那个二元组,忠实地翻译到 $\mathbf{Exec}$。

还能把"两半各自过关"说得更利落:配方 $[\![\mathsf{op}]\!]$ 那一半,要的是**精确**——加法、复合都原样穿过(§7.2),换布局逐位不变(§7.3,至多差浮点末位);支集 $\sigma$ 那一半,要的是**lax**——并半格结构原样带过去(§7.4),连那条"合起来可能更省"的不等式也照实继承。一半精确、一半 lax,不是降低偷懒,而是因为这两半在第四章被定义时,性质本就如此:值是精确可重组的,通信账是偏安全的高估。降低没给算符添什么、也没漏什么,它只是分两路、各按各的律,把 $\mathbf{Phys}$ 里那个二元组忠实译到 $\mathbf{Exec}$。

三个承诺都还上了——拼装自由、布局无关、通信照带。合起来,它们说的是一句话:**降低保住了算符的全部**。配方过去了(精确、可重组),布局无关过去了(精确),通信过去了(按 lax 的并)。二元组 $([\![\mathsf{op}]\!],\sigma)$ 的两半,都完好抵达可执行的那一侧。脊椎的右半,到此立稳。剩下的,是去**驱动**它:让时间步把降好的 stage 接续起来(第八章),让运行时跑那个循环、并把进程汇报出来(第九章)。

回望整章:降低是脊椎左右两半唯一的碰头处,也是后端专属之物唯一的容身处。它拿过算符那个二元组,分两路处理——配方编成核(精确、可重组、布局无关),支集解析成通信调度(lax、按并半格、随布局)——再裹成一个可执行 stage。三条承诺合起来只说一句话:**降低保住了算符的全部,不多不少**。当前后端是 fake(契约层把这三条律都跑通、都测到),真 JAX 后端尚是桩,可文档先行——边界与定理已定义、已受测,落地是后话。脊椎到此左右合龙;剩下的是去驱动它:第八章让时间步把降好的 stage 接续起来(复合那一半),第九章让运行时跑那个循环、把进程汇报出来。
