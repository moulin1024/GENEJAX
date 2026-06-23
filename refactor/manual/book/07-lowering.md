# 第 7 章 · 降低

> 本章整合 User §7 与 Theory §7:朴素的话领路,定义与定理在该结晶处结晶。

前六章把脊椎的左半搭齐了:算符(第四章的二元组)、布局(第三章的 $\mathbf{Lay}$)、还有走出 $\mathbf{Phys}$ 的场求解(第六章)。这一章站到脊椎的右半——降低 $\Pi_\Lambda$,那个把物理意图与执行细节撮合到一起的唯一碰头处。它要守三条承诺:拼装自由、布局无关、通信照带(§7.2–7.4)。其中第二条是全书的中心定理——第一章那句"换布局物理不变",在这里被证成一条自然性。读这一章,等于看脊椎合龙。

## 7.1 降低做什么:把算符摊到布局上

第一章给过脊椎的样子:

```text
operator = StaticRhs(model)
layout   = RuntimeLayout(sharding)
lowered  = backend.lower(operator, layout, policies)
state    = stepper.apply(lowered, state)
```

前六章一直在搭前两行:算符(第四章,配方加支集)和布局(第三章,$\mathbf{Lay}$)。这一章站到第三行—— `backend.lower`。降低拿三样东西,造出可运行的代码:算符、布局、和一个策略(选哪个后端、它有什么能力);产出是一个可执行的 stage——一段核,给它摊开了的状态,它算出摊开了的右端项。

> **定义 7.1(降低).** 给定算符 $\mathsf{op}=([\![\mathsf{op}]\!],\sigma)$、布局 $\Lambda$、后端策略 $p$,$\Pi_\Lambda(\mathsf{op},p)=\texttt{ExecutableStage}$,由一段在 $\mathcal{S}_\Lambda$ 上实现 $[\![\mathsf{op}]\!]$ 的核,与一份在 $\Lambda$ 上实现 $\sigma$ 的通信调度组成。这正是第四章那个二元组的**两半**各自落地:指称变成核,支集变成通信调度。代码里是一条装配线:`lower_runtime_plan` + `lower_dynamic_state` + `lower_communication_plan` → `build_executable_stage`。

> **注(后端边界).** 这是后端专属之物(`BackendKind`、`BackendCapabilities`:JAX 编译、device mesh、partition spec)的**唯一**容身处(第一章、设计准则)。它之上,物理一无所知;它之下,有的也就只是这些。降低,就是物理意图与执行细节这两条线交汇的那一个点——全书反复说的那个"碰头处"。$\mathbf{Phys}$ 与 $\mathbf{Lay}$ 不携带其中任何一项。

> **注(当前实现).** 目前后端是 "fake":一个契约层的降低,把这条边界和它要守的三条律(§7.2–7.4)都跑通、都测到;真正的 JAX 后端还是个桩。按"文档先于代码"的立场,降低边界与其三条定理已定义、已在契约层受测,JAX 的落地是后话。

把降低的产物摊开看,它造出一组后端朝向的记录:`LoweredArray`(载荷、storage 模式、轴、全局/本地形状)、`LoweredState`(降好的分布与场)、`LoweredCommunicationAction`(一条 halo/reduction/gather 动作的声明)、`CommunicationSchedule`(一个 stage 的有序动作步)、`ExecutableStage`(那个可执行边界)。降低函数也一一对应:`lower_array_view`、`lower_dynamic_state`、`lower_runtime_plan`、`lower_communication_plan`、`schedule_communication_actions`。其中 `lower_communication_plan` 把抽象需求逐条映成动作:`HaloRequirement → halo_exchange`、`ReductionRequirement → reduction`、`GatherRequirement → gather`。

真正搬数据的那一层,藏在一个叫 `CommunicationAdapter` 的协议后面,它只声明四个方法:`exchange_halo`、`reduce`、`gather`、`broadcast`。不同后端实现这同一个协议:`FakeCommunicationAdapter` 只校验能力、返回元数据,不动数据(当前契约层用它);`LocalCommunicationAdapter` 用本地 numpy 真的搬;`JaxCommunicationAdapter` 是 JAX 载荷的原型。要紧的是:真实通信的新原型,只需实现这个适配器协议,而**不**去改运行时、状态、stage 或物理代码。这正是"碰头处"的边界纪律——把一切后端易变之物,关进这一个协议背后。

本章其余三节,是降低必须守住的三个承诺:拼装自由(§7.2)、布局无关(§7.3)、通信照带(§7.4)。正是这三条,让"一条运行路径"成为可能。

## 7.2 拼装自由:函子性与加性

第四章 §4.4 许过一个诺:降低会尊重那个加号。这里把诺还上,再添一个同样的——关于复合。**加性**:把静态、碰撞、感应各自降低再相加,和把整个和一次降低,是同一回事;道理朴素——把数组摊到布局上,和把数组加起来,可交换次序(摊开只是重排,而重排对加法透明)。**函子性**:一串接续的 stage 降下来,就是先做降好的 $f$、再做降好的 $g$。

> **定理 7.1 (Claim 7.1:拼装自由).** $\Pi_\Lambda$ 既加性又函子:$\Pi_\Lambda(f+g)=\Pi_\Lambda(f)+\Pi_\Lambda(g)$,$\Pi_\Lambda(0)=0$;$\Pi_\Lambda(g\circ f)=\Pi_\Lambda(g)\circ\Pi_\Lambda(f)$,$\Pi_\Lambda(\mathrm{id})=\mathrm{id}$。误差:精确(结构性)。守护:`test_backend_lowering`。

> **证明.** 在算符上,降低取共轭形 $\Pi_\Lambda(\,\cdot\,)=\mathrm{arrange}_\ell\circ(\,\cdot\,)_g\circ\mathrm{arrange}_\ell^{-1}$,$(\,\cdot\,)_g$ 为网格层离散算子,$\mathrm{arrange}_\ell$ 为线性同构(§3.1)。线性给出加性;共轭给出函子性($\mathrm{arrange}_\ell^{-1}\mathrm{arrange}_\ell=\mathrm{id}$ 相消)。全程精确:$\mathrm{arrange}_\ell$ 无损,此比较不跨 $\mathrm{sample}_g$(两边同一网格 $g$)。证毕。$\qquad\blacksquare$

回报就是"拼装自由"。既然 $+$ 和 $\circ$ 都安然穿过降低,你就可以随你方便地重组这些项与 stage:为诊断拆开看每项贡献,为融合并成一个大核,为剖析分别计时——而结果一字不差地相同,且这"相同"是**精确**的(说的是数组怎么相加、复合,而这是精确的)。正是这一条,让生产、剖析、内存共用同一条运行路径(Claim 9.2)。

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

> **注(脊椎).** 这是中心定理。降低 $\Pi_{(-)}:\mathbf{Phys}\to[\mathbf{Lay},\mathbf{Exec}]$ 对 $\mathbf{Lay}$ 自然;而自然性正是"不依赖选择"的范畴论名称。它是第一、五章坐标无关的上移一层——且**精确**,连截断阶都不差。物理是真的不知道、也真的不在乎自己跑在几张 GPU 上、你切了哪根轴。落到实处:你可以在一个进程上调试,而信任一千个进程上的答案;串行与并行逐比特相符(`test_sharding_*`)是它经验侧的面孔。

再说一句这条定理"精确"二字的分量,因为它和别处那些带 $O(h^k)$ 的等号不是一回事。布局无关是**精确**的(至多差浮点末位),而非收敛意义的近似——道理在 §3.1:重分片只经 $\mathrm{arrange}_\ell$(无损),不跨 $\mathrm{sample}_g$(有损)。这与第一章那个"自然 = 不依赖基的选择"的类比严丝合缝:正如 $V\cong V^{**}$ 不依赖你挑哪组基、是精确的典范同构,降好的算符也不依赖你切哪根轴、是精确地布局无关。于是"单机调试、千卡信任"不是工程上的乐观,是这条精确自然性的直接推论;`test_sharding_*` 拿单机与多片的结果逐位比对,正是它经验侧那张脸。

## 7.4 通信的携带:lax 相容

两个承诺还完了,都在**值**这一侧。第三个,关乎算符的**另一半**——支集 $\sigma$(第四章)。降低拿过 $\sigma$,把它变成这个布局下一份实际的通信调度:每条 halo 变成相邻进程间的交换,每条 reduction 变成 all-reduce,每条 gather 变成 gather。布局知道谁跟谁相邻(第三章),$\sigma$ 知道该送什么,降低把两边撮合到一起。

> **定义 7.2($\sigma$ 的降低).** $\Pi_\Lambda^{\sigma}:\text{CommPlans}\to\text{Schedules}_\Lambda$,把每条 halo/reduction/gather 需求按布局 $\Lambda$ 的进程拓扑(§3.4)解析为一次 collective。代码中即 `lower_communication_plan`。

> **定理 7.3 (Claim 7.3:lax 相容).** $\Pi_\Lambda^{\sigma}$ 是并半格同态:$\Pi_\Lambda^{\sigma}(p\vee q)=\Pi_\Lambda^{\sigma}(p)\vee\Pi_\Lambda^{\sigma}(q)$,$\Pi_\Lambda^{\sigma}(\bot)=\varnothing$。故复合算符的通信无论"先并再降"还是"先降再并"得同一调度,且 §4.3 的 lax 不等式被照实携带:$\Pi_\Lambda^{\sigma}(\sigma(g\circ f))\sqsubseteq\Pi_\Lambda^{\sigma}(\sigma(g))\vee\Pi_\Lambda^{\sigma}(\sigma(f))$。误差:降低本身精确;lax 自 §4.3 继承。守护:`test_kinetic_communication_contract`。

> **证明.** 解析逐需求进行,需求的并集映为已解析 collective 的并集(去重保留),$\bot$ 映为空调度,故为并半格同态。$\sqsubseteq$ 由 $\sigma(g\circ f)\le\sigma(g)\vee\sigma(f)$(§4.3)与单调性得。证毕。$\qquad\blacksquare$

> **注(算符 × 布局 = 和,通信侧).** 物理声明 $\sigma$,布局供给拓扑(谁与谁相邻),降低且唯有降低将二者解析相接。$\sigma$ 从不打听进程拓扑,$\Lambda$ 从不打听 stencil——前者是网格/stencil(第四、五章),后者是进程拓扑(第三章)——二者仅在降低处相遇。这是中心设计原理在通信一侧的实例。

把这三条承诺并排看,会发现它们其实是同一件事在两侧各说一遍。值那一侧(§7.2、§7.3):指称 $[\![\mathsf{op}]\!]$ 经降低,既尊重加法与复合(可重组),又对换布局精确不变。通信那一侧(§7.4):支集 $\sigma$ 经降低,把并半格的结构原样带过去(先并再降 = 先降再并),连那条 lax 不等式也照实继承。二元组 $([\![\mathsf{op}]\!],\sigma)$ 的两半,在降低这一关各走各的、却都完好过关——指称那一半精确,支集那一半 lax,而这正是它们在第四章被定义时各自的性质。降低没有偷偷给算符添什么、也没漏掉什么:它只是把 $\mathbf{Phys}$ 里那个二元组,忠实地翻译到 $\mathbf{Exec}$。

三个承诺都还上了——拼装自由、布局无关、通信照带。合起来,它们说的是一句话:**降低保住了算符的全部**。配方过去了(精确、可重组),布局无关过去了(精确),通信过去了(按 lax 的并)。二元组 $([\![\mathsf{op}]\!],\sigma)$ 的两半,都完好抵达可执行的那一侧。脊椎的右半,到此立稳。剩下的,是去**驱动**它:让时间步把降好的 stage 接续起来(第八章),让运行时跑那个循环、并把进程汇报出来(第九章)。
