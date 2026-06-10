# 第 7 章 · 降低:函子 $\Pi_\Lambda$

> 镜像:[User §7](../user/07-lowering.md)

## 7.1 降低做什么:把算符摊到布局上

第一章(定义 1.4)把降低记为函子 $\Pi_\Lambda:\mathbf{Phys}\to\mathbf{Exec}$,$\Pi_\Lambda([\![\mathsf{op}]\!])=\mathrm{lower}(\mathsf{op},\Lambda,p)$。本节给出它在态射上的作用,并铺开本章的三条定理。

对象一侧,$\Pi_\Lambda$ 把 $\mathcal{S}$ 送成带布局的数组空间 $\mathcal{S}_\Lambda$,即 $\pi_\Lambda$(第三章)。态射一侧,它消费第四章那个二元组 $\mathsf{op}=([\![\mathsf{op}]\!],\sigma)$ 的**两半**:指称 $[\![\mathsf{op}]\!]$ 变成 $\mathcal{S}_\Lambda$ 上的一段核,支集 $\sigma$ 变成 $\Lambda$ 上的一份通信调度。

> **定义 7.1(降低).** 给定算符 $\mathsf{op}=([\![\mathsf{op}]\!],\sigma)$、布局 $\Lambda$、后端策略 $p$,
> $$\Pi_\Lambda(\mathsf{op},p)=\texttt{ExecutableStage},$$
> 由一段在 $\mathcal{S}_\Lambda$ 上实现 $[\![\mathsf{op}]\!]$ 的核,与一份在 $\Lambda$ 上实现 $\sigma$ 的通信调度组成。代码中即 `lower_runtime_plan`、`lower_dynamic_state`(给出 $\pi_\Lambda$ 像,带全局/本地形状的 `LoweredState`)、`lower_communication_plan`、`build_executable_stage`。

> **注(后端边界).** 这是后端专属数据(`BackendKind`、`BackendCapabilities`:JAX 编译、device mesh、partition spec)的唯一容身处(第一章、设计准则)。$\mathbf{Phys}$ 与 $\mathbf{Lay}$ 不携带其中任何一项。

> **注(实现切片).** 当前后端为 "fake":一个契约层的降低,跑通并测到本章 §7.2–7.4 三条律;JAX 后端尚为桩。按"文档先于代码"的立场,降低边界与其三条定理已定义、已在契约层受测,JAX 的实现属后续。

往下三节给出降低必须满足的三条定理:§7.2 函子性与加性(Claim 7.1);§7.3 自然性(Claim 7.2,脊椎中心);§7.4 与支集并半格的相容(Claim 7.3)。三者合起来,正是"一条运行路径"得以服务生产、剖析、内存的全部依据。

## 7.2 拼装自由:函子性与加性

第 4.4 节中,RHS 贡献在 $+$ 下成交换幺半群,stage 在 $\circ$ 下复合。本节证明降低对两者皆相容。

> **定理 7.1 (Claim 7.1:拼装自由).** $\Pi_\Lambda$ 既加性又函子:
> $$\Pi_\Lambda(f+g)=\Pi_\Lambda(f)+\Pi_\Lambda(g),\quad \Pi_\Lambda(0)=0;$$
> $$\Pi_\Lambda(g\circ f)=\Pi_\Lambda(g)\circ\Pi_\Lambda(f),\quad \Pi_\Lambda(\mathrm{id})=\mathrm{id}.$$
> 误差:精确(结构性)。守护:`test_backend_lowering`。

> **证明.** 在算符上,降低取共轭形 $\Pi_\Lambda(\,\cdot\,)=\mathrm{arrange}_\ell\circ(\,\cdot\,)_g\circ\mathrm{arrange}_\ell^{-1}$,其中 $(\,\cdot\,)_g$ 是网格层的离散算子,$\mathrm{arrange}_\ell$ 是线性同构(§3.1)。$\mathrm{arrange}_\ell$ 的线性给出加性;共轭给出函子性——$\mathrm{arrange}_\ell^{-1}\mathrm{arrange}_\ell=\mathrm{id}$ 在复合中相消,$(g\circ f)_g=g_g\circ f_g$ 随之过渡。全程精确:$\mathrm{arrange}_\ell$ 无损(§3.1),且此比较不跨越有损的 $\mathrm{sample}_g$(两边同一网格 $g$)。证毕。$\qquad\blacksquare$

> **注(拼装自由).** 加性与函子性合起来,意味着各加项与各 stage 可任意重组而降低结果不变。诊断(拆开各项看贡献)、融合(并成一个核)、剖析(分别计时),都是这种重组;故同一条代码路径即可服务三者(Claim 9.2)。值的一侧由精确的 $+$ 重组(本节),通信的一侧由并半格的 $\vee$ 重组(§4.3,lax,详见 §7.4)。两侧分别守恒,降低同时尊重。

## 7.3 布局无关:自然性

这是全书的中心定理:脊椎的右半,与第一章承诺的会合处。

> **定理 7.2 (Claim 7.2:布局无关 / 自然性).** 对 $\mathbf{Lay}$ 中每个重分片 $\rho:\Lambda\to\Lambda'$,
> $$R_\rho\circ\Pi_\Lambda(\mathsf{op})=\Pi_{\Lambda'}(\mathsf{op})\circ R_\rho.$$
> 即 $\Pi_{(-)}(\mathsf{op})$ 是布局函子上的一个自然变换——降低对 $\mathbf{Lay}$ 自然。误差:精确算术下精确;两边只差 $O(\varepsilon_{\text{machine}})$,来自非结合的浮点归约。

$$
\begin{array}{ccc}
\mathcal{S}_\Lambda & \xrightarrow{\ \Pi_\Lambda(\mathsf{op})\ } & \mathcal{S}_\Lambda\\[2pt]
{\scriptstyle R_\rho}\big\downarrow & & \big\downarrow{\scriptstyle R_\rho}\\[2pt]
\mathcal{S}_{\Lambda'} & \xrightarrow{\ \Pi_{\Lambda'}(\mathsf{op})\ } & \mathcal{S}_{\Lambda'}
\end{array}
$$

> **证明.** 由 §3.2 群胚,$R_\rho=\mathrm{arrange}_{\ell'}\circ\mathrm{arrange}_\ell^{-1}$;由 §7.2,$\Pi_\Lambda(\mathsf{op})=\mathrm{arrange}_\ell\circ A_g\circ\mathrm{arrange}_\ell^{-1}$,$A_g$ 为网格层算子。则
> $$R_\rho\circ\Pi_\Lambda(\mathsf{op})=\mathrm{arrange}_{\ell'}\,\mathrm{arrange}_\ell^{-1}\,\mathrm{arrange}_\ell\,A_g\,\mathrm{arrange}_\ell^{-1}=\mathrm{arrange}_{\ell'}\,A_g\,\mathrm{arrange}_\ell^{-1},$$
> $$\Pi_{\Lambda'}(\mathsf{op})\circ R_\rho=\mathrm{arrange}_{\ell'}\,A_g\,\mathrm{arrange}_{\ell'}^{-1}\,\mathrm{arrange}_{\ell'}\,\mathrm{arrange}_\ell^{-1}=\mathrm{arrange}_{\ell'}\,A_g\,\mathrm{arrange}_\ell^{-1}.$$
> 二者相等。两边出现同一个 $A_g$(同一网格 $g$),故 $\mathrm{sample}_g$ 的截断为两边共有,不进入此等式。证毕。$\qquad\blacksquare$

> **注(为何精确,而非 $O(h^k)$).** 此方块整个活在 $\mathrm{arrange}$(无损,§3.1)之内,且固定 $g$。两边相对连续演化各带同一个 $O(h^k)$,在比较中相消。残余的差为 $O(\varepsilon_{\text{machine}})$:collective(halo 归约、gather)重排了浮点加法,而加法非结合。这比 $+O(h^k)$ 强——物理对布局的无关性是精确的,连截断阶都不差。

> **注(脊椎).** 这是中心定理。降低 $\Pi_{(-)}:\mathbf{Phys}\to[\mathbf{Lay},\mathbf{Exec}]$ 对 $\mathbf{Lay}$ 自然;而自然性正是"不依赖选择"的范畴论名称。它是第一、五章坐标无关的上移一层——且精确,非近似。单进程(Claim 3.1)与任意多进程布局,算的是同一套物理;串行与并行逐比特相符(`test_sharding_*`)是其经验侧的面孔。

## 7.4 通信的携带:lax 相容

§7.2–7.3 处理算符的值一侧($[\![\mathsf{op}]\!]$)。本节处理另一半——支集 $\sigma$。回想 §4.3:$\sigma\in(\text{CommPlans},\vee,\bot)$ 是一个并半格,且对复合 lax(Claim 4.2)。

$\sigma$ 的降低,把每条通信需求对 $\Lambda$ 解析为一个具体 collective:

> **定义 7.2($\sigma$ 的降低).** $\Pi_\Lambda^{\sigma}:\text{CommPlans}\to\text{Schedules}_\Lambda$,把每条 halo/reduction/gather 需求按布局 $\Lambda$ 的进程拓扑(§3.4)解析为一次 halo 交换 / all-reduce / gather。代码中即 `lower_communication_plan`。

> **定理 7.3 (Claim 7.3:lax 相容).** $\Pi_\Lambda^{\sigma}$ 是并半格同态:
> $$\Pi_\Lambda^{\sigma}(p\vee q)=\Pi_\Lambda^{\sigma}(p)\vee\Pi_\Lambda^{\sigma}(q),\qquad \Pi_\Lambda^{\sigma}(\bot)=\varnothing.$$
> 从而复合算符的通信,无论"先并再降"还是"先降再并",得同一调度;且 §4.3 的 lax 不等式被照实携带:
> $$\Pi_\Lambda^{\sigma}\big(\sigma(g\circ f)\big)\ \sqsubseteq\ \Pi_\Lambda^{\sigma}(\sigma(g))\vee\Pi_\Lambda^{\sigma}(\sigma(f)).$$
> 误差:降低本身精确;lax 自 §4.3 继承。守护:`test_kinetic_communication_contract`。

> **证明.** 解析逐需求进行,需求的并集映为已解析 collective 的并集(去重保留),$\bot$ 映为空调度,故 $\Pi_\Lambda^{\sigma}$ 为并半格同态。$\sqsubseteq$ 由 $\sigma(g\circ f)\le\sigma(g)\vee\sigma(f)$(§4.3)与 $\Pi_\Lambda^{\sigma}$ 的单调性得。证毕。$\qquad\blacksquare$

> **注(算符 × 布局 = 和,通信侧).** 物理声明 $\sigma$;布局 $\Lambda$ 供给拓扑(谁与谁相邻,§3.4);降低,且唯有降低,将二者解析相接。$\sigma$ 从不获知进程拓扑,$\Lambda$ 从不获知 stencil——前者是网格/stencil(第四、五章),后者是进程拓扑(第三章)——二者仅在降低处相遇。这是中心设计原理在通信一侧的实例。

> **注(脊椎完整).** 定理 7.1–7.3 合起来:$\Pi_\Lambda$ 精确保持值结构($+,\circ$),精确保持布局无关性(自然性),并以并半格同态保持通信($\sigma$,lax)。二元组 $([\![\mathsf{op}]\!],\sigma)$ 两半完好越至 $\mathbf{Exec}$。脊椎右半至此完整。余下是驱动它:第八章以 stepper 接续降好的 stage,第九章以运行时跑循环并发事件。
