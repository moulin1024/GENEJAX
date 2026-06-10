# 第 8 章 · 时间推进:对 term 的函子

> 镜像:[User §8](../user/08-time-stepping.md)

## 8.1 一步做什么

降好的算符 $\Pi_\Lambda(\mathcal{L})$ 给出 $\mathcal{S}_\Lambda$ 上的离散向量场 $A_\Lambda:\mathcal{S}_\Lambda\to\mathcal{S}_\Lambda$,即右端项。一步,是由 $A_\Lambda$ 经积分器搭出的时间离散流:

$$
\text{state}_{n+1}=\Phi_{\mathrm{d}t}(\text{state}_n).
$$

一个阶段(stage)在某中间状态处求 $A_\Lambda$,本身是两步之复合:

> **定义 8.1(阶段).** $\mathrm{stage}=\mathrm{eval}\circ\mathrm{build}$,其中 $\mathrm{build}$(`stage_input_builder`)在 $(t,y)$ 处装配阶段输入——含第六章的场求解,解出 $E_\parallel$;$\mathrm{eval}$(`stage_evaluator`)按第四章加性拼出总 RHS。代码中 `build_stage_term` 将二者裹为 $\mathrm{term}(t,y,\text{args};\text{stage\_index})$。

> **注(纯性).** $\Phi_{\mathrm{d}t}$ 是纯映射 $\mathcal{S}_\Lambda\to\mathcal{S}_\Lambda$:状态被重绑,而非原地改写(`state = step_result.state`)。此纯性正是 §7.2 函子性与 §7.3 自然性在推进一层的前提——一个会改写状态的步进,将使"先分片再推进 = 先推进再分片"失去意义。

§8.2 给出 $\Phi_{\mathrm{d}t}$ 由各 stage 的仿射组合,§8.3 证明 stepper 与 term 的解耦(Claim 8.1)。

## 8.2 Runge–Kutta:阶段与仿射组合

RK 步由一张 Butcher 表确定,其全部内容是两列纯数——既无物理,也无布局。

> **定义 8.2(RK 步).** 给定节点 $(c_i)$ 与权重 $(b_i)$,一步为
> $$k_i=A_\Lambda(y^{(i)}),\quad y^{(1)}=y_0,\quad y^{(i)}=y_0+c_i\,\mathrm{d}t\,k_{i-1}\ (i\ge 2),\qquad y_{n+1}=y_0+\sum_i b_i\,\mathrm{d}t\,k_i.$$
> 仿射代数 $(y,k,\text{coeff})\mapsto y+\text{coeff}\cdot k$ 由 `state_update` 独占并注入,使积分器对状态的结构无知。经典 RK4:$(c_i)=(0,\tfrac12,\tfrac12,1)$,$(b_i)=(\tfrac16,\tfrac13,\tfrac13,\tfrac16)$。

> **注(仿射 ⇒ 与降低对易).** 一步中每个状态与每次累积,皆为状态与导数的仿射组合。降低是线性的(§7.2 加性),故与仿射组合对易:由降好的 $A_\Lambda$ 搭出的 $\Phi_{\mathrm{d}t}^\Lambda$,等于把 $\Phi_{\mathrm{d}t}$ 整体降低。于是 stepper **白白继承**降低的函子性(§7.2)与自然性(§7.3)——推进降好的各 stage,等于降低推进之结果。Butcher 数 $(b_i,c_i)$ 不带物理、不带布局,原样穿过。这是 stepper 落在脊椎之内、而非另立门户的根由。

## 8.3 解耦:stepper 作为对 term 的函子

> **定理 8.1 (Claim 8.1:stepper 与 term 解耦).** stepper 是一个高阶映射 $S$,对 term **参数式**地定义:$S(\mathrm{term},\text{tableau},\texttt{state\_update})=\Phi_{\mathrm{d}t}$,且 $S$ 不窥探 term 的任何内部结构。故 stepper 与 term 正交——换 tableau 不改 term,换 term 不改 tableau。误差:精确(结构性)。守护:`test_timestep_rk_contract`。

> **注(参数性,即"对 term 的函子").** stepper 对 term 内部的无知,就是参数性(一个对 term 一致的构造);这正是本章标题"对 term 的函子"的确切含义。而真正在操作上要紧的那种函子性——降低能穿过 stepper——已在 §8.2 由"仿射 ⇒ 与降低对易"给出。两者合起来:stepper 是设计中的"stepper"轴;添一个 stepper(一张表,或经另一个 step 实现的隐式格式)不触任何算符,添一个算符不触任何 stepper。

`step(term, y0, …, state_update, tableau)` 的签名直证此解耦:term 与 tableau 是两个彼此独立的注入,stepper 仅在各阶段调用 term,从不检视它。算符侧递入 term(`stage_input_builder` + `stage_evaluator`),stepper 侧递入 tableau;二者仅经调用约定相接。

第八章至此收束。有了 stepper,$\Phi_{\mathrm{d}t}$ 纯粹地推进降好的算符(§8.1),并继承脊椎(§8.2)。第九章把 $\Phi_{\mathrm{d}t}$ 置于循环(运行)之中,并附以观察者(事件流)。
