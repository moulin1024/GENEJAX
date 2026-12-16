# 第 8 章 · 时间推进

> 本章整合 User §8 与 Theory §8:朴素的话领路,定义与定理在该结晶处结晶。

## 8.1 一步做什么

降好的算符(第七章)给了我们一件东西:对任意一个状态,算出它的右端项——也就是时间导数 $\partial f/\partial t$。一步,就是把这个导数往前积一个 $\mathrm{d}t$,把 $\text{state}_n$ 变成 $\text{state}_{n+1}$。最朴素的积分器是前向欧拉:$\text{state}_{n+1}=\text{state}_n+\mathrm{d}t\cdot\text{RHS}(\text{state}_n)$;可它只有一阶精度,这个程序用 Runge–Kutta(§8.2)换更高的精度。

那么一个"阶段"(stage)做什么?两件事接起来:先在某个中间状态上**建好这一阶段的输入**——这一步里就包含为那个状态解出场(第六章,Ohm 解出 $E_\parallel$);再**求出完整的右端项**——把第四章那三项拼成总和。

> **定义 8.1(阶段).** $\mathrm{stage}=\mathrm{eval}\circ\mathrm{build}$,其中 $\mathrm{build}$(`stage_input_builder`)在 $(t,y)$ 处装配阶段输入(含第六章场求解),$\mathrm{eval}$(`stage_evaluator`)按第四章加性拼出总 RHS。代码中 `build_stage_term` 将二者裹为 $\mathrm{term}(t,y,\text{args};\text{stage\_index})$。

> **注(纯性与线性缓冲区所有权).** 在语义上,每一步产出**新**状态(`state = step_result.state`),不存在可观测的别名共享。为了让全托卡马克五维分布装进 GPU 显存,低内存积分器(`BoundedRkRunner`、2N `FeLsrk54Runner` 以及可选 pinned-host 残差卸载)采用**线性/仿射所有权**:通过 JAX `donate_argnums` 将已消费输入缓冲区的所有权移交给下一步状态,并由 `run_steps` 以 `consumes_distribution=True` 禁止保留旧状态句柄。由于已消费缓冲区绝不被重复读取,第七章的函子性(§7.2)与自然性(§7.3)与严格不可变语义完全等价。

## 8.2 Runge–Kutta:阶段与仿射组合

RK 一句话:不像欧拉那样只求一次导数,而是在区间里几个精心选的点上各求一次,再用精心选的权重把它们组合起来,让误差抵消到更高阶。这套配方,就是一张 **Butcher 表**——不过是两列数:节点(在区间里哪儿采样)和权重(每个阶段算几分)。这两列数,就是 stepper 的全部身份——纯粹的数,没有一丝物理。

> **定义 8.2(RK 步).** 给定节点 $(c_i)$ 与权重 $(b_i)$,一步为
> $$k_i=A_\Lambda(y^{(i)}),\quad y^{(1)}=y_0,\quad y^{(i)}=y_0+c_i\,\mathrm{d}t\,k_{i-1}\ (i\ge 2),\qquad y_{n+1}=y_0+\sum_i b_i\,\mathrm{d}t\,k_i.$$
> 仿射代数 $(y,k,\text{coeff})\mapsto y+\text{coeff}\cdot k$ 由 `state_update` 独占并注入,使积分器对状态结构无知。经典 RK4:$(c_i)=(0,\tfrac12,\tfrac12,1)$,$(b_i)=(\tfrac16,\tfrac13,\tfrac13,\tfrac16)$。

march 起来:$k_1$ 是起点处的 RHS;$k_2$ 是中点处的 RHS,用 $k_1$ 走半步到达那中点;$k_3$ 还是中点处的 RHS,用 $k_2$ 走半步;$k_4$ 是终点处的 RHS,用 $k_3$ 走整步。这里每一个状态,都是一个仿射组合——$y_0$ 加上某个缩放过的导数。那个加号归谁管?归 `state_update`:积分器不知道状态是什么(分布+场+标量),它只知道"把这么多的这个导数加到这个状态上"。于是 Butcher 表是那些数,`state_update` 是状态代数,`term` 是物理——三块,干干净净。

> **注(仿射 ⇒ 与降低对易).** 一步中每个状态与每次累积,皆为状态与导数的仿射组合。降低是线性的(§7.2 加性),故与仿射组合对易:由降好的 $A_\Lambda$ 搭出的 $\Phi_{\mathrm{d}t}^\Lambda$,等于把 $\Phi_{\mathrm{d}t}$ 整体降低。于是 stepper **白白继承**降低的函子性(§7.2)与自然性(§7.3)——推进降好的各 stage,等于降低推进之结果。Butcher 数不带物理、不带布局,原样穿过。这是 stepper 落在脊椎之内、而非另立门户的根由。

## 8.3 解耦:stepper 与 term

最后一块:stepper 和算符,能干干净净地分开。看一步是怎么被调用的:`step(term, y0, t0, dt, args, state_update, tableau)`。stepper 把 `term` 当作一个**参数**收进来,它从不往 `term` 里看一眼——每个阶段,只是去**调用**它。算符那一侧递进来的是 `term`,stepper 那一侧递进来的是 `tableau`,两个彼此独立的注入。

> **定理 8.1 (Claim 8.1:stepper 与 term 解耦).** stepper 是对 `LoweredStageBundle` 协议(`backend/stage_bundle.py`)**参数式**定义的高阶映射:`RK4Integrator`、`FERK4Integrator`、`FeLsrk54Integrator`(`timestep/integrators.py`)不窥探后端或算符内部结构。故积分器(RK4 / FERK4 / FE-LSRK54)与算符正交——换格式不改算符,换算符不改积分器。误差:精确(结构性)。守护:`test_timestep_rk_stage_integration`、`test_integrators_and_observers` 与 `formal/Formal/TimeIntegration.lean`。

> **注(参数性,即"对 term 的函子").** stepper 对 term 内部的无知,就是参数性(一个对 term 一致的构造);这正是"对 term 的函子"的确切含义。而真正在操作上要紧的那种函子性——降低能穿过 stepper——已在 §8.2 由"仿射 ⇒ 与降低对易"给出。两者合起来:stepper 是设计中的"stepper"轴;添一个 stepper(一张表,或经另一个 step 实现的隐式格式)不触任何算符,添一个算符不触任何 stepper。

于是你可以只换一个,不动另一个:想换时间积分器,递一个不同的 stepper,算符代码一行不改;想换物理,递一个不同的 `term`,stepper 一行不改。这就是设计里那根"stepper"轴。

第八章到此收束。有了 stepper,降好的算符就能在时间里推进:$\text{state}_n\to\text{state}_{n+1}$,纯粹地,而且 stepper 白白继承了脊椎的那些保证(§8.2)。剩下的,是把这一步放进一个循环里跑起来,并且看着它跑——运行时和它的观察者,第九章。
