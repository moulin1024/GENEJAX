# 第 8 章 · 时间推进

> 本章整合 User §8 与 Theory §8:朴素的话领路,定义与定理在该结晶处结晶。

第七章把降好的算符交到我们手上:给一个状态,它算出时间导数。可一个导数还不是一次演化——你得拿它把状态往前推。这一章讲那个"推"。它的中心是一种**解耦**:时间积分器(stepper)和被它积分的物理(term),彼此完全不看对方一眼。结果是设计里又一根干净的变化轴——换积分器不动物理,换物理不动积分器。而且,因为每一步都是状态与导数的仿射组合,这根轴**白白继承**了第七章降低的那些保证:推进与降低对易。

## 8.1 一步做什么

降好的算符(第七章)给了我们一件东西:对任意一个状态,算出它的右端项——也就是时间导数 $\partial f/\partial t$。一步,就是把这个导数往前积一个 $\mathrm{d}t$,把 $\text{state}_n$ 变成 $\text{state}_{n+1}$。最朴素的积分器是前向欧拉:$\text{state}_{n+1}=\text{state}_n+\mathrm{d}t\cdot\text{RHS}(\text{state}_n)$;可它只有一阶精度,这个程序用 Runge–Kutta(§8.2)换更高的精度。

那么一个"阶段"(stage)做什么?两件事接起来:先在某个中间状态上**建好这一阶段的输入**——这一步里就包含为那个状态解出场(第六章,Ohm 解出 $E_\parallel$);再**求出完整的右端项**——把第四章那三项拼成总和。

> **定义 8.1(阶段).** $\mathrm{stage}=\mathrm{eval}\circ\mathrm{build}$,其中 $\mathrm{build}$(`stage_input_builder`)在 $(t,y)$ 处装配阶段输入(含第六章场求解),$\mathrm{eval}$(`stage_evaluator`)按第四章加性拼出总 RHS。代码中 `build_stage_term` 将二者裹为 $\mathrm{term}(t,y,\text{args};\text{stage\_index})$。

把"阶段 = build ∘ eval"再嚼一下,因为它把前几章串成了一步。`build` 那一半,在某个中间状态 $(t,y)$ 上装配输入——而"装配输入"里**就含**第六章那整个场求解:解 Ohm 得 $E_\parallel$、解准中性得 $\phi$。`eval` 那一半,拿装好的输入,按第四章的加性把静态、碰撞、感应拼成总 RHS。所以一个 RK 阶段不是"算一次导数"这么轻——它内部藏着一次完整的场求解。这也解释了为什么 stage 输入要由 `StageContext`(第二章)经 `build_kinetic_field_stage_inputs` 来造:每个 RK 阶段在不同的中间状态上,都要重走一遍"装配 → 解场 → 拼 RHS",而那些随阶段而变的料(如依赖状态的碰撞数组)由 overlay 注入。

> **注(纯性).** 每一步产出一个**新**状态;$\text{state}_n$ 自己一根毫毛都不动。代码里那句 `state = step_result.state`,是把名字重新绑到新状态上,不是在原地涂改它。这正是第七章函子性(§7.2)与自然性(§7.3)在推进一层的前提——一个会原地涂改状态的步进,会让"先分片再推进 = 先推进再分片"那句话失去意义。

代码里编排这件事的 `timestep.rk` 故意做得很薄——比 `timestep.stage` 还薄。它干的事一句话能说完:为每个 RK 阶段调一次用户给的 `stage_input_builder`,再调一次用户给的 `stage_evaluator`,从 `stage_outputs.full.total` 取出时间导数,交给数值层的 `ExplicitRungeKutta.step`,最后把 `StepResult(state, derivative, stage_diagnostics)` 还回来——每个 RK 阶段保留一份诊断。它**不**干的事更要紧:不建动理学输入、不解场、不知道状态布局、不挑分片、不降低后端、不发运行时事件。一句话,RK 编排只管"按什么节奏调这两个回调",别的全不沾——薄,正是它能与物理解耦的前提。

## 8.2 Runge–Kutta:阶段与仿射组合

RK 一句话:不像欧拉那样只求一次导数,而是在区间里几个精心选的点上各求一次,再用精心选的权重把它们组合起来,让误差抵消到更高阶。这套配方,就是一张 **Butcher 表**——不过是两列数:节点(在区间里哪儿采样)和权重(每个阶段算几分)。这两列数,就是 stepper 的全部身份——纯粹的数,没有一丝物理。

> **定义 8.2(RK 步).** 给定节点 $(c_i)$ 与权重 $(b_i)$,一步为
> $$k_i=A_\Lambda(y^{(i)}),\quad y^{(1)}=y_0,\quad y^{(i)}=y_0+c_i\,\mathrm{d}t\,k_{i-1}\ (i\ge 2),\qquad y_{n+1}=y_0+\sum_i b_i\,\mathrm{d}t\,k_i.$$
> 仿射代数 $(y,k,\text{coeff})\mapsto y+\text{coeff}\cdot k$ 由 `state_update` 独占并注入,使积分器对状态结构无知。经典 RK4:$(c_i)=(0,\tfrac12,\tfrac12,1)$,$(b_i)=(\tfrac16,\tfrac13,\tfrac13,\tfrac16)$。

march 起来:$k_1$ 是起点处的 RHS;$k_2$ 是中点处的 RHS,用 $k_1$ 走半步到达那中点;$k_3$ 还是中点处的 RHS,用 $k_2$ 走半步;$k_4$ 是终点处的 RHS,用 $k_3$ 走整步。这里每一个状态,都是一个仿射组合——$y_0$ 加上某个缩放过的导数。那个加号归谁管?归 `state_update`:积分器不知道状态是什么(分布+场+标量),它只知道"把这么多的这个导数加到这个状态上"。于是 Butcher 表是那些数,`state_update` 是状态代数,`term` 是物理——三块,干干净净。

这"三块干干净净"不只是代码洁癖,它直接对应数值上的三个独立旋钮。想要更高阶的时间精度?换一张更大的 Butcher 表(比如从 RK4 换到某个更高阶格式),`state_update` 和 `term` 一行不改。状态结构变了(比如多带一个标量)?改 `state_update` 那个仿射代数,Butcher 表和物理不动。物理换了项?改 `term`,另两块不动。三个旋钮各拧各的——这正是第一章"别把变化轴乘进一团"在时间推进这一层的样子:时间精度、状态代数、物理,是三根轴,不是一个纠缠的大模式。

> **注(仿射 ⇒ 与降低对易).** 一步中每个状态与每次累积,皆为状态与导数的仿射组合。降低是线性的(§7.2 加性),故与仿射组合对易:由降好的 $A_\Lambda$ 搭出的 $\Phi_{\mathrm{d}t}^\Lambda$,等于把 $\Phi_{\mathrm{d}t}$ 整体降低。于是 stepper **白白继承**降低的函子性(§7.2)与自然性(§7.3)——推进降好的各 stage,等于降低推进之结果。Butcher 数不带物理、不带布局,原样穿过。这是 stepper 落在脊椎之内、而非另立门户的根由。

把这件"白白继承"说得更直白:stepper 自己**没有**证过任何关于布局、关于降低的定理,它一条都不用证。它只做加法和缩放(仿射组合),而第七章已经证了降低尊重加法(§7.2 加性)、尊重换布局(§7.3 自然性)。于是"先把各 stage 降好再按 Butcher 表组合"和"先按表组合好再整体降低",必然给同一个结果——不是因为 stepper 多聪明,而是因为它做的全部事情(仿射组合)都落在降低已经守住的那些运算里。这就是为什么时间推进不需要自己的一套"分片版 stepper":它继承的,比它自己能挣的多。

## 8.3 解耦:stepper 与 term

最后一块:stepper 和算符,能干干净净地分开。看一步是怎么被调用的:`step(term, y0, t0, dt, args, state_update, tableau)`。stepper 把 `term` 当作一个**参数**收进来,它从不往 `term` 里看一眼——每个阶段,只是去**调用**它。算符那一侧递进来的是 `term`,stepper 那一侧递进来的是 `tableau`,两个彼此独立的注入。

> **定理 8.1 (Claim 8.1:stepper 与 term 解耦).** stepper 是一个高阶映射 $S$,对 term **参数式**地定义:$S(\mathrm{term},\text{tableau},\texttt{state\_update})=\Phi_{\mathrm{d}t}$,且 $S$ 不窥探 term 的任何内部结构。故 stepper 与 term 正交——换 tableau 不改 term,换 term 不改 tableau。误差:精确(结构性)。守护:`test_timestep_rk_contract`。

> **注(参数性,即"对 term 的函子").** stepper 对 term 内部的无知,就是参数性(一个对 term 一致的构造);这正是"对 term 的函子"的确切含义。而真正在操作上要紧的那种函子性——降低能穿过 stepper——已在 §8.2 由"仿射 ⇒ 与降低对易"给出。两者合起来:stepper 是设计中的"stepper"轴;添一个 stepper(一张表,或经另一个 step 实现的隐式格式)不触任何算符,添一个算符不触任何 stepper。

于是你可以只换一个,不动另一个:想换时间积分器,递一个不同的 stepper,算符代码一行不改;想换物理,递一个不同的 `term`,stepper 一行不改。这就是设计里那根"stepper"轴。

这条解耦在代码依赖上也钉死了。`timestep.rk` 只许 import 两样:数值积分层 `numerics.time_integration`,和 `timestep` 自己的记录与帮手。它**不许** import `kinetic`、`field_solver`、`runtime`、`backend`、`cli`——也就是说,多阶段时间积分,和动理学-场 stage 的具体实现,在 import 层面就隔开了。真实的 stage 求解器,将来由运行时层**传进来**(作为那两个回调),而 RK 编排永远不必依赖场求解器的内部。测试也照两层查:一个**假**求解器验证 RK 的调用顺序、阶段序号、导数抽取、诊断保留;一个冒烟测试拿默认的经典 RK4、配真实的动理学-场求解器、真 Ohm 适配器、真 GMG,在一个小环域上跑——且用一个常右端的夹具,好让末态能拿 `state + dt·derivative` 对得上,同时把四个 RK 阶段都走一遍。

第八章到此收束。有了 stepper,降好的算符就能在时间里推进:$\text{state}_n\to\text{state}_{n+1}$,纯粹地,而且 stepper 白白继承了脊椎的那些保证(§8.2)。剩下的,是把这一步放进一个循环里跑起来,并且看着它跑——运行时和它的观察者,第九章。
