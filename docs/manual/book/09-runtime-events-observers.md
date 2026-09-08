# 第 9 章 · 运行时 / 事件 / 观察者

> 本章整合 User §9 与 Theory §9:朴素的话领路,定义与定理在该结晶处结晶。

## 9.1 主循环

一次运行就是一个循环。从一个初始状态出发,把那一步(第八章)做 `num_steps` 遍;一路上,发出事件。这就是 `run_steps`:先发 `run_started`,然后每一步走一遍 `run_one_step`(发 `step_started`、做那一步、发 `step_finished`),最后发 `run_finished`。它交回最终状态、每一步的结果、以及完整的事件流。

这个循环,结构上就是一个 fold:状态被一路穿下去,每一步吃掉上一个状态、产出下一个(`state = step_result.state`,纯粹的重绑,第八章)。没有别的了。

> **定义 9.1(运行).** $\texttt{run\_steps}(\text{plan},y_0,N,\Phi_{\mathrm{d}t},\text{observers})$ 是对 $[0,N)$ 的 catamorphism(fold):载体为状态,代数为那一步 $\Phi_{\mathrm{d}t}$。

> **定理 9.1 (Claim 9.2:一条路径).** 折叠的载体递归对 observers 参数式——无论挂何种观察者,载体递归完全相同。生产、剖析、内存仅在观察者上不同,不在载体递归上不同。误差:精确(结构性)。守护:`test_runtime_hardening`。

生产、剖析、内存测量,不是三个不同的循环;它们是同一个 `run_steps`,挂上不同的观察者而已。一次剖析运行是 `run_steps` 加计时观察者,一次内存运行是加内存观察者,一次生产运行是加输出观察者——同一段代码,不同的看客。

> **注(Claim 9.3:入口解析目标 run path).** 那个薄薄的 workflow 入口(`RunRequest.from_paths`、`run_case`)从算例文件配出这同一个运行时,并挂上观察者与写出器。它把目标 run path 解析为同一组产物——case、mesh、state、runtime——产出 genejax 式输出。契约层由 `test_run_workflow` 守护;其数值审计以第十章的 GENEX 夹具里程碑为准,活 GeneJAX 比对只作迁移期回归。

## 9.2 事件流

循环跑着,就吐出一串事件:`run_started`,然后每步一对 `step_started`、`step_finished`,最后 `run_finished`。一个有序的列表——一份"发生了什么"的确定性记录。每个事件都小巧、对 JSON 友好:一个名字、一个步号、一份 payload(`RuntimeEvent`),直接序列化进 `events.json`。

> **定义 9.2(事件流).** 事件构成字母表上的自由 monoid $\mathrm{Event}^\ast$;一次运行发出词
> $$\texttt{run\_started}\cdot(\texttt{step\_started}\cdot\texttt{step\_finished})^{N}\cdot\texttt{run\_finished}.$$
> `ObserverSet.emit` 按序把每个字母广播给所有观察者。

> **注.** 自由 monoid 是该字母表上 monoid 中的初始对象:它不施加任何解释,只有次序与相接。这对一份事件记录恰到好处——运行只管产出一个词,而一切解释推迟到观察者(§9.3),即从它出发的那些同态。运行不预先消化,它只管发出。

## 9.3 观察者只读

观察者**消费**这串事件,它从不**驱动**它。一个观察者有两个方法:`emit(event)`(下一个事件来了)和 `close()`(完事了),它在每个事件经过时读一下。它把事件流**折叠**成一份摘要:`EventCounter` 折成计数,`EventRecorder` 折成整串事件本身。无论哪种,把两段事件背靠背地摘要,等于把两段的摘要合起来——这就是同态的性质。

> **定义 9.3(观察者).** 一个观察者是 monoid 同态 $\Phi:\mathrm{Event}^\ast\to M$,$\Phi(e_1 e_2)=\Phi(e_1)\star\Phi(e_2)$,$\Phi(\varepsilon)=$ 单位元。`EventCounter` 取 $M=(\mathbb{N}^{\text{names}},+)\times(\text{右胜 monoid})$,`EventRecorder` 取 $M=\mathrm{Event}^\ast$(恒等同态)。

> **定理 9.2 (Claim 9.1:观察者不回流).** 观察者是**从** $\mathrm{Event}^\ast$ 出去的同态;不存在从 $M$ 回到运行载体(状态)的映射。故观察者无从影响计算。误差:精确(结构性)。守护:`test_runtime_observers_contract`。

> **注(副作用边界).** 载体递归(状态,§8、§9.1)是纯的;$\Phi$ 可带副作用(写文件、累积计数、记时间戳),但处于终端——折叠的下游,绝不回流。这正是全书自纯性讨论以来所指的边界:计算纯,副作用囿于观察者同态。又因 $\Phi$ 永不回流,更换观察者只改"作用于同一个词的同态",不改词、不改载体,故生产/剖析/内存逐比特相同(重述 Claim 9.2);报告 `RuntimeReport` 即一个这样的 $\Phi$。

第九章到此收束。运行时是一个纯粹的循环,吐出一串确定性的事件流,被只读的观察者看着;那些报告和输出,都是观察者的产物。至此,整条管线立稳:case → model → state → 降好的算符 → stepper → 循环 → 事件 → 观察者。剩下的,是说清楚我们凭什么相信这一切是对的——第十章,以 GENEX 为生产审计对象的验证。
