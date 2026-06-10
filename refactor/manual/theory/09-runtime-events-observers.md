# 第 9 章 · 运行时 / 事件 / 观察者:catamorphism 与 monoid 同态

> 镜像:[User §9](../user/09-runtime-events-observers.md)

## 9.1 主循环

一次运行是对步数的一个 catamorphism(fold):载体为状态,代数为那一步 $\Phi_{\mathrm{d}t}$(第八章)。状态被一路重绑穿下(第八章纯性)。

> **定义 9.1(运行).** $\texttt{run\_steps}(\text{plan},y_0,N,\Phi_{\mathrm{d}t},\text{observers})$ 是 $[0,N)$ 上以 $\Phi_{\mathrm{d}t}$ 为代数、状态为载体的折叠,返回 $(y_N,\ \text{各步结果},\ \text{事件词})$。每步发 `step_started`/`step_finished`,首尾发 `run_started`/`run_finished`。

> **定理 9.1 (Claim 9.2:一条路径).** 折叠的载体递归对 observers 参数式——无论挂何种观察者,载体递归完全相同。生产、剖析、内存仅在观察者上不同,不在载体递归上不同。误差:精确(结构性)。守护:`test_runtime_execution`。

> **注(Claim 9.3:workflow 入口解析 legacy run path).** 薄入口(`RunRequest`、`run_case`)是把 legacy run path 解析为同一组产物——case、mesh、state、runtime——的配置层,其默认值与 legacy genejax run path 对齐,并产出 genejax 式输出。契约层由 `test_run_workflow` 守护;其数值审计以第十章的 GENEX fixture milestone 为准,活 GeneJAX 比对只作迁移期回归。

## 9.2 事件流

> **定义 9.2(事件流).** 事件构成字母表上的自由 monoid $\mathrm{Event}^\ast$;一次运行发出词
> $$\texttt{run\_started}\cdot(\texttt{step\_started}\cdot\texttt{step\_finished})^{N}\cdot\texttt{run\_finished}.$$
> `ObserverSet.emit` 按序把每个字母广播给所有观察者。$\mathrm{RuntimeEvent}(\text{name},\text{step},\text{payload})$,JSON 可序列化。

> **注.** 自由 monoid 是该字母表上 monoid 中的初始对象:它不施加任何解释,只有次序与相接。故运行是一个词的纯产出者,一切解释推迟到观察者(§9.3)——即从它出发的那些同态。

## 9.3 观察者只读

> **定义 9.3(观察者).** 一个观察者是 monoid 同态 $\Phi:\mathrm{Event}^\ast\to M$,$\Phi(e_1 e_2)=\Phi(e_1)\star\Phi(e_2)$,$\Phi(\varepsilon)=$ 单位元。`EventCounter` 取 $M=(\mathbb{N}^{\text{names}},+)\times(\text{右胜 monoid})$(逐名计数 + 末步/末时);`EventRecorder` 取 $M=\mathrm{Event}^\ast$(恒等同态)。`ObserverSet` 为观察者之元组,广播之。

> **定理 9.2 (Claim 9.1:观察者不回流).** 观察者是**从** $\mathrm{Event}^\ast$ 出去的同态;不存在从 $M$ 回到运行载体(状态)的映射。故观察者无从影响计算。误差:精确(结构性)。守护:`test_runtime_observers_contract`。

> **注(副作用边界).** 载体递归(状态,§8、§9.1)是纯的;$\Phi$ 可带副作用(I/O、累积),但处于终端——折叠的下游,绝不回流。这正是全书自纯性讨论以来所指的边界:计算纯,副作用囿于观察者同态。

> **注(一条路径,重述).** 因 $\Phi$ 永不回流,更换观察者集合,只改"作用于同一个词的同态",不改词、不改载体。故生产/剖析/内存逐比特相同(Claim 9.2);报告 `RuntimeReport` 即一个这样的 $\Phi$(`EventSummary` 同态)。

运行时由此是:一个纯折叠,发出自由 monoid 之词,被同态式的观察者读取。全条管线至此立稳——case → model → state → 降好的算符 → stepper → 循环 → 事件 → 观察者。第十章确立它相对 GENEX oracle 的正确性。
