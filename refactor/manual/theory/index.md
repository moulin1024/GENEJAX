# Theory Manual

范畴论骨架。三个范畴、函子、自然性、交换图,以及诚实的误差阶与 laxness。

> 想要操作层面的"怎么用",读对应的 [User Manual](../user/index.md) 同号章节。两本逐章对应。

## 记号与约定

- $\mathcal{S}$ — 状态空间(分布函数 + 场)。
- $\mathbf{Phys}$ — 物理(指称)范畴;对象是状态空间,态射是算符 $[\![\mathsf{op}]\!]:\mathcal{S}\to\mathcal{S}$。
- $\mathbf{Exec}$ — 可执行范畴;对象是 layout 化数组空间 $\mathcal{S}_\Lambda$,态射是已降低的核。
- $\mathbf{Lay}$ — 布局范畴;对象是布局 $\Lambda$,态射是重分片 $\rho:\Lambda\to\Lambda'$。
- $\pi_\Lambda:\mathcal{S}\to\mathcal{S}_\Lambda$ — 离散化(采样)。
- $\Pi_\Lambda:\mathbf{Phys}\to\mathbf{Exec}$ — 降低函子(`backend.lower`)。
- $+O(h^k)$ — 一切跨越 $\pi_\Lambda$ 的等式都带的截断误差。**不可省略。**

诚实点($O(h^k)$、$\sigma$ 的 laxness、$\pi_\Lambda$ 无真伴随)是一等公民定理,不是脚注。

## 章节

1. [总思想:三个范畴与脊椎](01-the-idea.md)
2. [状态与模型:$\mathbf{Phys}$ 的对象](02-state-and-model.md)
3. [离散化与布局:$\pi_\Lambda$ 与 $\mathbf{Lay}$](03-discretization-and-layout.md)
4. [算符:$\mathbf{Phys}$ 的态射与支集 $\sigma$](04-operators.md)
5. [FCI 几何:拉回算符的离散表示](05-fci-geometry.md)
6. [场求解:作为不动点态射](06-field-solve.md)
7. [降低:函子 $\Pi_\Lambda$](07-lowering.md)
8. [时间推进:对 term 的函子](08-time-stepping.md)
9. [运行时 / 事件 / 观察者:catamorphism 与 monoid 同态](09-runtime-events-observers.md)
10. [验证:$O(h^k)$ 与断言-测试对应](10-validation.md)
