# GeneJAX 手册

本目录包含两本**逐章同构**的手册,以及一份把它们绑定在一起的共享断言表。

## 一句话

> **把「什么是真的」和「它怎么被表示」分开描述;然后保证两者永不矛盾(除了截断误差)。**

这一句同时是 FCI(物理上不承诺坐标系)的思想,也是本代码软件设计(计算上不承诺执行表示)的思想。整套文档是这一句话的展开。

## 两本手册

- [`user/`](user/index.md) — **User Manual**。朴素自然语言,零数学黑话。讲怎么用、各部分算什么、操作序列、文件格式。
- [`theory/`](theory/index.md) — **Theory Manual**。范畴论骨架。讲三个范畴、函子、自然性、交换图,以及诚实的误差阶与 laxness。

两本手册章节号严格对应:User 第 N 章与 Theory 第 N 章描述**同一个边界**,只是处在两个抽象高度。

## 绑定机制:共享断言表

参见 [`claims.md`](claims.md)。

每条关于系统的断言有唯一编号(如 `Claim 7.2`),在三处出现且必须一致:

```
         Claim 7.2  「布局无关」
        /            |            \
   Theory §7.2    User §7.2     test_sharding_*
   (定理+交换图)  (朴素承诺)    (可执行证明)
```

"章节对应"不靠人工纪律,而靠这个编号机制:任一处改动都会暴露另两处。

## 文风

全书采用哥廷根式德式讲义的腔调:陈述句、冷静、精确,不作渲染与悬念。比喻仅在功能必需时出现,且即用即弃。

## 写作纪律

1. **每个对象用「住在哪 + 变成什么」引入**,绝不用「是一个持有……的类」。
2. **每个行为写成「这样做 = 那样做」**,并立刻指向检验它的那个测试。
3. **永远写出误差项**(「差一个截断误差」),不暗示等式精确。

黑话只允许出现在 Theory 手册,且 User 手册同节有对应的朴素表述。诚实点($O(h^k)$、laxness)在 Theory 是一等公民定理,在 User 退化成一句话——但同号同源。

## 显式标记(德式讲义体系)

正文以德式讲义的显式环境标记组织。德文原词(渊源)— 中文 — 英文:

| Definition | 定义 | Definition |
| Satz | 定理 | Theorem |
| Lemma | 引理 | Lemma |
| Korollar | 推论 | Corollary |
| Bemerkung | 注 | Remark |
| Beweis | 证明 | Proof |
| Beispiel | 例 | Example |
| Notation | 记号 | Notation |

约定:

- **Theory 手册**使用完整体系。**User 手册**仅用「定义」与「注」;其「定理」类比物是已编号的**承诺(Claim)**。
- 定理沿用 Claim 编号:`定理 2.1 (Claim 2.1)`。定义按章内序号独立编号:`定义 2.1`、`定义 2.2`。
- 正文用目标语言标签;德文原词仅此处列出。若需字面德文,统一替换标签即可。

## 章节总览

| 章 | 主题 | User | Theory |
|---|---|---|---|
| 1 | 总思想 | [link](user/01-the-idea.md) | [link](theory/01-the-idea.md) |
| 2 | 状态与模型 | [link](user/02-state-and-model.md) | [link](theory/02-state-and-model.md) |
| 3 | 离散化与布局 | [link](user/03-discretization-and-layout.md) | [link](theory/03-discretization-and-layout.md) |
| 4 | 算符 | [link](user/04-operators.md) | [link](theory/04-operators.md) |
| 5 | FCI 几何 | [link](user/05-fci-geometry.md) | [link](theory/05-fci-geometry.md) |
| 6 | 场求解 | [link](user/06-field-solve.md) | [link](theory/06-field-solve.md) |
| 7 | 降低 | [link](user/07-lowering.md) | [link](theory/07-lowering.md) |
| 8 | 时间推进 | [link](user/08-time-stepping.md) | [link](theory/08-time-stepping.md) |
| 9 | 运行时 / 事件 / 观察者 | [link](user/09-runtime-events-observers.md) | [link](theory/09-runtime-events-observers.md) |
| 10 | 验证 | [link](user/10-validation.md) | [link](theory/10-validation.md) |

## 状态

骨架阶段。各章为结构占位,Claim 表为草稿编号。逐章填充内容,User 与 Theory 同步推进。
