# GeneJAX:一份带证明的手册

> English: [index.en.md](index.en.md)

## 一句话

> 把"什么是真的"和"它怎么被表示"分开描述;然后保证这两者永不矛盾,除了一个截断误差。

这一句同时是 FCI(物理上不承诺坐标系)的思想,也是本代码软件设计(计算上不承诺执行表示)的思想。整本书是这一句的展开。

## 这本书怎么写

它整合了原先并行的两本手册——朴素的 User 手册与范畴论的 Theory 手册——成为一本。**朴素的话领你走到每个定义、每条定理跟前;定义与定理则把刚领会的东西结晶成能受力的形状。** 两者交替,缺一不可:只有散文会失之含糊,只有公式会失之冰冷。

两条贯穿全书的约定:

- 凡写"这么做和那么做结果一样"处,背后都有一个测试守着;这些断言连同测试编号,记在[断言表](claims.md)里。
- 凡写"只差一个截断误差"处,那误差的阶与来历都被交代,且只在跨越采样($\mathrm{sample}_g$)处出现,只经重排($\mathrm{arrange}_\ell$)处则精确。

## 脊椎

```text
        π_Λ = arrange_ℓ ∘ sample_g            Π_Λ : Phys → Exec
连续真值 ───────────────────────▶ 离散表示 ─────────────────▶ 可执行
  Phys          (有损/无损)         Lay/Exec      (函子·自然)
```

物理算符与执行布局两条线,只在**降低**处相遇;自然性令物理对布局精确无关。两层坐标无关——物理的 FCI 与计算的降低——是同一个自然性用了两次。

## 目录

1. [总思想](01-the-idea.md) — 三个范畴 $\mathbf{Phys}/\mathbf{Exec}/\mathbf{Lay}$,脊椎 $\Pi_\Lambda$
2. [状态与模型](02-state-and-model.md) — 对象 vs 点;$\mathcal{V}_{\text{dist}}$ 的张量积
3. [离散化与布局](03-discretization-and-layout.md) — $\pi_\Lambda=\mathrm{arrange}_\ell\circ\mathrm{sample}_g$;群胚 $\mathbf{Lay}$
4. [算符](04-operators.md) — $\mathsf{op}=([\![\mathsf{op}]\!],\sigma)$;并半格
5. [FCI 几何](05-fci-geometry.md) — $b\cdot\nabla$ 是场线流拉回的生成元
6. [场求解](06-field-solve.md) — 不动点 $Au=b$;$M$/$\Gamma$ 适配器;HYPRE BoomerAMG(单层网格)
7. [降低](07-lowering.md) — **中心定理**:函子性 · 自然性 · lax 携带
8. [时间推进](08-time-stepping.md) — 仿射组合;stepper 对 term 参数式
9. [运行时 / 事件 / 观察者](09-runtime-events-observers.md) — catamorphism;observer = monoid 同态
10. [验证](10-validation.md) — 回归 vs 收敛;断言-测试对应,全书闭合

附:[断言表](claims.md) — 每条 `Claim N.k` 的定理 / 承诺 / 测试三方对应。
