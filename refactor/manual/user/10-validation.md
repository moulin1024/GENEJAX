# 第 10 章 · 验证

> 镜像:[Theory §10](../theory/10-validation.md)

## 10.1 两种正确:回归与收敛

"它对吗?"这个问题,其实有两个意思,答案也不同。

**一,它复现了目标实现的离散输出吗?(回归/审计)** GENEX 和当前 Python GeneJAX 都算的是一套特定的离散格式——同一张 FCI 网格、同样的 stencil。refactor 算的是同一套格式。所以同格式比较时,差异应当来自舍入、归约次序和实现细节,而不是 $O(h^k)$ 截断误差。当前 Python GeneJAX 用来守住迁移期的一步内部回归;真正的生产审计对象是 GENEX 输出夹具。`test_run_workflow` 既有活 GeneJAX 的一步切片,也有十步 GENEX checkpoint/`em_fields` 里程碑。

**二,这套离散格式逼近真实物理吗?(收敛)** refactor 和老代码都只是离散化;两者都跟真实的连续解差一个截断误差 $O(h^k)$(第三章的 $\mathrm{sample}_g$、第五章的 FCI stencil)。要查这个,你得有一道**知道真answer**的题——一个人造解(MMS):挑一个解析的场,代进算子,看它需要什么源,然后解出来、查你是不是把那个解析场又找回来了,并盯着误差随网格加密以 $h^k$ 缩小。`test_gmg_field_solver_mms`(环域 MMS)对场求解就是这么做的。

这两件事不同,绝不能混:

- 对同格式参照:目标是舍入级;当前生产 milestone 对 GENEX 十步输出使用已声明的 fixture 误差预算。
- 对真解(MMS):$O(h^k)$。

全书从第一章起记的那个 $+O(h^k)$ 账,说的是**第二**件——离散格式与真值之间的那道缝。**第一**件,回归,说的是忠实复现一套固定的格式,那里唯一的缝只是舍入。

> **承诺(Claim 10.1,回归/审计)**:refactor 复现目标离散格式,故选定输出与 GENEX fixture 或迁移期 GeneJAX 参照落入声明的同格式误差预算($O(\varepsilon_{\text{machine}})$ 量级目标,非 $O(h^k)$)。守护:`test_run_workflow`。

> **承诺(Claim 10.2,收敛)**:该离散格式以 $O(h^k)$ 收敛到真解。守护:`test_gmg_field_solver_mms` / MMS。

## 10.2 oracle 策略:GENEX 是生产审计对象

GENEX 输出夹具是生产审计 oracle。当前 Python GeneJAX **只**被当作迁移期回归参照,而**绝不**被当作 refactor 去 import 的依赖(第一章、README 的导入规则)。

比对怎么发生?生产审计经**文件**(签入的 GENEX checkpoint、em_fields 这些 NetCDF);迁移回归可以在测试里**跑活的 current GeneJAX**、再比数组——`test_run_workflow` 正是只在测试内部 import `genejax`,而 `src` 包从不 import 它。

这条边界为什么要紧?如果 refactor 去 import 了老代码,"复现老代码"就成了循环论证,这次重写也就不再是独立的了。把 GENEX 搁在文件夹具背后,把 current GeneJAX 只放在测试里临时调用,refactor 才立得住自己的脚,而 oracle 才是一个货真价实的外部检验。架构测试(那条 import 守卫)守着 `src` 永不 import `genejax`。

当前生产审计门禁:

```bash
GENEJAX_REFACTOR_GENEX_MILESTONE=1 \
  python -m pytest tests/test_run_workflow.py::test_tcv_direct_10step_genex_milestone_gate -q
```

这里有一个关键的 GENEX 细节:BGK 碰撞里的 Coulomb logarithm 是从初始分布算出、然后整次运行复用的缓存量。refactor 如果每个 timestep 都重算它,第一步仍能对齐,但第二步起 `phi` 会有约 $10^{-6}$ 的平滑漂移。现在运行时固定为 GENEX 语义,十步门禁用统一的 `1e-10` 容差检查最终 checkpoint distribution 与 fields。

## 10.3 断言-测试对应:全书的闭合

回想开篇就定下的格局:两本手册,逐章对应,由一张编号的断言表绑在一起;每条断言出现在三处——Theory(一条定理)、User(一句朴素承诺)、和一个测试(一份可执行的证明)。

这一章,正是那个结构在自己身上闭合的地方。这本书所许下的每一个承诺,**按构造**都是可被机械检验的:断言表为每条 `Claim N.k` 列出它的 Theory §、它的 User §、和守护它的测试。这本书不只是**声称**它的设计;它为每一句声称,都指出了那段验证它的代码。

最后再沿脊椎走一遍,作为一列断言,各带其测试:

| 断言 | 内容 | 测试 |
|---|---|---|
| 2.1 | 模型/状态与后端、坐标无涉 | `test_architecture_layers` |
| 3.1 | 单进程是布局 | `test_sharding_*` |
| 4.1 / 4.2 | 算符名无执行变体 / $\sigma$ lax | 架构 / 通信契约 |
| 5.1 | FCI 平行算符 | `test_static_vlasov_term` / MMS |
| 6.1 | 求解器与方程正交 | `test_gmg_field_solver_mms` |
| 7.1 / 7.2 / 7.3 | 拼装自由 / 布局无关 / σ 携带 | `test_backend_lowering`、`test_sharding_*`、通信契约 |
| 8.1 | stepper 与 term 解耦 | `test_timestep_rk_contract` |
| 9.1 / 9.2 / 9.3 | 观察者不回流 / 一条路径 / 入口解析 legacy | observers、execution、`test_run_workflow` |
| 10.1 / 10.2 | 回归 / 收敛 | `test_run_workflow`、MMS |

全书始于一句话:**把"什么是真的"和"它怎么被表示"分开描述;然后保证这两者永不矛盾,除了一个截断误差。** 此后每一章,都是它的展开:$\mathbf{Phys}$(真的)对 $\mathbf{Lay}/\mathbf{Exec}$(表示),由 $\pi_\Lambda$ 与 $\Pi_\Lambda$ 相连,而那道缝在每一步都被诚实地命名——凡跨越采样处带 $O(h^k)$,凡只是重排处则精确。而这一路上的每个承诺,都被检验着。这就是整本书:一个念头,两本手册,和一张把它们摁在这念头上的断言表。
