# 第 10 章 · 验证:$O(h^k)$ 与断言-测试对应

> 镜像:[User §10](../user/10-validation.md)

## 10.1 两种正确:回归与收敛

"正确"在本书中有两个互不相同的意涵,各带不同的误差预算。须分立陈之。

> **定理 10.1(同格式回归,Claim 10.1).** refactor 与同格式参照实现(当前 Python GeneJAX,或同一 GENEX 离散输出面)应只差浮点舍入与归约次序,故
> $$\|\,\text{refactor}-\text{reference}\,\|=O(\varepsilon_{\text{machine}}),$$
> 而非 $O(h^k)$。守护:`test_run_workflow` 的 live GeneJAX 迁移回归切片与 GENEX checkpoint/em_fields milestone。

> **定理 10.2(收敛,Claim 10.2).** 该离散格式相对真解(人造/解析解)的误差为
> $$\|\,\text{discrete}-\text{truth}\,\|=O(h^k).$$
> 守护:`test_gmg_field_solver_mms` / MMS。

二者不可混同。回归比较两个**同格式**的离散量,其差只在浮点舍入与归约次序($O(\varepsilon)$);收敛比较离散量与**连续真值**,其差是 $\mathrm{sample}_g$(第三章)与 FCI stencil(第五章)的截断 $O(h^k)$。

> **注.** 全书自第一章起的 $+O(h^k)$ 记账,专指定理 10.2 那道缝——离散与真值之间。定理 10.1 的回归,则是忠实复现一套**固定格式**:参照实现不是真值,只是同一格式的另一实现,故缝仅为舍入。这与第 7.3 节"布局无关精确、仅差 $O(\varepsilon)$"是同一种诚实:凡比较只跨重排或同格式者精确,凡跨越采样向真值者方带 $O(h^k)$。

## 10.2 oracle 策略

> **注(oracle 边界).** 生产审计 oracle 是 GENEX 输出夹具(checkpoint、em_fields)。当前 Python GeneJAX 仅作迁移期回归参照,绝不作 `src` 所 import 的依赖(第一章、README 导入规则)。比对经文件(签入 GENEX 夹具)或测试内对活 GeneJAX 代码的调用进行——`test_run_workflow` 只在测试内 import `genejax`,`src` 包从不 import 它。

此边界保独立性:若 refactor import legacy,"复现 legacy"即成循环,重写不再独立。将 GENEX 置于文件夹具背后、将 current GeneJAX 置于仅测试内调用的位置,refactor 立于自身,oracle 方为真外部检验。架构守卫(import guard)确保 `src` 永不 import `genejax`。当前十步门禁为:

```bash
GENEJAX_REFACTOR_GENEX_MILESTONE=1 \
  python -m pytest tests/test_run_workflow.py::test_tcv_direct_10step_genex_milestone_gate -q
```

此门禁还固定一个 GENEX 运行语义:BGK 碰撞的 Coulomb logarithm 取自初始分布并作为整次运行的缓存量复用。若每个 timestep 重新计算该量,第一步仍可对齐,但第二步起 `phi` 出现 $10^{-6}$ 量级漂移并逐步累积。当前门禁用统一的 `1e-10` 容差检查最终 checkpoint distribution 与 fields。

## 10.3 断言-测试对应:全书的闭合

> **注(三方对应).** 每条 `Claim N.k` 在三处出现并须一致:Theory §N(一条定理)、User §N(一句朴素承诺)、一个测试(可执行证明)。断言表([claims.md](../claims.md))为每条登记此三者。本书不止**声称**其设计,而为每一声称指出验证它的代码。

$$
\text{Theory }\S N.k\ (\text{定理})\quad\xleftrightarrow{\ \text{指称}\ }\quad\text{User }\S N.k\ (\text{承诺})\quad\xleftrightarrow{\ \text{守护}\ }\quad\texttt{test\_*}
$$

至此,开篇所设的自指结构在自身上闭合:两本逐章对应的手册,由编号断言绑定,而每条断言机械可检。沿脊椎一览(断言 — 测试)见 User §10.3 之表。

**结语。** 全书始于一句:把"什么是真的"与"它如何被表示"分开描述,并保证二者除一个截断误差外永不矛盾。其后每章皆其展开——$\mathbf{Phys}$(真)对 $\mathbf{Lay}/\mathbf{Exec}$(表示),由 $\pi_\Lambda=\mathrm{arrange}_\ell\circ\mathrm{sample}_g$ 与函子 $\Pi_\Lambda$ 相连;那道缝在每步被诚实命名:凡跨越 $\mathrm{sample}_g$ 处带 $O(h^k)$,凡只经 $\mathrm{arrange}_\ell$(重排)处精确;支集 $\sigma$ 以并半格 lax 携过;自然性令物理对布局精确无关。两层坐标无关——物理的 FCI 与计算的降低——是同一自然性用了两次。而这一路的每个承诺,都被检验。这就是全书:一个念头,两本手册,一张将二者摁在该念头上的断言表。
