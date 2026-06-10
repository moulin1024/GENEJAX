# 第 5 章 · FCI 几何:拉回算符的离散表示

> 镜像:[User §5](../user/05-fci-geometry.md)

## 5.1 为何不用 field-aligned 坐标

第一章把"坐标无关"立为脊椎的物理一层。本节把这一选择放回 $\pi_\Lambda$ 的框架里看:它发生在采样 $\mathrm{sample}_g$ 这一层,即网格 $g$ 的选取,而非物理 $[\![\mathsf{op}]\!]$ 这一层。

沿磁场,等离子体近乎均匀:平行梯度远小于垂直梯度。field-aligned 离散据此把网格 $g$ 适配于 $b$,令某根坐标轴顺着磁场。其好处是平行导数化为对角(单轴),沿场可用极少的点。但这要求存在一张贴合 $b$ 的坐标图,而这样的图只在磁场叶状化为曲面之处存在;在分界面与 X 点处它奇异,在刮削层中它不存在。

FCI 的选择是:令 $g$ 独立于 $b$——实验室坐标的 R-Z-$\varphi$ 网格。代价是平行算符不再对角:$b\cdot\nabla$ 把 mesh 与 $\varphi$ 两个因子耦合起来,从而在这两个因子上带一个非平凡的支集 $\sigma$(§5.3)。所得是覆盖全域(含 flux 坐标失效的那些 district)的单一非退化图。

关键在于:这一选择落在 $\mathrm{sample}_g$ 上,而非 $[\![\mathsf{op}]\!]$ 上。算子 $b\cdot\nabla$ 是同一个不变对象;field-aligned 与 FCI 只在表示 $\pi_\Lambda$ 上不同——前者选适配 $b$ 的图,后者选实验室图。这正是第一章"坐标无关"的具体形态:$[\![b\cdot\nabla]\!]$ 是一回事,它的矩阵随图而变。本章其余各节,给出 FCI 这一图下的具体表示。

## 5.2 平行梯度:不变的算子

平行梯度是沿磁场单位向量的方向导数,坐标无关。

> **定义 5.1(平行梯度).** $b\cdot\nabla=(B/|B|)\cdot\nabla$,即沿单位磁场向量 $b$ 的方向导数。于 R-Z-$\varphi$ 坐标中,
> $$b\cdot\nabla=b_R\,\partial_R+b_Z\,\partial_Z+\frac{b_\varphi}{R}\,\partial_\varphi.$$

把它改写为场线流的语言,FCI 的离散表示便一目了然。设 $\Phi_s:M\to M$ 是沿磁场把一点平移弧长 $s$ 的流。则对任意 $f$,

$$
b\cdot\nabla f=\left.\frac{\mathrm{d}}{\mathrm{d}s}\big(\Phi_s^{*}f\big)\right|_{s=0}.
$$

也就是说,平行梯度是**沿场线流的拉回 $\Phi_s^{*}$ 的无穷小生成元**。这是 $b\cdot\nabla$ 的不变陈述,不涉及任何坐标。

> **注(FCI 表示).** 离散地表示 $b\cdot\nabla$,于是分两步:其一,在若干弧长 $s_\alpha$ 处采样流 $\Phi_{s_\alpha}$(即相邻的几个环向平面);其二,沿 $s$ 作有限差分。第一步要在 $\Phi_{s_\alpha}(x)$ 处求 $f$,而该点不在网格上——故需插值(§5.3)。因此离散平行梯度分解为
> $$b\cdot\nabla\ \approx\ (\text{沿弧长 }s\text{ 的有限差分})\ \circ\ (\text{插值拉回 }\Phi_{s_\alpha}^{*}),$$
> 这正是本章标题"拉回算符的离散表示"。反之,网格上朴素的 $\partial_\varphi$ 相当于在固定 $(R,Z)$ 处采样 $\Phi$,即不沿磁场——错误的流。

## 5.3 场线映射:追踪与插值

本节实现 §5.2 分解的两个因子:插值拉回 $\Phi_{s_\alpha}^{*}$,与沿弧长的有限差分。

**插值拉回。** 在平面 $k$ 的网格点 $x_i$ 处,$\Phi_{s_\alpha}^{*}f$ 由一张稀疏插值近似:

$$
\big(W^{(\alpha)}f\big)_{i}=\sum_{j} w^{(\alpha)}_{k}(i,j)\, f_{\,j,\,k+\alpha},
\qquad \alpha\in\{-2,-1,0,1,2\}.
$$

磁力线从 $(x_i,\varphi_k)$ 追踪到邻面 $k+\alpha$,落点一般不在网格上,故以其周围 mesh 点的加权和插值;权重 $w^{(\alpha)}$ 与索引一次性预算(几何静态)。一致性要求行和为一(单位分解),从而复现常数。代码中 $W^{(\alpha)}$ 即 `weighted_gather_sum(f, field_interp_indices, field_interp_weights)`,亦即 genex 的 CSR 映射 `map_α`;$\alpha=0$ 取恒等(本地点,不插值)。

**弧长有限差分。** 生成元 $\mathrm{d}/\mathrm{d}s$ 在非均匀节点

$$
\{s_\alpha\}=\{-\ell_{mm},\,-\ell_{m},\,0,\,\ell_{p},\,\ell_{pp}\}
$$

(即各落点的场线长度)上,由拉格朗日求导权重 $c_\alpha=L_\alpha'(0)$ 近似。代码中 $c_\alpha$ 即 `prefac_cd_y_α`,由 `monomials_first_derivative` 一次算出。

**合成。** 两因子相接,得离散平行梯度:

$$
\boxed{\,b\cdot\nabla f\big|_{i,k}\ \approx\ \sum_{\alpha} c_\alpha^{(i,k)}\sum_{j} w^{(\alpha)}_{k}(i,j)\, f_{\,j,\,k+\alpha}\,.}
$$

这是一个被拉回算符的离散表示:沿场五点,故弧长方向四阶;插值阶由 stencil 宽度定。其截断即第一章 $\mathrm{sample}_g$ 的 $+O(h^k)$ 在此处的具体来源。

> **定义 5.2(平行算符的支集).** 上式的支集为
> $$\sigma(b\cdot\nabla)=\text{halo}(\varphi,2)\ \vee\ \text{gather}(\text{mesh}),$$
> 其中 halo$(\varphi,2)$ 来自 $\alpha\in\{\pm1,\pm2\}$ 对邻面的触及,gather(mesh) 来自落点插值跨越可能的 mesh 分片边界。这具体实现了 §4.3 三类需求中的两类,也说明 §2.2/§4.2 所谓"$\mathcal{L}_{\mathrm{sv}}$ 在 $(\text{mesh},\varphi)$ 上局部"的确切含义:局部至这一固定的 FCI stencil,其触及范围恰为此 $\sigma$。

> **注(超扩散).** genex 在同一套场线 stencil 上另置一组四阶导权重 `prefac_hyp_y_α`(由 `monomials_fourth_derivative` 得),作平行超扩散以稳定数值。它共用 $W^{(\alpha)}$ 与同样的 $\sigma$,只是 $c_\alpha$ 换为四阶导系数,故不改变本节的表示结构与通信账。

## 5.4 平衡场的重建:$\psi$ 与 B 样条

§5.3 的追踪需在任意点求 $b$。$b=B/|B|$,而 $B$ 由极向磁通 $\psi(R,Z)$ 及其梯度构成(极向部分 $\propto(\partial_Z\psi,-\partial_R\psi)/R$),再加环向场。平衡仅在源网格上给出 $\{\psi(R_i,Z_j)\}$;追踪却要网格点之间的 $\psi$ 与 $\nabla\psi$。故须重建。

> **定义 5.3(样条重建).** 三次 B 样条插值 $\iota_{\mathrm{sp}}:\mathbb{R}^{N_{\mathrm{src}}}\to\mathcal{W}$,把源网格上的 $\psi$ 值送入样条子空间 $\mathcal{W}$;$\psi_{\mathrm{sp}}=\iota_{\mathrm{sp}}(\psi_{\mathrm{data}})$ 及其梯度可在任意 $(R,Z)$ 求值。代码中即 `ParallaxBSpline2D`,经 `dbvalu` 给出 `psi`、`psi_r`、`psi_z`,与 PARALLAX 的 `bspline-fortran` 对齐。

此处触及一处全书别处不成立的结构。第一章断言采样 $\pi_\Lambda$ 无逆;而 $\iota_{\mathrm{sp}}$ 却是一个**真正的截面**。

> **命题 5.1(唯一真有意义的 $\pi^{-1}$).** 设 $\mathrm{samp}_{\mathrm{grid}}$ 为在源网格点上求值。则
> $$\mathrm{samp}_{\mathrm{grid}}\circ\iota_{\mathrm{sp}}=\mathrm{id}\quad(\text{在数据点上,即插值}),$$
> 故在子空间 $\mathcal{W}$ 内,"采样再重建"精确成立。这是程序中 $\pi^{-1}$ 唯一精确存在之处。

它与第一章不矛盾,有两个理由,均须言明。其一,此处重建的是**静态几何** $\psi$,属模型(第二章),一次算定;而动态态一侧并无"真实连续 $f$"可供还原,采样在那里确无逆。其二,此处"精确"指**精确到子空间 $\mathcal{W}$**,而非精确还原真实平衡:$\mathcal{W}$ 本身以 $O(h^k_{\mathrm{sp}})$ 逼近真值。两命题并立——$\iota_{\mathrm{sp}}$ 在 $\mathcal{W}$ 上精确;$\mathcal{W}\approx\psi_{\text{true}}+O(h^k)$。

至此第五章收束。FCI 表示——§5.1 那个落在 $\mathrm{sample}_g$ 层的选择——其全部几何在网格生成时(第三章网格 $g$)由 $\psi$ 一次性定出:$\psi_{\mathrm{sp}}\to b\to$ 磁力线积分 $\to$ §5.3 框公式中的落点映射 $w^{(\alpha)}$ 与场线长度 $\ell_\alpha$。物理算符 $[\![b\cdot\nabla]\!]$ 自始不变,变的只是它在此 FCI 图下的离散矩阵——这正是第一章坐标无关在几何一侧的完整兑现。
