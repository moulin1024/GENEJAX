# 第 10 章 · 验证:$O(h^k)$ 与断言-测试对应

> 镜像:[User §10](../user/10-validation.md)

## 10.1 截断误差 $O(h^k)$

> **Claim 10.1** — 选定输出与 legacy oracle 一致,差一个声明的截断误差。
> 形式:$\|\,\text{refactor}-\text{oracle}\,\|\le C h^k$。Test: `validation/` 固定夹具。

*[TODO: 误差来源汇总(§3.3 无伴随、§5.2 FCI 插值);阶数 $k$ 的来历。]*

## 10.2 Oracle 策略

*[TODO: legacy GeneJAX 只作 oracle;通过文件/子进程/夹具对比,绝不 import。]*

## 10.3 断言-测试对应

每条 `Claim N.k` ⇄ Theory §N ⇄ User §N ⇄ 一个测试。测试 docstring 标注 `Claim N.k`。

```
   Theory §N.k  (定理 + 交换图)
        |
        |  指称
        v
   User §N.k  (朴素承诺)  ⇄  test_*  (可执行证明)
```

*[TODO: 完整对应表;指向 ../claims.md。这一章闭合整套文档的自指结构。]*
