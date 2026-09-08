# docs ⟷ book 整合约定

> 状态:**方案(草案)**。本文件只描述「如何把 `docs/` 中关于代码的信息
> 整合进 `docs/manual/book/`」,尚未对章节内容动手。执行前请先评审。

## 0. 目标与非目标

**目标。** 让手册的脊椎(10 章 + Claim 表)一路扎到源码:读者站在任一定理处,
能一步走到「实现它的代码」和「该代码的工程契约」。

**非目标。** 不把 `docs/` 的协议散文搬进章节正文。理由见 §2。

## 1. 现状诊断

两边是**两种读者、两种文体**,不是同一份东西的两个版本:

| | `docs/`(~4800 行) | `docs/manual/book/`(~1300 行,双语) |
|---|---|---|
| 读者 | 实现者 | 想懂「为什么对」的人 |
| 内容 | 协议、签名、能力矩阵、包归属、边界 | 定义 / 定理 / 证明 / 误差阶 / Claim |
| 组织 | 镜像 package 形状 | 镜像 10 章脊椎 |
| 文体 | 工程契约(英文) | 哥廷根讲义体;明令禁止「是一个持有…的类」式描述 |

**关键事实:整合通道已经存在。** 书里每条定义/定理后已挂一句「代码中即 …」锚点
(`lower_runtime_plan`、`combine_requirements`、`weighted_gather_sum`、
`field_matvec_batched`、`run_steps`、`state_update` …),第 1–9 章均有,只是
**临时、不统一**。本方案是把这条已有通道系统化,而非另起炉灶。

**章 ↔ 包近乎 1:1**(见 §6 映射表),整合有天然落点。

## 2. 核心原则:绑定,而非合并

把 `docs/` 协议散文拷进章节正文会同时犯两错:

1. 违反书自身写作纪律(README §写作纪律),毁掉它的高度;
2. 制造维护分叉——同一事实两处、两种文体、必然漂移。

故原则定为:

> **每个事实只有一个家;另一侧只链接,不复述。**
> 书的脊椎延伸到源码,靠的是**绑定**(锚点 + 链接 + 编号),不是搬运。

## 3. 分工(整合的实质)

- **书** = 不变量 / 定义 / 定理 / 证明 / 误差阶 / Claim,外加每条结果一句代码锚点
  —— 回答「为什么对」。
- **docs** = 协议 / 签名 / 能力矩阵 / 包归属 —— 回答「API 是什么」。
- **桥** = Claims 表的 `Code:` 字段 + 行内「落到代码」锚点;每个事实一个家,对侧只链接。

## 4. 三步方案(按杠杆排序)

### 第 1 步 — Claims 表加第 4 个坐标 `Code:`

`book/claims.md` 现在绑定 `Theory§ / User§ / Test`,但这是**合并前的双手册格式,已过时**
(书已合并为单一讲义,见 `book/index.md`)。借这次:

- 迁移到合并后的单一编号:`§N.k`(去掉 `Theory§ / User§` 二分)。
- 每条 Claim 增一行 `Code:`,列出实现它的模块路径 + 关键符号。

格式(草案):

```
> **Claim 7.2**(布局无关) — 先分片再推进 = 先推进再分片。
> - §7.3 · Test: `test_sharding_*` · Code: `backend/lowering.py::lower_runtime_plan`,
>   `backend/adapter.py::CommunicationAdapter` · 误差: 精确算术;两边差 O(ε_machine)
```

每条加约一行,**不动章节正文**,却把书的核心绑定机制延伸到源码。这是最高杠杆。

### 第 2 步 — 把「落到代码」锚点固化成统一约定

现状 ad hoc。定为规范:

- **每个定义/定理后恰好一句**「落到代码」锚点,格式:
  `代码中即 <模块路径>::<符号>[, <符号>…]`。
- 锚点末尾**链接到权威 docs 文件**(完整契约在那边):
  `(契约见 [docs/backend/lowering.md](../../docs/backend/lowering.md))`。
- 现缺锚点的结果补齐;现有锚点统一成此格式。

效果:把*正确的那一片*代码信息拉进书(落地点),大块契约仍留在 docs。

### 第 3 步 — docs ⟷ book 双向链 + 一张映射表

docs 现在**完全没有**回链 manual。补:

- 每个 docs 文件加一行表头:`> 对应手册第 N 章 §N.k —— [book/0N-...md](...)`。
- 每章加页脚:`> 工程契约见 docs/<subsystem>/…`。
- 维护**唯一一张**事实表(章 ↔ docs 文件 ↔ 包 ↔ Claim ↔ test),建议放
  `book/claims.md` 末尾或 `book/index.md`。§6 是它的草稿。

## 5. 纪律与防腐

### 5.1 双语同步

每改一个 `book/*.md` 必须同步 `book/*.en.md`;`Code:` 字段与行内锚点要**逐字一致**
(代码符号本就语言无关)。工作面翻倍,纳入每步的完成定义。

### 5.2 锚点防腐(建议加测试)

书里点名的符号一旦改名即失真。建议加一个轻量测试:断言 `claims.md` 的 `Code:`
里每个符号都真实可导入(或在源码中可 grep 到),就像测试现在守护 Claim 一样守护
这条绑定线。无此守卫,整合会随重构静默腐烂。

## 6. 章 ↔ 包 ↔ docs ↔ Claim ↔ test 映射(草稿)

| 章 | 主题 | 主要 docs 子目录 | Claim | 关键 test |
|---|---|---|---|---|
| 1 | 总思想 | `overview/`, `architecture/` | — | `test_architecture_layers` |
| 2 | 状态与模型 | `model/` | 2.1 | `test_architecture_layers` |
| 3 | 离散化与布局 | `parallelism/`, `mesh/` | 3.1 | `test_sharding_*` |
| 4 | 算符 | `operators/`, `math_ops/`, `kinetic/` | 4.1, 4.2 | `test_source_does_not_import_retired_solver_modules`, `test_kinetic_communication_contract` |
| 5 | FCI 几何 | `kinetic/terms` (static_vlasov) | 5.1 | `test_static_vlasov_term` / MMS |
| 6 | 场求解 | `field_solver/` | 6.1 | `test_gmg_field_solver_mms` |
| 7 | 降低 | `backend/` | 7.1, 7.2, 7.3 | `test_backend_jax_runner`, `test_sharding_*`, `test_kinetic_communication_contract` |
| 8 | 时间推进 | `timestep/` | 8.1 | `test_timestep_rk_stage_integration` |
| 9 | 运行时/事件/观察者 | `runtime/`, `io/` | 9.1, 9.2, 9.3 | `test_runtime_observers_contract`, `test_runtime_hardening`, `test_run_workflow` |
| 10 | 验证 | `validation/` | 10.1, 10.2 | `test_run_workflow`, `test_gmg_field_solver_mms` |

## 7. 完成定义(每章)

一章算「整合完成」当且仅当:

1. 该章每条定义/定理都有一句符合 §4.2 格式的代码锚点,且链接到对应 docs 文件;
2. 该章涉及的每条 Claim 在 `claims.md` 都有 `Code:` 字段;
3. 该章对应的 docs 文件都加了回链表头;
4. `.md` 与 `.en.md` 两侧一致;
5. (若已加 §5.2 测试)锚点符号校验通过。

## 8. 不做什么

- 不把 docs 协议/签名散文拷进章节正文(§2)。
- 不删除 docs:它服务不同读者(实现者),且是 Sphinx 站点(`docs/_build/`)的源。
- 不在书里复述能力矩阵 / 方法签名——那些链接过去即可。

## 9. 建议推进顺序

先做**第 7 章(降低)↔ `docs/backend/`** 试点,把三步做实一章,评审模式后再:
先全量执行第 1 步(10 章 Claim 一次性绑定,低风险),再逐章铺第 2、3 步。
