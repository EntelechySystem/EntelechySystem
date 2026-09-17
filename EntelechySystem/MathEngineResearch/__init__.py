"""数学引擎学术研究子包（MathEngineResearch）。

位于 EntelechySystem/EntelechySystem/MathEngineResearch/，与 Programs 下的
三个应用系统（AgentsWorld/ComplexIntelligence/ElementalConception）平级，
作为 ES 的第四个独立模块。ES 的 engine 可以调用本子包提供的形式化数学推理
能力，但不依赖它。

学术轨载体：承接符号计算与形式证明融合体系的前沿**形式方法**研究，与工程轨
（MathEngine 后端 + matheshop 前端）并行。本子包隔离于 entelechy 核心认知
架构，保留日后抽离为独立仓库的能力。

范围界定（重要）：
    本子包聚焦**形式方法研究**——λ-E-graph、证明证书、嵌套假设作用域栈、
    证明内核层（交互式战术）、搜索层（归结回溯）、分层数学库。
    **自然语言符号化**（设计文档 12 节：AMR、CCG、Prolog DCG、Narsese 解析）
    与**符号 AI 猜想层**（14.3 节 NARS 非公理推理、15.3 节符号 AI 猜想模块）
    属于 ES 核心认知架构（engine 包内），不在本子包范围。
    理由：ES 是通用人工智能系统，自然语言符号化与非公理猜想推理是认知/AGI
    能力，与 ES 使命同质；而 λ-E-graph、证明证书是纯形式化数学研究，异质。
    架构硬约束：ES 认知层通过独立语义总线接口（14.6 节）只读 Math-IR，
    输出候选修改提交主系统，禁止直接改写 IR——保真内核与猜想模块严格隔离。

研究议程（对应设计文档第 14 节学术自研路线，形式方法部分）：

1. λ-E-graph（14.1 节）→ lambda_egraph/
   把带绑定的 λ 项嵌入 E-graph，解决传统 E-graph 不擅长绑定变量的痛点。
   核心难题：绑定变量下的同余闭包（8.2 节）。

2. 证明证书（14.1/8.3 节）→ proof_certificates/
   D6 从规则溯源升级为完整证明项，可直接导入 Lean 内核核验。
   核心难题：证书随饱和膨胀，保真与开销取舍。

3. 假设作用域栈（14.5 节）→ assumption_scope/
   D5 从扁平假设列表升级为嵌套作用域。

4. 推理引擎：内核层 + 搜索层（14.3 节，形式方法部分）
   - 内核层：Isabelle 战术系统，交互式证明策略
   - 搜索层：Prolog 归结回溯，自动搜索推导路径
   注：14.3 节的猜想层（NARS 非公理推理）归 ES 核心认知架构，不在本子包。

5. 数学库设计（14.4 节）→ math_library/
   吸收 mathlib 分层构造 + SageMath 类别分类，目标既可形式化证明又适合工程计算。

递进策略（7.4 节）：以工程轨 MVP 为试验床，先用 egg+SymPy+Lean 验证
冻结机制与证书概念，积累实践经验后再逐步替换为自研。

IR 规范所有权：本子包持有 IR 规范（六维定义、三层分离原则、D6 schema）；
工程轨（MathEngine mathengine/ir）实现子集，不得擅自扩展核心定义，
扩展需求回流本子包评审。

规范源：
    ES_notebook/Projects/数学引擎/探索：符号计算与形式证明.md
    ES_notebook/Projects/数学引擎/相关资源/融合符号计算与形式证明的交互式数学推导体系_设计文档.md
    Engs_notebook/Projects/Matheshop/数学引擎工程理论.md（工程理论桥接文档）
"""

__all__: list[str] = ["lambda_egraph", "proof_certificates", "assumption_scope", "math_library"]
