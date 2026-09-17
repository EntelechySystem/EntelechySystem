# ES 项目指令（canonical）

<!-- aoc:agents-skeleton 请补充本项目专有规则后删除本行 -->

> 本文件是本项目 AI 指令的唯一正文源；CLAUDE.md、.github/copilot-instructions.md 为薄转发壳。
> 详细多根工作区导航见同目录 WORKSPACE_GUIDE.md。

## 项目概述

生机系统（Entelechy System，ES）是一个通用人工智能系统，同时在宏观世界交互尺度、微观运作尺度、中观智能个体认知尺度互相交互。Python 工具包名 `entelechy`，源码包目录 `EntelechySystem/`。

数学引擎学术研究子包 `EntelechySystem/MathEngineResearch/` 位于 Python 源码包内部，与 Programs 下的三个应用系统（AgentsWorld/ComplexIntelligence/ElementalConception）平级，作为 ES 的第四个独立模块。聚焦符号计算与形式证明融合的**形式方法研究**（λ-E-graph、证明证书、嵌套假设作用域栈、证明内核层、搜索层、分层数学库）。ES 的 engine 可以调用本子包提供的形式化数学推理能力，但不依赖它。

**自然语言符号化与符号 AI 猜想层归 ES 核心认知架构**：设计文档 12 节（自然语言符号化：AMR/CCG/Prolog DCG/Narsese 解析）与 14.3 节猜想层（NARS 非公理推理）、15.3 节符号 AI 猜想模块属于 ES 通用人工智能使命，放在 `entelechy` 核心包的 `engine/` 内（如 `engine/symbolic_perception/` 或 `engine/conjecture/`），通过独立语义总线只读 MathEngineResearch 的 Math-IR，**不在 MathEngineResearch 子包**。

## 构建与测试
<!-- TODO: 只写非标准命令；AI 搜得到的通用信息不要写 -->

## 禁止与易踩坑

- **MathEngineResearch 子包隔离**：`EntelechySystem/MathEngineResearch/` 是数学引擎学术研究子包（形式方法：λ-E-graph、证明证书、证明内核层、搜索层），与 Programs 平级，隔离于 `entelechy` 核心认知架构，保留日后抽离为独立仓库的能力。禁止把该子包的研究代码与 `entelechy` 核心包互相 import。
- **自然语言符号化与猜想层不进 MathEngineResearch**：自然语言符号化（12 节）与符号 AI 猜想层（14.3 节猜想层、15.3 节）归 ES 核心认知架构（`engine/` 内），不在 MathEngineResearch 子包。MathEngineResearch 只做形式方法研究。
- **IR 规范所有权归本子包**：Math-IR 规范（六维定义、三层分离原则、D6 schema）以 ES_notebook `探索：符号计算与形式证明.md` 与归档设计文档为规范源，由本学术轨持有。工程轨（MathEngine `mathengine/ir/`）实现子集，不得擅自扩展核心定义，扩展需求回流本子包评审。
- **M3-M4 学术轨承接**：λ-E-graph、完整证明证书、嵌套假设作用域栈不在工程轨（MathEngine M0-M2）排期，由本子包承接研究。

## 工作区地图（移动端速查，详情见 WORKSPACE_GUIDE.md）

### 学术轨（本项目 + 数学引擎研究）

- 📁 项目 · ES → `/Users/ethan/CoreFiles/ProjectsFile/EntelechySystem`
- 📁 子包 · MathEngineResearch（数学引擎学术研究：形式方法——λ-E-graph、证明证书、证明内核层、搜索层；自然语言符号化与猜想层不在此，归 ES 核心 engine/） → `/Users/ethan/CoreFiles/ProjectsFile/EntelechySystem/EntelechySystem/MathEngineResearch`
- 📓 笔记 · ES_notebook → `/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/ES_notebook`
- 📓 笔记 · ES_notebook：数学引擎（学术探索：探索：数学引擎根索引 + 探索：符号计算与形式证明融合专题 + 相关资源附件归档） → `/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/ES_notebook/Projects/数学引擎`
- 📁 项目 · ES_theory → `/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/ES_theory`

### 工程轨（数学引擎 MVP：后端 + 前端）

- 📁 项目 · MathEngine（工程后端仓库） → `/Users/ethan/CoreFiles/ProjectsFile/MathEngine`
- 📁 项目 · matheshop（前端画布宿主） → `/Users/ethan/CoreFiles/ProjectsFile/matheshop`
- 📓 笔记 · Engs_notebook：Matheshop（统一工程笔记：前端 + 后端设计/项目/API手册/开发日志 + 工程理论桥接文档，原 MathEngine 笔记已并入） → `/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/Engs_notebook/Projects/Matheshop`

### 其他关联

- 📁 项目 · AgentsWorldSystem → `/Users/ethan/CoreFiles/ProjectsFile/AgentsWorldSystem`
- 📁 项目 · AI → `/Users/ethan/CoreFiles/SubjectsFile/AI`
- 📓 笔记 · 网络级联动力学模型 → `/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/CS_notebook/Projects/网络级联动力学模型`
- 📁 项目 · relation-entity-component-system → `/Users/ethan/CoreFiles/ProjectsFile/relation-entity-component-system`
- 🤖 AI Agent · agents → `/Users/ethan/.copilot/agents`
- 🛠️ AI Skills · skills → `/Users/ethan/.copilot/skills`
