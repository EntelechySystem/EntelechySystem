# EntelechySystem 项目指令（canonical）

> 本文件是本项目 AI 指令的唯一正文源；`CLAUDE.md`、`.github/copilot-instructions.md` 为薄转发壳。
> 详细多根工作区导航见同目录 `WORKSPACE_GUIDE.md`。

## 身份与写边界（本文件适用范围）

- **本文件适用根**：`/Users/ethan/CoreFiles/ProjectsFile/EntelechySystem`（绝对路径，唯一）。多根工作区里其他根的指令文件不适用于本根。
- **根清单真源**：`ES.code-workspace`（VSCode 为真源）；工作区增删根后须同步本节，勿凭记忆改。
- **本根可写**：本仓库根目录内的全部内容（源码、`docs/`、配置）；以及下列对应笔记区。
- **对应笔记区（可写）**：
  - ES_notebook → `/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/ES_notebook`
  - ES_theory → `/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/ES_theory`
  - 网络级联动力学模型 → `/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/CS_notebook/Projects/网络级联动力学模型`
- **依赖（同联合体成员，可直接改；默认改不改见 UHW AGENTS.md §0 · 4.5）**：
  - AI → `/Users/ethan/CoreFiles/SubjectsFile/AI`
  - relation-entity-component-system → `/Users/ethan/CoreFiles/ProjectsFile/relation-entity-component-system`
- **内建模块（在本仓内，非兄弟根）**：
  - `modules/agents-world-system/` —— 多智能体世界系统（AWS，原独立仓 `AgentsWorldSystem`，2026-11-03 经 `git subtree` 并入）。**它有自己的一份 `AGENTS.md`，在该目录内干活以那份为准**；其 remote 仍指向 `EntelechySystem/AgentsWorldSystem`，可双向推送。
- **禁止写入**：任何未在本节列出的兄弟根；禁止按文档正文出现频次推断归属。
- **归属判据**：笔记项目的工程仓库以其 `_docs-mirror/<仓库名>/` 目录名为准，远程一律取 `git config --get remote.origin.url`（UHW 唯一总设计 §9.16）。

## 项目概述

生机系统（Entelechy System，ES）是一个通用人工智能系统，同时在宏观世界交互尺度、微观运作尺度、中观智能个体认知尺度互相交互。Python 工具包名 `entelechy`，源码包目录 `EntelechySystem/`。

数学引擎学术研究子包 MathEngineResearch 原位于 Python 源码包内部，已于 2026-10-21 迁出为独立仓库 `ProjectsFile/MathEngineResearch`（与 MathEngine、matheshop、MathExplorer 平级）。它聚焦符号计算与形式证明融合的**形式方法研究**（λ-E-graph、证明证书、嵌套假设作用域栈、证明内核层、搜索层、分层数学库）。ES 的 engine 可以调用其形式化数学推理能力，但不依赖它。

**自然语言符号化与符号 AI 猜想层归 ES 核心认知架构**：设计文档 12 节（自然语言符号化：AMR/CCG/Prolog DCG/Narsese 解析）与 14.3 节猜想层（NARS 非公理推理）、15.3 节符号 AI 猜想模块属于 ES 通用人工智能使命，放在 `entelechy` 核心包的 `engine/` 内（如 `engine/symbolic_perception/` 或 `engine/conjecture/`），通过独立语义总线只读 MathEngineResearch 的 Math-IR，**不在 MathEngineResearch 仓库**。

## 构建与测试
<!-- TODO: 只写非标准命令；AI 搜得到的通用信息不要写 -->

## 禁止与易踩坑

- **内建模块不要独立成仓改动**：`modules/agents-world-system/` 已并入本仓，改动在本仓提交；如需回推独立仓，用 `git subtree push --prefix=modules/agents-world-system github_ssh dev`，不要在该目录内另建 Git 仓库或修改其 `.git`。
- **模块内的 `pyproject.toml` 不参与本包构建**：AWS 仍是独立可分发包（`agentsworldsystem`），本仓只在 `[project.optional-dependencies].world` 声明其运行时依赖。不要把它的源码 import 进 `entelechy` 核心包。
- **MathEngineResearch 已迁出独立**：学术轨研究子包（形式方法：λ-E-graph、证明证书、证明内核层、搜索层）已于 2026-10-21 迁至独立仓库 `ProjectsFile/MathEngineResearch`。禁止把该仓库的研究代码与 `entelechy` 核心包互相 import。
- **自然语言符号化与猜想层不进 MathEngineResearch**：自然语言符号化（12 节）与符号 AI 猜想层（14.3 节猜想层、15.3 节）归 ES 核心认知架构（`engine/` 内），不在 MathEngineResearch 仓库。MathEngineResearch 只做形式方法研究。
- **IR 规范所有权归学术轨**：Math-IR 规范（六维定义、三层分离原则、D6 schema）以 Math_notebook `探索：符号计算与形式证明.md` 与归档设计文档为规范源，由学术轨（MathEngineResearch 仓库）持有。工程轨（MathEngine `mathengine/ir/`）实现子集，不得擅自扩展核心定义，扩展需求回流学术轨评审。
- **M3-M4 学术轨承接**：λ-E-graph、完整证明证书、嵌套假设作用域栈不在工程轨（MathEngine M0-M2）排期，由学术轨 `ProjectsFile/MathEngineResearch` 承接研究。

## 项目结构（速查，详情见 WORKSPACE_GUIDE.md）

- 💻 本项目 · EntelechySystem → `./`
- 📦 内建模块 · 多智能体世界系统（AWS） → `modules/agents-world-system/`

## 1. 项目定位

- 项目名称：`EntelechySystem (ES)`。
- 目标方向：通用人工智能相关的多子系统探索与工程实现。
- 主要代码目录：
  - `EntelechySystem/`：Python 主体代码（源码包根，导入路径 `EntelechySystem.*`）。ES 顶层只用 Python 单一语言栈，**不使用语言后缀目录**。
  - `workstage/`：运行阶段相关的配置、模型与环境数据。
  - `attachment/`、`draft/`、`library/`：资料与草稿内容，默认不随意改动。

## 2. 技术与环境约束

- Python 版本：`>=3.12`（以 `pyproject.toml` 为准）。
- 依赖管理优先参考：`pyproject.toml`，并兼容 `requirements.txt`。
- 在未被明确要求时，不升级大版本依赖，不修改锁定文件策略。

## 3. 代码变更原则

- 只改与任务直接相关的文件，避免牵连式重构。
- 优先修复根因，不做表层绕过。
- 保持与现有代码风格一致：命名、缩进、目录结构、模块边界。
- 未明确要求时，不引入额外框架，不新增复杂抽象层。

## 4. Python 编码规范

- 新增或修改的 Python 代码应包含类型标注。
- 每个类、函数、方法、关键变量（必要时）补充中文文档注释。
- 文档注释使用 Google 风格，优先包含：
  - `Args:`
  - `Returns:`
  - `Raises:`（如适用）
  - `Examples:`（如适用）
- 避免一字母变量名（循环索引等极短局部变量除外）。

## 5. 文档与说明

- 默认使用中文输出说明（专有名词可保留英文）。
- 涉及路径、命令与运行方式时，给出可直接执行的最小步骤。
- 若任务涉及实验脚本，说明输入、输出与复现实验的关键命令。

## 6. 验证策略

- 优先运行与改动最相关的最小验证（如单文件、单模块）。
- 若仓库暂无完善测试，不虚构测试结果；需明确说明“未执行/无法执行”的原因。
- 不修复与当前任务无关的失败项，但可在结果中简要提示。

## 7. 禁止事项

- 不泄露密钥、令牌、隐私路径等敏感信息。
- 不在未经要求的情况下大规模格式化全仓库。
- 不随意改动 `Resource/`、历史记录、笔记类资料文件。

## 8. 任务沟通偏好

- 先给执行计划，再实施变更，再汇报结果。
- 汇报中包含：改了什么、在哪些文件、如何验证、后续建议。
