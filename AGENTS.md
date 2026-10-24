# ES 项目指令（canonical）

<!-- aoc:agents-skeleton 请补充本项目专有规则后删除本行 -->

> 本文件是本项目 AI 指令的唯一正文源；CLAUDE.md、.github/copilot-instructions.md 为薄转发壳。
> 详细多根工作区导航见同目录 WORKSPACE_GUIDE.md。

## 身份与写边界（本文件适用范围）

- **本文件适用根**：`/Users/ethan/CoreFiles/ProjectsFile/EntelechySystem`（绝对路径，唯一）。多根工作区里其他根的指令文件不适用于本根。
- **根清单真源**：`ES.code-workspace`（VSCode 为真源）；工作区增删根后须同步本节，勿凭记忆改。
- **本根可写**：本仓库根目录内的全部内容（源码、`docs/`、配置）；以及下列对应笔记区。
- **对应笔记区（可写）**：
  - ES_notebook → `/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/ES_notebook`
  - ES_theory → `/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/ES_theory`
  - 网络级联动力学模型 → `/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/CS_notebook/Projects/网络级联动力学模型`
- **只读依赖（挂载但不可写）**：
  - AgentsWorldSystem → `/Users/ethan/CoreFiles/ProjectsFile/AgentsWorldSystem`
  - AI → `/Users/ethan/CoreFiles/SubjectsFile/AI`
  - relation-entity-component-system → `/Users/ethan/CoreFiles/ProjectsFile/relation-entity-component-system`
- **禁止写入**：任何未在本节列出的兄弟根；禁止按文档正文出现频次推断归属。
- **归属判据**：笔记项目的工程仓库以其 `_docs-mirror/<仓库名>/` 目录名为准，远程一律取 `git config --get remote.origin.url`（UHW 唯一总设计 §9.16）。

## 项目概述

生机系统（Entelechy System，ES）是一个通用人工智能系统，同时在宏观世界交互尺度、微观运作尺度、中观智能个体认知尺度互相交互。Python 工具包名 `entelechy`，源码包目录 `EntelechySystem/`。

数学引擎学术研究子包 MathEngineResearch 原位于 Python 源码包内部，已于 2026-10-21 迁出为独立仓库 `ProjectsFile/MathEngineResearch`（与 MathEngine、matheshop、MathExplorer 平级）。它聚焦符号计算与形式证明融合的**形式方法研究**（λ-E-graph、证明证书、嵌套假设作用域栈、证明内核层、搜索层、分层数学库）。ES 的 engine 可以调用其形式化数学推理能力，但不依赖它。

**自然语言符号化与符号 AI 猜想层归 ES 核心认知架构**：设计文档 12 节（自然语言符号化：AMR/CCG/Prolog DCG/Narsese 解析）与 14.3 节猜想层（NARS 非公理推理）、15.3 节符号 AI 猜想模块属于 ES 通用人工智能使命，放在 `entelechy` 核心包的 `engine/` 内（如 `engine/symbolic_perception/` 或 `engine/conjecture/`），通过独立语义总线只读 MathEngineResearch 的 Math-IR，**不在 MathEngineResearch 仓库**。

## 构建与测试
<!-- TODO: 只写非标准命令；AI 搜得到的通用信息不要写 -->

## 禁止与易踩坑

- **MathEngineResearch 已迁出独立**：学术轨研究子包（形式方法：λ-E-graph、证明证书、证明内核层、搜索层）已于 2026-10-21 迁至独立仓库 `ProjectsFile/MathEngineResearch`。禁止把该仓库的研究代码与 `entelechy` 核心包互相 import。
- **自然语言符号化与猜想层不进 MathEngineResearch**：自然语言符号化（12 节）与符号 AI 猜想层（14.3 节猜想层、15.3 节）归 ES 核心认知架构（`engine/` 内），不在 MathEngineResearch 仓库。MathEngineResearch 只做形式方法研究。
- **IR 规范所有权归学术轨**：Math-IR 规范（六维定义、三层分离原则、D6 schema）以 Math_notebook `探索：符号计算与形式证明.md` 与归档设计文档为规范源，由学术轨（MathEngineResearch 仓库）持有。工程轨（MathEngine `mathengine/ir/`）实现子集，不得擅自扩展核心定义，扩展需求回流学术轨评审。
- **M3-M4 学术轨承接**：λ-E-graph、完整证明证书、嵌套假设作用域栈不在工程轨（MathEngine M0-M2）排期，由学术轨 `ProjectsFile/MathEngineResearch` 承接研究。

## 项目结构（速查，详情见 WORKSPACE_GUIDE.md）

- 💻 本项目 · EntelechySystem → `./`

