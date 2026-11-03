# AgentsWorldSystem 项目指令（canonical）

<!-- aoc:agents-skeleton 请补充本项目专有规则后删除本行 -->

> 本文件是本项目 AI 指令的唯一正文源；CLAUDE.md、.github/copilot-instructions.md 为薄转发壳。
> 详细多根工作区导航见同目录 WORKSPACE_GUIDE.md。

## 身份与写边界（本文件适用范围）

- **本文件适用根**：`/Users/ethan/CoreFiles/ProjectsFile/AgentsWorldSystem`（绝对路径，唯一）。多根工作区里其他根的指令文件不适用于本根。
- **根清单真源**：`AgentsWorldSystem.code-workspace`（VSCode 为真源）；工作区增删根后须同步本节，勿凭记忆改。
- **本根可写**：本仓库根目录内的全部内容（源码、`docs/`、配置）；以及下列对应笔记区。
- **对应笔记区（可写）**：
  - 笔记：多智能体世界系统（本仓落点） → `/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/ES_notebook/Projects/多智能体世界系统`
- **依赖（同联合体成员，可直接改；默认改不改见 UHW AGENTS.md §0 · 4.5）**：
  - 笔记：ES_notebook（所属工作区 ES，UHW 态势指针在其根） → `/Users/ethan/Library/Mobile Documents/iCloud~md~obsidian/Documents/ES_notebook`
- **禁止写入**：任何未在本节列出的兄弟根；禁止按文档正文出现频次推断归属。
- **归属判据**：笔记项目的工程仓库以其 `_docs-mirror/<仓库名>/` 目录名为准，远程一律取 `git config --get remote.origin.url`（UHW 唯一总设计 §9.16）。

## 联合体态势（UHW）

本仓是 **UHW 联合体**（`union-hub-workspace`）工作区 **ES 生机系统** 的成员。

**开工前先读**所属工作区笔记库根部的 `ES_notebook/_uhw-view/README.md`，顺指针读
`union-hub-workspace/index/工作区/EntelechySystem.md`，即得：ES 成员 · 我消费谁 · 谁消费我 · 关联工作区协同动态。

- **同组直接联动**：对端是本工作区 folder，或在本视图的依赖边 / 依赖族 / 联合项目成员集内 → **直接改**（本仓 + 受影响组员仓一次改完、同轮验证），**不发信**。
- **邮箱仅兜底**（白名单四类）：① 对端不在本联合体 ② 对端当前不可写 ③ 事件性通告（只需知晓）④ 决策请求（回决策席）。
- 判据全文：`design/design-全链联动架构-20261008-001 · UHW 唯一总设计.md` **§十**。

## 项目概述
<!-- TODO: 一到两句说明本项目是什么、技术栈、入口 -->

## 构建与测试
<!-- TODO: 只写非标准命令；AI 搜得到的通用信息不要写 -->

## 禁止与易踩坑
<!-- TODO: 禁改目录、易踩坑、通用性红线等 -->

## 项目结构（速查，详情见 WORKSPACE_GUIDE.md）

- 💻 本项目 · AgentsWorldSystem → `./`

