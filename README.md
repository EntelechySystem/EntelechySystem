# EntelechySystem



# 版本

> [!info] 版本
> v0.0.8_alpha
>
> 该版本起于2022年06月07日，于岳麓山下桃子湖畔。至今仍在发展中。
>
> Python 工具包名称（distribution）：**`entelechy`**（见 `pyproject.toml` 的 `name` 字段）；源码包目录为 `EntelechySystem/`。

# 简介

**生机系统**（Entelechy System，ES）。该系统是一个同时在宏观世界交互尺度、微观运作尺度、中观智能个体认知尺度互相交互的系统。总的来说，该系统是一个**通用人工智能**系统。



## 项目地址





相关笔记的仓库：

- [生机系统笔记](https://github.com/EntelechySystem/EntelechySystem_notebook.git)

相关的开发的仓库：

- [生机系统（Entelechy System，ES）](https://github.com/EntelechySystem/EntelechySystem)；

- [生机引擎（Entelechy Engine，EE）](https://github.com/EntelechySystem/EntelechyEngine);

> 后续考虑将生机引擎暂时并入升级系统。

## 数学引擎学术研究子包（MathEngineResearch）

数学引擎的**学术轨**研究子包原托管于本仓库，已于 2026-10-21 迁出为独立仓库 `ProjectsFile/MathEngineResearch`（与 MathEngine、matheshop、MathExplorer 平级）。它承接《融合符号计算与形式证明的交互式数学推导体系》设计文档的**学术化路线**，聚焦形式方法研究（λ-E-graph、证明证书、嵌套假设作用域栈、证明内核层、搜索层、分层数学库）；自然语言符号化与符号 AI 猜想层不在此，归 `entelechy` 核心 `engine/`。ES 的 engine 可以调用其形式化数学推理能力，但不依赖它。子包说明详见 [`MathEngineResearch/README.md`](../MathEngineResearch/README.md)。

数学引擎（ME）分**工程轨**与**学术轨**（已迁出本仓库），任何会话请先据此定位，勿混用名称与路径：

| 轨道 | 代码仓库 | 笔记目录（磁盘实际名） |
|---|---|---|
| 学术轨·研究（独立仓库，已迁出） | `ProjectsFile/MathEngineResearch`（原 `EntelechySystem/EntelechySystem/MathEngineResearch`） | `Math_notebook/Projects/数学引擎` |
| 工程轨·后端 | `../MathEngine` | `Engs_notebook/Projects/数学工坊`（统一工程笔记：前端+后端） |
| 工程轨·前端 | `../matheshop` | `Engs_notebook/Projects/数学工坊`（同上） |

命名消歧（易混点）：`MathEngine` = 工程后端**仓库**（非本仓库）；`数学引擎` = 跨轨**概念**，同时也是学术**笔记目录名**；`matheshop` = 前端**仓库**，其工程笔记在 **`数学工坊` 目录**（早期文档误记 `Matheshop`，磁盘无该目录）。**IR 规范所有权归本学术轨**（`Math_notebook/Projects/数学引擎/探索：符号计算与形式证明.md`），工程轨实现六维子集（D1–D4 + D5-lite + D6-lite）。完整导航与规则以各仓库根目录 `AGENTS.md` 为唯一真相源。

# 使用方法

## 快速开始（推荐：uv）

1. 准备环境：安装 [uv](https://docs.astral.sh/uv/)（Python 版本管理 + 环境管理）。

2. 一键迁移/重建环境（首次或环境漂移时）：

```bash
bash scripts/uv_migrate.sh
```

该脚本会：备份旧环境快照 → 彻底清理 `.venv` 与 `uv.lock` → 用 Python 3.14 重建 → 验证导入。国内网络缓慢时可加 `--mirror` 参数启用清华镜像。

3. 运行一个示例实验：

```bash
uv run python EntelechySystem/Experiments/EXP_test_010.py
```

该实验脚本会调用模拟器入口 `EntelechySystem/simulator.py` 中的 `simulator(config)`。

4. 修改配置：

示例实验默认读取配置目录：
- `EntelechySystem/Libraries/ConfigsLibrary/config_test`

仓库也提供工作区配置目录（常用于运行态配置）：
- `workstage/config/`

## 手动安装（不使用脚本）

```bash
uv python pin 3.14
uv sync          # 自动安装 pyproject.toml 依赖（含 RECS / scene-kit 本地可编辑依赖）
uv run python EntelechySystem/Experiments/EXP_test_010.py
```

> 需要启用 PyTorch 模型时：`uv sync --extra torch`（无 torch 时模型自动退化为 NumPy 实现）。

## 文档

- 文档索引：见 [docs/README.md](docs/README.md)
- 开发者指南：见 [docs/开发者指南.md](docs/开发者指南.md)
- 用户手册：见 [docs/用户手册.md](docs/用户手册.md)
- 开发日志：见 [docs/开发日志.md](docs/开发日志.md)
- 需求文档：见 [docs/需求文档.md](docs/需求文档.md)



# 构想篇



## 构成

生机系统（Entelechy System，ES）由四大子系统构成。

- 复杂智能体系统（Complex Intelligence System, CIS）；
- 基本概念系统（Elemental Conception System，ECS）；
- 生命周期管理系统（Life Management System，LMS）；
- 多智能体世界系统（Agents World System，AWS）；

## 生机系统之四分法

生机系统各子系统按照四分法法可以划分如下：静态的四象限与动态的四互动。

### 生机系统之四象限

生机系统之四象限通过两个维度，划分系统为四个象限，每个象限各对应一个子系统。

![总体分析框架-生机系统之总体框架-四象限.drawio](attachment/总体分析框架-生机系统之总体框架-四象限.drawio.svg)



### 生机系统之四互动

生机系统之四互动按照子系统之互动方式如下。

![总体分析框架-生机系统之总体框架-四互动.drawio](attachment/总体分析框架-生机系统之总体框架-四互动.drawio.svg)



# 相关资料

> [!reference：生机系统之子系统]
>
> - [[基本概念系统]]
> - [[档案：一类生命周期管理系统畅想]]
> - [[复杂多智能体思维认知机制运作系统]]


# 资源


### 示意图

![[总体分析框架.drawio]]

![[程序设计.drawio]]





# 灵感来源：

- 产生、整合、归纳、分析自己从过去以来至今的思考结果，继承自原有的三个项目：
  - Elemental Cognition System；
  - Life Management System；
  - Agents World System；
- 借鉴和吸收人类文明优秀的知识结晶、理论、模型、工具、框架、程序，包括且不限于：
  - 借鉴吸收现关于人工智能理论之思想和实现，包括深度学习（2022年附近）、强化学习（2022年附近）、因果推断（2022年附近）、图学习（2022年附近）、图形图像处理（2022年附近）、自然语言处理（2022年附近）、大语言模型（2023年附近）。
  - 现有许多关于数学和系统科学理论之思想，包括复杂网络（2018年之前）、最优控制（2018年之前）等、动力系统（2018年之前）、概率统计（2018年之前）等；
  - 借鉴吸收一些现有社会科学领域如：哲学领域、心理学领域、认知科学领域、语言学领域、马克思哲学思想、中国传统文化如易经等思想、侯世达之一些著作之思想、进化论思想等；
  - 借鉴一些现有应用科学领域如生理学、脑神经科学、机械工程学、系统工程学、复杂系统理论等领域知识；
  - NARS系统之一些思想（2021年附近）；
  - he4o系统之一些思想（2021年附近）；
  - 其它一些古老哲学思想；
- 借鉴和吸收各类论坛、交流群、学会的交流成果。特别鸣谢：
  - 集智俱乐部；
  - 中国通用人工智能协会官方QQ群；






