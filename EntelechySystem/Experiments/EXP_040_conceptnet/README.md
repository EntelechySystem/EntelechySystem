# EXP_040 · ConceptNet 手工概念网探索（工程侧）

> **性质**：本项是 `explore/` 下的**探索项**，不是 `experiments/` 下的实验。
> 无预设流程、无固定终点、产物是长期资产。编号 `EXP_040` 保留不变。
>
> **本目录只放脚本。** 节点在 iCloud vault `ES_ConceptNet_20261106_010`（相当于「宝宝的大脑」）。
> 计划、会议记录、流水账在笔记区 `ES_notebook/Projects/生机系统/explore/EXP_040_词典分解概念网/`。

## 三方分离

| 内容 | 位置 |
| --- | --- |
| **节点**（宝宝大脑里的东西） | iCloud vault `ES_ConceptNet_20261106_010/01_节点/` |
| **妈妈日记**（感性流水账） | 笔记区 `.../EXP_040_词典分解概念网/records/` |
| **爸爸日志**（理性结构化测量） | 笔记区 `.../EXP_040_词典分解概念网/db/conceptnet.db` |
| **脚本** | 本目录 |

**为什么流水账不进 vault**：vault 是「婴儿的大脑」，大脑里只能有婴儿知道的东西；
关于婴儿的记录都在外面。

**为什么 db 不进 vault**：同理，且 sqlite 在 iCloud 下有同步损坏风险。

## 核心纪律

> **数据库只存「关于网的测量」，不存「网的内容」。**

节点与边的唯一真相在 vault 的 Markdown 里。库里若另存一份节点，就是双真相源——
手改 md 后忘跑同步，从此永久漂移。

所以库里只有两张表：

| 表 | 存什么 |
| --- | --- |
| `批次` | 日期 · 序号 · 标题 · 备注 |
| `测量` | 节点数 · 边数 · 孤儿数 · 未解析数 · 待补数 · 闭合率 · 边均节点 |

## 用法

```bash
cd /Users/ethan/CoreFiles/ProjectsFile/EntelechySystem

# 1. 初始化库
python -m EntelechySystem.Experiments.EXP_040_conceptnet.scripts.cn_db init

# 2. 开一批
python -m EntelechySystem.Experiments.EXP_040_conceptnet.scripts.cn_db \
  new-batch --seq 010 --label "第一批·水" --note "水→凉/流/喝"

# 3. 扫描 vault 并记录测量
python -m EntelechySystem.Experiments.EXP_040_conceptnet.scripts.cn_db scan --batch 1

# 4. 看曲线
python -m EntelechySystem.Experiments.EXP_040_conceptnet.scripts.cn_db report
```

## 测量项的含义

| 项 | 含义 | 为什么值得记 |
| --- | --- | --- |
| 节点数 | 网里有多少个原子 | 婴儿的「词汇量」 |
| 边数 | 网内链接总数 | 网的密度 |
| **孤儿数** | 入度为 0 的节点 | 「加了但没人引用」= 可能不是原子 |
| **未解析目标数** | 指向未建节点的双链数 | **自举欠下的债**，越大说明越依赖未解释的东西 |
| **闭合率** | (节点数 − 孤儿数) / 节点数 | 网的自洽程度 |
| 边均节点 | 边数 / 节点数 | 平均每个节点连了几条 |

**未解析目标数**是本项最关键的指标——它直接量化「还有多少东西没被解释」。
