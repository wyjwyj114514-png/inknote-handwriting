# InkNote（墨迹质感手写引擎）

[English](README.md) | **简体中文**

将纯文本、行内/独立 LaTeX 公式和 Markdown 表格直接渲染为具有 **0.5–0.7 mm 真实中性笔墨迹与 300 DPI 未涂布纸张质感** 的手写 PDF。无需用户手写采字表，开箱即用。

> 适用于电子笔记归档、手写排版研究、合成视觉数据集生成与个性化打印。

## 核心亮点

- **物理级纸墨合成（`ink_paper.py`）**：合成 300 DPI 四尺度未涂布纸纹（纸浆云纹 + 各向异性短纤维 + 纸面微齿 + 微侧光浮雕 + 柔和光照渐变），叠加毛细纸纤维边缘渗墨、距离变换积墨与碳黑冷墨正片叠底。
- **统一 0.5–0.7 mm 中性笔宽 + 词组节奏**：亚像素椭圆加粗搭配背景间隙中心线保护，密笔画汉字与小下标加粗后依然通透不糊死；内置词组切分与自然微斜漂移，避免单字等距的印刷感。
- **真实学生手写中文默认字体（`v0.2.0`）**：默认随仓搭载 `JasonHandwriting8p.ttf`（清松手写体 8p，日常中性笔风，`--style casual`）与 `LongCang-Regular.ttf`（龙藏体，行书连笔风，`--style cursive` 且作生僻字手写兜底），双字库联合覆盖 **GB2312 100%（6,763 / 6,763）**，绝不掉回印刷体系统字体。
- **真人手写英数与公式（`natural_math.py`）**：采用 SIL OFL 1.1 真人手写体（`NothingYouCouldDo-Regular.ttf`）搭配自然单笔 `1`、变径压感分数线、根号与高括号；希腊字母与数学符号支持跨平台参数化笔顺兜底（`pen_strokes.py`），macOS / Linux 同样开箱即用。
- **自适应有机括号 & 压感手绘标点**：括号根据内部内容（中文/小写字母/数字）自适应高度并微变；逗号、冒号、分号、实心点全部用变径压感笔触实时绘制，告别静态字体字模感。
- **自动 Markdown 解析 & 少用句号直接用点**：自动处理 `#` 标题、`**加粗**`、`` `代码` ``、`- ` 列表、`>` 引用与 `$$...$$` 独立公式（可用 `--no-markdown` 关闭）；默认清除机械空心圆圈句号 `。`，算式行末/小标题/单句条末自然省略，仅在必要停顿处保留稀疏实心点 `.`。
- **通用无校徽底板 & 自定义纸张**：内置 `homework`、`lab`、`lined`、`blank` 四种通用模板，也支持 `--paper-template` 接入自己拍摄的空白纸照片。
- **内置 Agent Skill**：附带 `skills/inknote-handwriting/SKILL.md`，方便 Codex / Claude Code / Antigravity 一键安装调用。

## 效果预览

| 300 DPI 局部放大：纸纹、墨迹、公式、括号与手绘标点 |
| :---: |
| ![局部细节预览](examples/preview/closeup_ink_math_punct.png) |

| 通用作业纸（`--profile homework`） | 通用实验报告纸（`--profile lab`） |
| :---: | :---: |
| ![作业纸预览](examples/preview/page_homework.png) | ![实验报告预览](examples/preview/page_lab.png) |

## 安装

环境要求：Python 3.9+。

```bash
# 一行命令直接从 GitHub 安装
pip install git+https://github.com/wyjwyj114514-png/inknote-handwriting.git

# 或克隆本地开发安装
git clone https://github.com/wyjwyj114514-png/inknote-handwriting.git
cd inknote-handwriting
pip install -e .
inknote info
```

## 快速上手

```bash
# 渲染示例为通用作业纸（默认 --style casual 真实中性笔 + 300 DPI 纸墨质感）
inknote render -i examples/demo_notes.txt -o out/homework.pdf --profile homework

# 切换内置行书连笔手写风格
inknote render -i examples/demo_notes.txt -o out/cursive.pdf --profile homework --style cursive

# 渲染为通用实验报告纸
inknote render -i examples/demo_notes.txt -o out/lab.pdf --profile lab

# 渲染为纯白未涂布纸（或加 --mode flat 输出平坦暖纸底）
inknote render -i examples/demo_notes.txt -o out/blank.pdf --profile blank

# 替换为任意本地中文字体 / 自定义实拍空白纸底板
inknote render -i notes.txt -o out/custom.pdf \
  --cn-font /path/to/your_font.ttf \
  --paper-template /path/to/your_paper.jpg

# 量化检测各页墨深与笔宽（150 DPI）
inknote audit out/homework.pdf

# 多份 PDF 合订（附书签 + 逐页像素 SHA-256 校验）
inknote merge out/part1.pdf out/part2.pdf -o out/merged.pdf --title "笔记合订版"
```

## 标记语法速查

| 语法 | 说明 |
| :--- | :--- |
| `[META: 科目=...\|班级=...\|姓名=...\|编号=...]` | 填写页眉字段（`lab` 支持 `实验名称`、`学号`、`日期` 等） |
| `$...$` | 行内手写公式 |
| `[EQ: LaTeX \| (1)]` | 独立公式与右侧手写编号 |
| `\| 列1 \| 列2 \|` | 手绘表格（单元格内支持 `$...$`） |
| `[FIG:relative/path.png\|8]` | 插入透明底插图并预留 8 行 |
| `{错词\|新词}` | 自然斜线划改 |
| `[分页]` 或 `[PAGEBREAK]` | 手动换页 |

## 授权协议与字体

- **代码**：MIT License（见 [LICENSE](LICENSE)）
- **随仓字体**（`src/inknote/assets/fonts/`，详见 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)）：
  - `JasonHandwriting8p.ttf` — SIL Open Font License 1.1（默认 `--style casual`）
  - `LongCang-Regular.ttf` — SIL Open Font License 1.1（`--style cursive` 及 GB2312 手写兜底）
  - `NothingYouCouldDo-Regular.ttf` — SIL Open Font License 1.1（英数与数学运算符）

如需其他手写风格，通过 `--cn-font` / `--latin-font` 传入任意本地 `.ttf` / `.otf` 即可。

## Agent Skill 安装

将 `skills/inknote-handwriting/` 复制到你的 Agent 技能目录（如 `~/.agents/skills/` 或项目 `.agents/skills/`）即可直接触发使用。注意：AI 必须实跑 `inknote render`（300 DPI 纸墨质感 PDF 单页通常约 **1–2 MB**；若生成的 PDF 只有 ~150 KB，说明绕开了 InkNote 退回了矢量/系统印刷字体）。

## 测试

```bash
python -m unittest discover -s tests -v
```
