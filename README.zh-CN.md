# AGY Instinct（`v0.3.0`）

[English](README.md) | [简体中文](README.zh-CN.md)

**面向 Google Antigravity 的零依赖 4 层 SQLite 本能记忆与确定性硬护栏插件。**

AGY Instinct 让 AI 编程助手在跨项目、跨技术栈的长期协作中不再重复踩坑，同时**彻底避免 `AGENTS.md` 或领域 Markdown 手册不断膨胀**。每次进入新项目时自动为该项目创建物理隔离的独立 SQLite 记忆库；跨项目技术栈经验按领域索引在全局 SQLite 库中，并通过通用 `instinct` Skill 在动工前主动拉取完整简报，再辅以 `PreToolUse` 与 `Stop` 聊天气泡代码块双层硬护栏兜底。

---

## v0.3.0 核心升级

1. **三层触发特异性 + 单轮去重门控**：严格区分通用弱词 / 生态上下文词 / 强特征词，引入 `prompt_sig` 单轮门控根治执行中途重复刷屏，新增完工后简短报错追问的 L1 症状子层与 CJK 安全的跨技术栈冲突护栏，落盘前自动脱敏敏感字段。
2. **可选本地 Cross-Encoder 重排侧车（`C3v2_lean`）**：大幅提升口语化与零字面命中场景的召回率且几乎不增加误报（`bge-reranker-base` int8 ONNX，纯 CPU / 0 显存，本地独立进程闲置 15 分钟自动退出释放内存，Hook 侧 100% 纯标准库 fail-open 通信，支持 `instinct_cli.py reranker setup` SHA-256 校验一键安装）。
3. **Stop-gate 与安装器加固**：精准打通 L2/L3 Stop-gate 闭环，`install.py` 增加 Windows 监听目录安全原地覆盖升级，新增新规则双语症状写法引导。

---

## 为什么采用 4 层 SQLite（v0.2.0+）？

单纯往 Markdown 里堆教训一定会臃肿截断；而把所有历史教训平铺进一张表、仅靠 `PreInvocation` Top-3 关键词抽签召回，只要某个领域（如 Colab/ComfyUI、K8s、Docker）攒满 15~25 条坑，必然出现漏召回。AGY Instinct 从机制上一次性解决这些问题：

1. **4 层纯 SQLite 记忆架构（零 Markdown 臃肿）**：明确隔离运行时态、会话短期态、项目独立长期库、全局领域长期库。
2. **新项目自动独立建库**：在任意新项目目录开始对话时，自动在 `~/.gemini/config/instinct/projects/<slug>.db` 初始化独立 SQLite 数据库（位于项目 Git 目录之外，跨项目物理零泄漏）。
3. **通用 `instinct` 元技能（事前绷紧这根线）**：不针对单个领域写死 Markdown 手册，而是通过通用 `instinct` Skill 在规划、写代码或写启动/部署脚本**之前**，用 `instinct_cli.py brief` 一次性拉齐当前项目库 + 目标领域全部规则，不再靠 Top-3 撞大运。
4. **`Stop` 聊天气泡代码块硬护栏（`output_guard.py`）**：自动读取 `transcript_full.jsonl` 中当前轮回复的可执行围栏代码块，套用全部 `hard_guard` 正则扫描——即使助手把脚本直接贴在聊天正文里（没走 `write_file`/`run_command`），违规命令也无法绕过硬护栏。
5. **去噪 L1 会话上下文与预算防吞机制**：跨轮只保留清洗后的领域/技术栈词（不再把整段助手正文灌进关键词匹配导致误召回），`[HARD-GUARD]` 优先排入 900 字符预算，且只对真正注入成功的条目打已注入标记。

---

## 4 层 SQLite 记忆架构

| 层级 | 生命周期 | 物理位置 | 职责 |
| :--- | :--- | :--- | :--- |
| **L0 运行时记忆** | 单轮 / 执行态 | `session_reads`、`session_touched_files`、`pending_lessons`、`guard_events` | GateGuard 读前检查凭据、同文件返工计数、Stop-gate 闭环追踪 |
| **L1 会话短期记忆** | 单对话（7 天 TTL） | `session_context`（仅存结构化领域词）、`session_injections` | 跨轮保留当前会话的技术栈上下文，不污染无关追问 |
| **L2 项目独立长期库** | 项目级永久 | `~/.gemini/config/instinct/projects/<slug>.db` | 物理隔离存储该项目内踩过的所有坑、架构约定与项目硬护栏（`SessionStart` / 首次 `PreInvocation` 自动建库） |
| **L3 全局领域长期库** | 跨项目永久 | `~/.gemini/config/instinct/instincts.db` | 按 `domain` 索引的跨项目技术栈/系统/云端踩坑与全局正则硬护栏 |

### 5 阶段 Antigravity 生命周期管道（`hooks.json`）

| Hook 事件 | 触发时机 | 作用 |
| :--- | :--- | :--- |
| **`SessionStart`** | 新会话启动时 | 若在真实项目目录内，自动初始化 `projects/<slug>.db`；注入精简 `[INSTINCT MEMORY MAP]`（L2 项目库状态 + L3 全局领域目录 + `brief` 命令入口）。 |
| **`PreInvocation`** | 模型调用前 | 联合活跃 L2 项目库 + L3 全局库召回 Top-3（`<= 900` 字符，`[HARD-GUARD]` 优先）；命中领域规则 ≥ 4 条时弹出一次性 `[INSTINCT BRIEF]` 指针；附带跨领域预检与 `Hookify` 规则。 |
| **`PreToolUse`** | `write_file \| edit_file \| run_command` | 三级确定性门禁：① L2 + L3 正则硬护栏（首次 `deny`，二次 `ask`）；② 声明式 `Hookify` 阻断规则；③ ECC GateGuard（高危破坏命令、敏感路径、先读后改、先探后动）。 |
| **`PostToolUse`** | `read_file \| write_file \| edit_file \| run_command` | 为只读探测发放 GateGuard 凭据；环形缓冲区记录工具报错；追踪 `same_file_rework`、`complex_task`、`missing_readme`。 |
| **`Stop`** | 本轮结束（`NO_TOOL_CALL`） | ① **输出硬护栏**：扫描本轮回复中的可执行代码块防绕过；② 低磁盘告警；③ 未闭环报错/纠正/返工的单次 Stop-gate 提醒。 |

---

## 安装方式

仅依赖 **Python 3.8+**（标准库自带 SQLite FTS5），零第三方依赖，支持 Windows / macOS / Linux。

### 方式一：推荐安装脚本（一键配置 + 自动自检）

```bash
git clone https://github.com/arminkey04/agy-instinct.git
cd agy-instinct
python install.py
# macOS / Linux 可使用：
python3 install.py
```

`install.py` 会自动完成：
- 将原生插件安装到 `~/.gemini/config/plugins/agy-instinct/`；
- 探测并锁定本机可用的 Python 解释器到 `hooks.json`；
- 初始化 `~/.gemini/config/instinct/instincts.db` 与 `projects/` 目录（**绝不覆盖**已有记忆库）；
- 自动跑完单元测试 + 全部 5 个 hook 的真实 Shell 冒烟测试；
- 检测 `~/.gemini/config/hooks.json` 是否存在旧版独立配置冲突并给出提示。

常用参数：
- `--migrate-projects`：把旧版 `instincts.db` 中 `scope='project:<slug>'` 的条目无损迁移到各自独立的 `projects/<slug>.db`。
- `--import <backup.json>`：安装后导入之前导出的 JSON 记忆备份。
- `--dry-run`：仅预览目标路径，不改任何文件。
- `--uninstall`：卸载插件本体，同时**完整保留** `~/.gemini/config/instinct/` 下的全部 SQLite 数据库。

### 方式二：原生插件目录直接克隆 / Release 压缩包

仓库根目录本身即为标准 Antigravity 原生插件（`plugin.json` 与 `hooks.json` 位于根目录）：

```bash
git clone https://github.com/arminkey04/agy-instinct.git ~/.gemini/config/plugins/agy-instinct
```

或从 [GitHub Releases](https://github.com/arminkey04/agy-instinct/releases) 下载 `agy-instinct-v0.3.0.zip`，解压后执行 `python install.py`。

> **提示**：新增的 `SessionStart` hook 与新发现的 `instinct` Skill 会在你下一次新开会话（或重加载插件）后生效。

---

## 常用 CLI 命令（`instinct_cli.py`）

以插件默认安装路径 `CLI=~/.gemini/config/plugins/agy-instinct/instinct/instinct_cli.py` 为例：

```bash
# 1. 动工前一次性拉取 L2 项目库 + L3 目标领域全部规则（不靠 Top-3 抽签）
python -X utf8 "$CLI" brief --workspace "/path/to/repo" --topics "colab,comfyui"

# 2. 查看全局所有领域目录 + 全部独立项目库
python -X utf8 "$CLI" domains

# 3. 往指定项目的独立 L2 库写入一条踩坑教训
python -X utf8 "$CLI" add --project "my-app" --id "my-app-port-8081" \
  --domain "backend" --triggers "port,server" \
  --action "my-app 必须监听 8081，8080 已被 sidecar 占用。" \
  --confidence 0.90

# 4. 写入一条全局确定性硬护栏（PreToolUse 与 Stop 聊天气泡代码块双向生效）
python -X utf8 "$CLI" add --scope global --domain "comfyui" \
  --id "comfyui-tunnel-cors" --triggers "ComfyUI,cloudflared,tunnel,403" \
  --action "通过隧道暴露 ComfyUI 时必须传 --enable-cors-header，否则返回 403。" \
  --confidence 0.95 --hard-guard \
  --guard-tools "write_file,edit_file,run_command" --guard-ext ".sh,.py,.bash" \
  --guard-regex '(?s)(?:cloudflared.{0,4000}main\.py|main\.py.{0,4000}cloudflared)' \
  --guard-allow-regex "--enable-cors-header"

# 5. 将成熟的项目教训升格为全局 L3 规则
python -X utf8 "$CLI" promote "my-app-port-8081" --from-project "my-app"

# 6. 全库体检（校验全局库 + 全部 projects/*.db + FTS5 + 正则 + hooks.json）
python -X utf8 "$CLI" doctor

# 7. 备份与恢复（导入时自动把 project:* 路由回对应的 projects/<slug>.db）
python -X utf8 "$CLI" export > backup.json
python -X utf8 "$CLI" import backup.json --skip-existing

# 8. 可选本地 Cross-Encoder 重排侧车（增强口语召回与降噪；未启用/超时自动 fail-open 退回零依赖）
python -X utf8 "$CLI" reranker setup --model-dir "/path/to/bge-reranker-base" --mirror hf-mirror
python -X utf8 "$CLI" reranker smoke
python -X utf8 "$CLI" reranker status
python -X utf8 "$CLI" reranker disable
```

---

## 目录结构

```text
agy-instinct/
├── plugin.json               # Antigravity 原生插件清单（v0.3.0）
├── hooks.json                # 5 阶段生命周期 Hook（SessionStart / PreInvocation / PreToolUse / PostToolUse / Stop）
├── install.py                # 跨平台一键安装 / 升级 / 卸载 + 自检脚本
├── assets/logo.svg           # 插件图标
├── rules/AGENTS.md           # 极简常驻规则（纯 SQLite + 事前拉 brief）
├── skills/instinct/SKILL.md  # 通用 4 层记忆协议 Skill（不硬编码任何具体领域）
├── instinct/
│   ├── store.py              # SQLite + FTS5 核心存储（支持 INSTINCT_DB_PATH 环境变量）
│   ├── project_store.py      # L2/L3 多库路由、新项目自动建库、迁移与 brief 生成器
│   ├── reflex.py             # 5 阶段纯函数 Hook 处理器
│   ├── output_guard.py       # Transcript 尾部读取与聊天气泡代码块硬护栏扫描器
│   ├── gateguard.py          # ECC GateGuard 事实强制门禁
│   ├── hookify.py            # 声明式 hookify.*.local.md 规则加载器
│   ├── instinct_hook.py      # Fail-open 标准输入输出 Hook 入口
│   ├── semantic_recall.py    # 可选两阶段 BM25/症状本体 + Cross-Encoder 精排门控（纯标准库）
│   ├── reranker_client.py    # 纯标准库 fail-open IPC 客户端与 SHA-256 模型安装器
│   ├── reranker_daemon.py    # 独立本地 ONNX Cross-Encoder 侧车进程（空闲自退、0 显存）
│   ├── instinct_cli.py       # 运维与 Skill 命令行工具
│   └── test_instinct.py      # 隔离单元测试与协议测试套件
├── README.md                 # 英文说明文档
├── README.zh-CN.md           # 中文说明文档
└── LICENSE                   # MIT + NO CLAUDE 协议（MITNC-1.0）
```

## 开源协议

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)（`SPDX-License-Identifier: LicenseRef-MITNC-1.0`）
