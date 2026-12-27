# ADHD 兴趣重拾 Agent 平台

面向成年后确诊 ADHD 的大学生。学生可以用几句话记下最近在做的事、当时的感受，或者一次没能开始的尝试。系统按活动整理经历，保留中断前的进度，结合本人认可的画像和当前状态，给出继续、换种方式或先暂停的选择。

这是一个可在本地运行的 **FastAPI 后端原型**。默认离线演示，无需模型密钥。前端、手表直连和登录鉴权尚未实现。请用虚构数据演示。系统不提供诊断、治疗、药物建议或心理风险识别。

## 快速启动

以下命令在含有 `requirements.txt` 的项目目录运行，使用 Windows PowerShell。项目已在 Python 3.9 环境验证。首次安装时创建虚拟环境，已有 `.venv` 可跳过第一行。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
$env:LLM_ENABLED = "false"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

打开 [接口文档](http://127.0.0.1:8000/docs) 或 [健康检查](http://127.0.0.1:8000/health)。本地演示时应看到 `status` 为 `ok`、`llm_enabled` 为 `false`。只需运行服务时可安装 `requirements.txt`。

## 跑一次三天的吉他记录

保持服务运行，在第二个 PowerShell 窗口复制执行下面的示例。每次执行会创建一个独立的演示用户。先保存笔记再按编号分析，便于失败后重试。

```powershell
$base = "http://127.0.0.1:8000"
$user = "demo-" + [guid]::NewGuid().ToString("N")
function Send-DemoRequest($route, $payload) {
    $json = $payload | ConvertTo-Json -Depth 5 -Compress
    Invoke-RestMethod -Uri "$base$route" -Method Post -ContentType "application/json; charset=utf-8" -Body ([Text.Encoding]::UTF8.GetBytes($json))
}

$notes = @(
    @{ day = "01"; text = "今天开始学吉他。" }
    @{ day = "02"; text = "今天决定放弃吉他。" }
    @{ day = "03"; text = "又想学吉他了，但没拿琴。" }
)
foreach ($item in $notes) {
    $note = Send-DemoRequest "/notes" @{
        user_id = $user
        content = $item.text
        occurred_at = "2026-12-$($item.day)T20:00:00+08:00"
    }
    $run = Send-DemoRequest "/analyze" @{ user_id = $user; note_id = $note.id }
}
$map = Invoke-RestMethod "$base/interests/$user"
$map.activities[0].timeline | Format-Table occurred_at, kind, evidence
$map.activities[0] | Format-Table name, latest_kind, last_observed_kind
$run.recovery.options | Format-Table title, estimated_minutes
Send-DemoRequest "/feedback" @{
    user_id = $user
    run_id = $run.run_id
    selected_action = "pause"
    completed = $false
    reason = "今天先休息"
} | Format-List status
```

演示模式会在 **兴趣 → 音乐 → 吉他学习** 下生成一条时间线。

| 日期 | 原文 | 事件类型 |
| --- | --- | --- |
| 12 月 1 日 | 今天开始学吉他。 | `start` 开始 |
| 12 月 2 日 | 今天决定放弃吉他。 | `stop` 停止 |
| 12 月 3 日 | 又想学吉他了，但没拿琴。 | `desire` 产生意愿 |

第三天的 `latest_kind` 是 `desire`，`last_observed_kind` 仍为 `stop`。等学生明确记录再次练习，系统才有恢复行动的依据。最后的 `status = saved` 表示反馈已保存。目前反馈可供后续分析，尚未用于自动调整推荐。

## 一篇笔记如何变成建议

```text
Note → 事件提取 → 分类与活动时间线 → COM-B / CBT-ABC
                         │                │
                         └── 近 30 天更新 ──┘
                                  ↓
                    个性、执行功能、支持偏好
                        各自起草并复核
                                  ↓
             长期画像和近期记录 + 当下状态及授权穿戴摘要
                                  ↓
                      可选的恢复建议 → 反馈保存
```

| 模块 | 职责与边界 | 主要实现 |
| --- | --- | --- |
| 事件提取 | 将一篇笔记拆成多个事件，保留发生时间、描述和原文。一次开始、一次停止和一次意愿各有独立的 `event_id`。 | [events.py](app/events.py) |
| 分类与时间线 | 分类 Agent 选择分区和具体活动。程序校验归属、分配 `interest_id`、去重和排序。同一活动可以有多个事件。 | [classification.py](app/classification.py) · [interest_map.py](app/interest_map.py) |
| 活动分析 | COM-B 从同一活动的历史整理能力、机会和动机线索。CBT-ABC 按新增事件区分情境、想法、情绪、行为与结果。 | [map_analysis.py](app/map_analysis.py) |
| 人物画像 | 三个 Agent 分别参考大五人格、Barkley 执行功能模型、自我决定理论，描述个性、能力和支持偏好。各自复核原文与反例，不能反向更改地图。 | [profile_workflow.py](app/profile_workflow.py) · [profile_memory.py](app/profile_memory.py) |
| 兴趣恢复 | 结合本篇涉及的活动、长期画像和最多 30 篇先前笔记整理长期背景，再结合当下精力、时间和可选穿戴摘要提出行动选项。 | [workflow.py](app/workflow.py) · [agents.py](app/agents.py) |

**分类按活动目的决定。** 自学吉他进入兴趣／音乐，排练比赛曲目进入工作／竞赛，普通吉他课作业进入工作／其他。两边的“其他”各自独立。归属不清的事件进入 `pending`，目前只支持查看，不参与活动分析或画像举证。

| 一级分区 | 固定二级分类 |
| --- | --- |
| 兴趣 | 音乐、体育、文学、其他 |
| 工作 | 考试、科研、竞赛、其他 |

**画像的 30 天按时间计算。** 以本篇笔记时间为截止点，向前取 30 天内有记录更新的活动及窗口内原文。一天可以写多篇，长时间没写仅表示缺少记录。画像先保留待观察的 `candidates`，经本人确认或满足跨日独立证据条件后进入 `portrait`。压力反应需要本人确认。引文可定位不代表推断完全正确，用户可逐条修订。

更多规则见 [Agent 提示词与通信协议](docs/PROMPTS_AND_PROTOCOL.md)。LangGraph 编排并行画像分支，PydanticAI 负责结构化模型调用，依赖来源见 [第三方依赖](docs/THIRD_PARTY.md)。

## 目录与数据

| 位置 | 内容 |
| --- | --- |
| [app/](app/) | 服务代码。从 [main.py](app/main.py) 查看接口，从 [workflow.py](app/workflow.py) 查看当前流程。 |
| [scripts/](scripts/) | 当前流程的演示和回放入口，以及共用的样本读取、响应缓存。 |
| [tests/](tests/) | 离线测试。测试不依赖以前生成的报告。 |
| [tests/fixtures/](tests/fixtures/) | 仅保留 [30 天 30 篇虚构笔记](tests/fixtures/student_notes_30d.json)。 |
| [docs/](docs/) | Agent 通信协议与第三方依赖说明。 |
| `data/app.db` | 默认 SQLite 运行库，保存笔记、地图、画像、穿戴摘要、分析和反馈。可用 `DATABASE_PATH` 指定独立库。 |
| `artifacts/` | 按需生成的测试临时库、模型缓存及回放结果。清理结果时保留 `tests/fixtures/` 和运行库。 |

## 接口速查

完整字段和约束以运行中的 [Swagger UI](http://127.0.0.1:8000/docs) 为准。

| 方法与路径 | 用途 |
| --- | --- |
| `GET /health` | 检查服务、模型启用状态和数据库路径。不会探测远端模型是否可用。 |
| `POST /notes` | 保存笔记并返回 `id`。建议用带时区的 `occurred_at`。 |
| `POST /analyze` | 提交 `user_id` 和 `note_id` 执行完整分析，或用 `content` 创建新笔记。返回本篇事件、相关活动、画像、建议和 `run_id`。 |
| `GET /interests/{user_id}` | 读取完整分类表、活动时间线、分析与待确认事件。 |
| `POST /profiles/{user_id}/update` | 提交 `note_id`，更新地图和画像，跳过恢复建议。 |
| `GET /profiles/{user_id}` | 查看当前版本、候选和长期画像。 |
| `POST /profiles/{user_id}/review` | 按版本与条目编号确认、修改、删除或处理分歧。示例见[修订协议](docs/PROMPTS_AND_PROTOCOL.md)。 |
| `POST /wearables/summaries` | 保存本人同意的设备摘要，返回可用于分析的编号。 |
| `GET /runs/{run_id}` | 查询一次完整分析的保存结果。 |
| `POST /feedback` | 记录选择、是否完成、主观帮助程度和原因。 |

### 穿戴设备

[wearables.py](app/wearables.py) 预留适配接口。客户端需自行采集并汇总数据，提供来源设备、时间、质量及相对基线的睡眠、活动或心率变化。用户授权后传入 `consented=true`，分析时使用同一用户的 `wearable_summary_id`，也可直接附带 `wearable_summary`。摘要可供 COM-B 和当下状态评估参考，不能取代用户的主观感受。没有设备也可以运行。

## 模型配置与失败处理

默认离线演示使用有限的词表和规则。COM-B 与 ABC 只显示来源及缺失说明，画像可能为空。演示与模型模式分别存储地图和画像，原始笔记仍可能共用同一运行库。需要完全隔离时请指定不同的 `DATABASE_PATH`。

启用模型时，先复制 [.env.example](.env.example) 为 `.env`，已有配置请直接编辑。停止演示服务，在新终端启动，避免前面设置的 `$env:LLM_ENABLED` 覆盖文件配置。设置 `LLM_ENABLED=true`，再选一组配置。

| 服务 | 配置 |
| --- | --- |
| DeepSeek 或兼容 Chat Completions 的本地服务 | `WIRE_API=chat`，配置 `DEEPSEEK_BASE_URL`、`DEEPSEEK_API_KEY` 和 `MODEL_NAME`。本地模型需支持结构化输出。 |
| 兼容 Responses API 的服务 | `WIRE_API=responses`，配置 `OPENAI_BASE_URL`、`OPENAI_API_KEY` 和 `MODEL_NAME`。从环境与 `.env` 移除优先级更高的两个 `DEEPSEEK_*` 地址和密钥变量。 |

不要提交密钥或使用真实健康记录做演示。使用外部模型时，笔记原文、相关画像和已授权摘要可能发送给服务商，并产生费用。

| 现象 | 如何处理 |
| --- | --- |
| 返回 `503` | 事件提取、分类或地图分析未完成，本轮地图未提交。检查密钥、服务地址与模型能力，用已保存的 `note_id` 重试。 |
| 分析状态为 `partial` | 地图已保存，画像更新失败。重试同一篇笔记时会复用时间线。 |
| 返回 `409` | 地图或画像版本已更新。先读取最新版本，再提交修改。 |
| `inference_mode = demo_fallback` | 该项为演示规则输出。长期背景、当前状态和恢复建议在模型不可用时可单独回退，需检查各自的标记。 |

同一个 `note_id` 不会重复追加事件或重复提交已完成的画像更新。再次调用完整分析仍会产生新的运行记录。直接重复发送 `content` 会创建新笔记。

## 测试与回放

演示和回放共用 [30 天 30 篇虚构笔记](tests/fixtures/student_notes_30d.json)。其中 16 天有记录，10 天写了多篇，最长连续 3 天未写。样本包含跨日续做和有意愿却未行动的情况，仅用于验证程序行为。

### 离线测试

```powershell
New-Item -ItemType Directory -Path artifacts -Force | Out-Null
$run = "artifacts/test-$([guid]::NewGuid())"
.\.venv\Scripts\python.exe -B -m pytest -q -p no:cacheprovider --basetemp=$run
```

[当前流程测试](tests/test_module_exchange.py)包含 30 天离线样本、重试去重、补记排序和单向画像复核。想用第一篇笔记和模拟穿戴摘要查看单次分析，可在离线模式下运行 `.\.venv\Scripts\python.exe scripts/demo.py`。该脚本向配置的数据库写入演示记录。

### 当前流程的模型回放

**下面的回放脚本会主动启用模型调用。** 即使服务默认离线，配置有效密钥后仍可能产生费用。未配置可用密钥时脚本停止。

```powershell
.\.venv\Scripts\python.exe scripts/module_exchange_replay.py --limit 20
```

处理 30 天样本的前 20 篇。改为 `--limit 30` 可在同一目录续跑剩余笔记。默认目录 `artifacts/interest_map_30d_v2/` 包含 `result.json`、`replay.sqlite3` 和 `cache/`。更换模型、提示词或样本后，请用 `--output-dir` 指定新目录，避免跳过旧报告中已完成的笔记。
