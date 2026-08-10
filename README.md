# 🎵 Acoustic Analysis Agent

基于 ReAct 架构的智能音乐声学分析系统。输入自然语言指令，自动调用声学特征工具链完成多维度音乐分析。

## 🧠 架构核心

```
用户输入 "分析这首歌的音色和调性"
  ↓
┌─ ReAct 推理-行动循环（最多 5 轮）──┐
│ LLM 选工具 → 执行 → 结果回填 → 再推理 │
│ 直到 LLM 决定给出最终结论           │
└────────────────────────────────────┘
  ↓
终端输出综合分析报告
```

## 🆚 与直接对话 LLM 的差异

| 对比维度 | 纯 LLM 对话 | 本 Agent |
|---------|------------|---------|
| **分析能力** | 无法真正读取音频，只能猜测或编造 | 调用 librosa 真实计算频谱/能量/调性 |
| **结果可靠性** | 会幻觉数字（如编造 BPM、调性） | 每个数值来自确定性的信号处理算法 |
| **工具覆盖** | 无 | 10 个固定工具 + 1 个动态代码执行器 |
| **可扩展** | 依赖模型训练 | 新增特征只需加一个 tool 文件 |
| **Token 效率** | 代码生成 + 数字解读全占上下文 | 工具返回精简 JSON，附带中文语义标签 |
| **一致性** | 同一首歌问两次可能不同结论 | 同工具同输入必同输出 |
| **离线能力** | 必须联网 | 工具层纯本地计算，只有 LLM 调度需联网 |

> **本质区别**：纯 LLM 是在"猜"音乐怎么分析，本 Agent 是**真的在做信号处理**，LLM 只负责理解意图和解读结果。

## 🛠️ 工具清单（11 个）

### 频谱与音色特征
| 工具 | 功能 |
|------|------|
| `extract_spectral_centroid` | 频谱质心（声音明亮度，Hz） |
| `extract_spectral_spread` | 频谱展宽 + 平坦度（区分乐器 vs 噪音） |
| `extract_mfcc` | 13 维 MFCC 音色特征向量 |

### 动态与能量特征
| 工具 | 功能 |
|------|------|
| `extract_rms_energy` | RMS 能量曲线、动态范围（dB）、能量趋势 |
| `extract_tempo_and_beat` | BPM 速度 + 节拍检测 + 情绪分类 |
| `detect_onset` | 起音点密度（编曲复杂度、摇摆感） |

### 调性与和声特征
| 工具 | 功能 |
|------|------|
| `extract_chroma` | 12 维色度向量（和弦走向分析） |
| `detect_pitch_key` | 调性自动识别（24 调匹配，含置信度） |

### 结构与复杂度
| 工具 | 功能 |
|------|------|
| `calculate_audio_entropy` | 信息熵（频段复杂度/丰富度） |
| `compute_self_similarity` | 自相似矩阵（自动切分前奏/主歌/副歌/尾奏） |

### 动态代码执行
| 工具 | 功能 |
|------|------|
| `execute_python_code` | 沙箱执行 LLM 自生成代码（工具列表未覆盖的临时需求） |

## 🚀 快速开始

### 环境要求
- Python 3.10+
- 火山引擎 API Key（用于 LLM 调度）

### 安装

```bash
git clone https://github.com/Zhangtian-Lin/Acoustic-Analysis-Agent.git
cd Acoustic-Analysis-Agent
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# 或 .venv\Scripts\activate  # Windows

pip install -r requirements.txt
```

### 配置

创建 `.env` 文件：

```
VOLCENGINE_API_KEY="your-api-key-here"
VOLCENGINE_MODEL="your-endpoint-id"
```

### 运行

```bash
python main.py
```

将音频文件放入 `data/inputs/`，启动后在终端输入自然语言指令即可。

### 示例

```
请输入你的指令 > 帮我分析 Sweet Georgia Brown 的节奏和编曲复杂度

[ReAct 第 1/5 轮]
  [工具: extract_tempo_and_beat] BPM 为 178.5（活泼欢快），共检测到 521 个节拍

[ReAct 第 2/5 轮]
  [工具: detect_onset] 检测到 1847 个起音点，密度 5.2/秒（密集，编曲丰富）

  Sweet Georgia Brown 的 BPM 为 178.5，属于 Allegro，律动感极强。
  起音点密度 5.2/秒表明显的编曲丰富、节奏密集，典型的爵士摇摆风格。
```


## 📁 项目结构

```
Acoustic-Analysis-Agent/
├── main.py                         # 入口（3行）
├── requirements.txt                # Python 依赖
├── .env                            # API Key（不提交到 Git）
├── .gitignore
├── core/
│   ├── __init__.py
│   └── agent_loop.py               # ReAct 循环 + 工具调度
├── tools/                          # 11 个分析工具
│   ├── __init__.py
│   ├── calculate_audio_entropy.py
│   ├── compute_self_similarity.py
│   ├── detect_onset.py
│   ├── detect_pitch_key.py
│   ├── execute_python_code.py
│   ├── extract_chroma.py
│   ├── extract_mfcc.py
│   ├── extract_rms_energy.py
│   ├── extract_spectral_centroid.py
│   ├── extract_spectral_spread.py
│   └── extract_tempo_and_beat.py
├── data/inputs/                    # 音频文件存放
└── doc/
    └── diagram.md                  # 完整架构图
```

## 🛡️ 安全机制

- **5 轮上限**：ReAct 循环最多 5 轮，防止无限循环
- **失败终止**：工具返回 error 时立即终止，拒绝传播错误
- **结果截断**：动态代码 stdout 超过 2000 字符自动截断
- **零幻觉约束**：system prompt 明确禁止 LLM 编造数据

## 📄 License

MIT
