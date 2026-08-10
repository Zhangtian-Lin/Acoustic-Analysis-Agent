# core/agent_loop.py

import os
import sys
import json
from dotenv import load_dotenv
from openai import OpenAI
import glob

# 导入工具
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.calculate_audio_entropy import calculate_audio_entropy
from tools.extract_spectral_centroid import extract_spectral_centroid
from tools.extract_chroma import extract_chroma
from tools.extract_spectral_spread import extract_spectral_spread
from tools.extract_mfcc import extract_mfcc
from tools.extract_rms_energy import extract_rms_energy
from tools.extract_tempo_and_beat import extract_tempo_and_beat
from tools.detect_onset import detect_onset
from tools.detect_pitch_key import detect_pitch_key
from tools.compute_self_similarity import compute_self_similarity


def get_audio_files(data_dir="data/inputs"):
    """扫描 data/inputs 下的音频文件，返回 {文件名: 完整路径} 字典"""
    audio_exts = ("*.mp3", "*.wav", "*.m4a", "*.flac", "*.ogg")
    files = {}
    for ext in audio_exts:
        for f in glob.glob(os.path.join(data_dir, ext)):
            files[os.path.basename(f)] = f
    return files


def resolve_path(user_given, audio_files):
    """
    智能解析路径：
    - 如果是完整路径且存在 → 直接用
    - 如果在 audio_files 里找到 → 返回 data/inputs/ 下的完整路径
    - 都不行 → 原样返回，让工具函数报错
    """
    if os.path.isabs(user_given) and os.path.exists(user_given):
        return user_given

    # 尝试直接匹配文件名
    if user_given in audio_files:
        return audio_files[user_given]

    # 尝试模糊匹配，优先 mp3/wav 格式
    candidates = [(name, path) for name, path in audio_files.items()
                  if user_given.lower() in name.lower()]
    candidates.sort(key=lambda x: (not x[0].lower().endswith(('.mp3', '.wav')), x[0]))
    if candidates:
        return candidates[0][1]

    # 兜底：默认在 data/inputs 下找
    fallback = os.path.join("data", "inputs", user_given)
    if os.path.exists(fallback):
        return fallback

    return user_given  # 实在找不到，原样返回让工具报错

def create_client():
    load_dotenv()
    api_key = os.getenv("VOLCENGINE_API_KEY")
    model = os.getenv("VOLCENGINE_MODEL", "ep-20260807163513-kff54")
    client = OpenAI(
        api_key=api_key,
        base_url="https://ark.cn-beijing.volces.com/api/v3",
        timeout=60.0,                     # ← 加这行，60 秒超时
        max_retries=2                     # ← 再加这个，自动重试 2 次
    )
    return client, model


def get_system_prompt(audio_files):
    """返回完整的 system prompt"""
    if audio_files:
        file_list = "\n".join([f"  - {name}" for name in audio_files.keys()])
    else:
        file_list = "  （无可用音频文件）"
    return f"""你是一个专业的音乐声学分析 Agent，具备以下 10 个声学分析工具：

【频谱与音色特征】
1. tool_name: "extract_spectral_centroid" (参数: file_path) -> 计算频谱质心（声音明亮度）
2. tool_name: "extract_spectral_spread" (参数: file_path) -> 计算频谱展宽和平坦度（区分乐器 vs 噪音）
3. tool_name: "extract_mfcc" (参数: file_path) -> 提取 13 维 MFCC 特征（分辨乐器音色差异）

【动态与能量特征】
4. tool_name: "extract_rms_energy" (参数: file_path) -> 提取 RMS 能量曲线（音量起伏与动态范围）
5. tool_name: "extract_tempo_and_beat" (参数: file_path) -> 检测 BPM 速度与节拍位置
6. tool_name: "detect_onset" (参数: file_path) -> 检测起音点密度（编曲复杂度、摇摆感）

【调性与和声特征】
7. tool_name: "extract_chroma" (参数: file_path) -> 提取色度向量（分析音高分布与和弦特征）
8. tool_name: "detect_pitch_key" (参数: file_path) -> 自动识别调性（如 C大调 / A小调）

【结构与复杂度特征】
9. tool_name: "calculate_audio_entropy" (参数: file_path) -> 计算信息熵（频段复杂度/丰富度）
10. tool_name: "compute_self_similarity" (参数: file_path) -> 分析音乐结构（自动切分前奏/主歌/副歌/尾奏）

当前可用的音频文件：
{file_list}

规则：
1. 每次只输出 JSON 格式，包含 'action' 和 'params'。
2. 根据用户的自然语言需求，精准挑选对应的工具名（必须用上面列出的 tool_name）。
3. file_path 只需要填文件名即可，系统会自动找到完整路径。
4. 最终回复时，'action' 填 'reply'，'params' 填 {{'message': '最终结论文本'}}。"""



def run():
    """启动 Agent 主循环"""
    client, model = create_client()
    
    AVAILABLE_TOOLS = {
        "calculate_audio_entropy": calculate_audio_entropy,
        "extract_spectral_centroid": extract_spectral_centroid,
        "extract_chroma": extract_chroma,
        "extract_spectral_spread": extract_spectral_spread,
        "extract_mfcc": extract_mfcc,
        "extract_rms_energy": extract_rms_energy,
        "extract_tempo_and_beat": extract_tempo_and_beat,
        "detect_onset": detect_onset,
        "detect_pitch_key": detect_pitch_key,
        "compute_self_similarity": compute_self_similarity
    }
    # 扫描音频文件
    audio_files = get_audio_files()
    if not audio_files:
        print("  警告: data/inputs 下未找到音频文件")
    
    print("===   声学分析 Agent 大脑已就绪 ===")
    
    messages = [
    {"role": "system", "content": get_system_prompt(audio_files)}
    ]


    while True:
        user_text = input("\n  请输入你的指令 (输入 q 退出) > ")
        if user_text.lower() in ['q', 'exit']:
            break
        if not user_text.strip():
            continue

        messages.append({"role": "user", "content": user_text})

        # 只调一次 API（修掉 Bug #2 重复调用）
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=0.0
        )
        raw_output = response.choices[0].message.content

        try:
            messages.append({"role": "assistant", "content": raw_output})
            print(f"\n  [DEBUG] LLM 原始输出: {raw_output}")


            # 清洗 markdown 标签
            cleaned = raw_output.strip()
            if cleaned.startswith("```json"):
                cleaned = cleaned[7:]
            if cleaned.startswith("```"):
                cleaned = cleaned[3:]
            if cleaned.endswith("```"):
                cleaned = cleaned[:-3]
            cleaned = cleaned.strip()

            data = json.loads(cleaned)
            action = data.get("action")
            params = data.get("params", {})

            if action == "reply":
                print(f"\n  {params.get('message', '')}")
            elif action in AVAILABLE_TOOLS:
                tool_func = AVAILABLE_TOOLS[action]
                file_path = resolve_path(params.get("file_path", ""), audio_files)  # 这里改
                result = tool_func(file_path)
                result_data = json.loads(result)
                if result_data.get("status") == "success":
                    print(f"\n  {result_data.get('message', '')}")
                else:
                    print(f"\n  错误: {result_data.get('message', '')}")
                messages.append({"role": "user", "content": f"工具返回结果: {result}"})
            else:
                print(f"\n  未知操作: {action}")

        except Exception as e:
            print(f"  解析或运行出错: {e}")

    # 修掉 Bug #1：删掉文件末尾那个多余的 except
