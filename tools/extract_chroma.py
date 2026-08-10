import os
import json
import traceback
import librosa
import numpy as np


def extract_chroma(file_path):
    """
    提取色度向量 (Chroma Features)。
    将音频映射到十二平均律的 12 个音高类别 (C, C#, D, ..., A#, B)，
    用于分析和弦走向、调性特征。
    """
    if not os.path.exists(file_path):
        return json.dumps({
            "status": "error",
            "message": f"找不到文件：{file_path}"
        }, ensure_ascii=False)

    try:
        y, sr = librosa.load(file_path, sr=None, mono=True)

        # 使用 CQT 色度，比 STFT 色度对音高更精准
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)

        # 每帧 12 维 → 取整首曲子的均值，得到一个 12 维向量
        mean_chroma = np.mean(chroma, axis=1)

        # 12 个音高标签
        pitch_labels = ["C", "C#", "D", "D#", "E", "F",
                        "F#", "G", "G#", "A", "A#", "B"]

        # 转成字典方便 LLM 解读
        chroma_dict = {}
        for i, label in enumerate(pitch_labels):
            chroma_dict[label] = round(float(mean_chroma[i]), 4)

        # 找出最强的两个音高（可能是根音和五度音）
        sorted_pitches = sorted(chroma_dict.items(), key=lambda x: x[1], reverse=True)
        dominant = sorted_pitches[0]

        return json.dumps({
            "status": "success",
            "chroma_vector": chroma_dict,
            "dominant_pitch": dominant[0],
            "dominant_value": dominant[1],
            "message": f"色度向量提取完成，主导音高为 {dominant[0]}（强度 {dominant[1]:.4f}）"
        }, ensure_ascii=False)

    except Exception as e:
        return json.dumps({
            "status": "error",
            "message": f"色度提取异常: {type(e).__name__}: {e}\n{traceback.format_exc()}"
        }, ensure_ascii=False)
