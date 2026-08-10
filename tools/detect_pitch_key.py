import os
import json
import librosa
import numpy as np


# Krumhansl-Kessler 调性模板（24个调：12个大调 + 12个小调）
# 值代表每个半音在给定调中的稳定性权重
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                          2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                          2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

KEY_NAMES = [
    "C", "C#", "D", "D#", "E", "F",
    "F#", "G", "G#", "A", "A#", "B"
]


def detect_pitch_key(file_path):
    """
    识别音频的调性（如 C大调、A小调）。
    使用色度向量与 Krumhansl-Kessler 调性模板进行相关性匹配。
    """
    if not os.path.exists(file_path):
        return json.dumps({
            "status": "error",
            "message": f"找不到文件：{file_path}"
        }, ensure_ascii=False)

    try:
        y, sr = librosa.load(file_path, sr=None, mono=True)

        # 提取色度向量
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        mean_chroma = np.mean(chroma, axis=1)

        # 对 24 个调计算相关性
        scores = []
        for i in range(12):
            # 大调：模板不移位
            major_corr = np.corrcoef(mean_chroma, np.roll(MAJOR_PROFILE, -i))[0, 1]
            scores.append((f"{KEY_NAMES[i]} 大调", major_corr, "major"))

            # 小调：使用小调模板
            minor_corr = np.corrcoef(mean_chroma, np.roll(MINOR_PROFILE, -i))[0, 1]
            scores.append((f"{KEY_NAMES[i]} 小调", minor_corr, "minor"))

        # 按相关性排序
        scores.sort(key=lambda x: x[1], reverse=True)
        top_key = scores[0]
        top3 = [{"key": k, "correlation": round(v, 4), "mode": m}
                for k, v, m in scores[:3]]

        # 判断置信度
        confidence = "高" if top_key[1] > 0.8 else ("中" if top_key[1] > 0.6 else "低")

        return json.dumps({
            "status": "success",
            "detected_key": top_key[0],
            "correlation": round(top_key[1], 4),
            "confidence": confidence,
            "top3_candidates": top3,
            "message": f"调性检测完成，最可能为 {top_key[0]}（相关性 {top_key[1]:.4f}，置信度 {confidence}）"
        }, ensure_ascii=False)

    except Exception as e:
        import traceback
        return json.dumps({
            "status": "error",
            "message": f"调性检测异常: {type(e).__name__}: {e}\n{traceback.format_exc()}"
        }, ensure_ascii=False)
