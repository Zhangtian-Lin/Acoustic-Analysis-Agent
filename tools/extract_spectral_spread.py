import os
import json
import librosa
import numpy as np


def extract_spectral_spread(file_path):
    """
    提取频谱展宽 (Spectral Bandwidth) 和频谱平坦度 (Spectral Flatness)。
    - 频谱展宽：衡量频谱能量围绕质心的分散程度，值越大越"噪"。
    - 频谱平坦度：衡量频谱的平坦程度，接近1为白噪音，接近0为纯音/谐波。
    """
    if not os.path.exists(file_path):
        return json.dumps({
            "status": "error",
            "message": f"找不到文件：{file_path}"
        }, ensure_ascii=False)

    try:
        y, sr = librosa.load(file_path, sr=None, mono=True)

        # 频谱展宽（带宽）
        bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
        mean_bandwidth = float(np.mean(bandwidth))

        # 频谱平坦度
        flatness = librosa.feature.spectral_flatness(y=y)
        mean_flatness = float(np.mean(flatness))

        # 音色归类
        if mean_flatness < 0.1:
            timbre_type = "谐波丰富（乐器/歌声主导）"
        elif mean_flatness < 0.3:
            timbre_type = "混合型（谐波与噪音共存）"
        else:
            timbre_type = "噪音主导（打击乐/电子音效特征）"

        return json.dumps({
            "status": "success",
            "mean_spectral_bandwidth": round(mean_bandwidth, 2),
            "mean_spectral_flatness": round(mean_flatness, 4),
            "timbre_type": timbre_type,
            "message": f"频谱带宽 {mean_bandwidth:.2f} Hz，平坦度 {mean_flatness:.4f}（{timbre_type}）"
        }, ensure_ascii=False)

    except Exception as e:
        import traceback
        return json.dumps({
            "status": "error",
            "message": f"频谱展宽提取异常: {type(e).__name__}: {e}\n{traceback.format_exc()}"
        }, ensure_ascii=False)
