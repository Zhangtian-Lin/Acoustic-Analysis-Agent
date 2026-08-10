import os
import json
import librosa
import numpy as np

def extract_spectral_centroid(file_path):
    """
    Agent 工具：计算指定音频文件的平均频谱质心（音色明亮度）。
    频谱质心越高，代表声音越明亮、尖锐；越低代表声音越沉闷、厚重。
    """
    if not os.path.exists(file_path):
        return json.dumps({
            "status": "error", 
            "message": f"找不到文件：{file_path}，请检查路径是否正确。"
        }, ensure_ascii=False)

    try:
        # 1. 加载音频
        y, sr = librosa.load(file_path, sr=None, mono=True)
        
        # 2. 核心计算：利用 librosa 计算每一帧的频谱质心
        cent = librosa.feature.spectral_centroid(y=y, sr=sr)
        mean_centroid = float(np.mean(cent))
        
        # 3. 结构化返回
        result = {
            "status": "success",
            "file_path": file_path,
            "mean_spectral_centroid": round(mean_centroid, 2),
            "message": f"计算成功，该音频的平均频谱质心（明亮度）为 {mean_centroid:.2f} Hz"
        }
        return json.dumps(result, ensure_ascii=False)
        
    except Exception as e:
        error_result = {
            "status": "error",
            "message": f"计算频谱质心时发生异常报错: {str(e)}"
        }
        return json.dumps(error_result, ensure_ascii=False)