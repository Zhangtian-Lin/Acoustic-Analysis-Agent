import librosa
import numpy as np
import scipy.stats
import json
import os

def calculate_audio_entropy(file_path):
    if not os.path.exists(file_path):
        return json.dumps({"status": "error", "message": f"找不到文件：{file_path}"}, ensure_ascii=False)
    try:
        y, sr = librosa.load(file_path, sr=None, mono=True)
        S = np.abs(librosa.stft(y))
        p = S / (S.sum(axis=0, keepdims=True) + 1e-10)
        entropy_vals = scipy.stats.entropy(p, axis=0)
        mean_entropy = float(np.nanmean(entropy_vals))
        return json.dumps({"status": "success", "mean_entropy": round(mean_entropy, 4), "message": f"平均信息熵为 {mean_entropy:.4f}"}, ensure_ascii=False)
    except Exception as e:
        import traceback
        return json.dumps({"status": "error", "message": f"信息熵计算异常: {type(e).__name__}: {e}\n{traceback.format_exc()}"}, ensure_ascii=False)



