import os
import json
import librosa
import numpy as np


def extract_mfcc(file_path, n_mfcc=13):
    """
    提取 MFCC（梅尔倒谱系数），捕捉音色特征。
    常用于区分不同乐器音色（如大提琴 vs 萨克斯）。
    返回前 13 维 MFCC 的均值向量。
    """
    if not os.path.exists(file_path):
        return json.dumps({
            "status": "error",
            "message": f"找不到文件：{file_path}"
        }, ensure_ascii=False)

    try:
        y, sr = librosa.load(file_path, sr=None, mono=True)

        # 提取 MFCC
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)

        # 每维取均值
        mean_mfcc = np.mean(mfcc, axis=1)
        mfcc_dict = {f"mfcc_{i+1}": round(float(v), 4)
                     for i, v in enumerate(mean_mfcc)}

        # MFCC 解读提示
        brightness = float(mean_mfcc[0])
        if brightness < -200:
            timbre_hint = "低频丰富，音色低沉厚重"
        elif brightness < -100:
            timbre_hint = "音色均衡"
        else:
            timbre_hint = "高频突出，音色明亮尖锐"

        return json.dumps({
            "status": "success",
            "mfcc_vector": mfcc_dict,
            "mfcc_1_brightness": round(brightness, 2),
            "timbre_hint": timbre_hint,
            "message": f"MFCC 提取完成，第1维系数 {brightness:.2f}（{timbre_hint}）"
        }, ensure_ascii=False)

    except Exception as e:
        import traceback
        return json.dumps({
            "status": "error",
            "message": f"MFCC 提取异常: {type(e).__name__}: {e}\n{traceback.format_exc()}"
        }, ensure_ascii=False)
