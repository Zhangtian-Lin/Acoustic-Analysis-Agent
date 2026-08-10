import os
import json
import librosa
import numpy as np


def extract_rms_energy(file_path):
    """
    提取 RMS 均方根能量曲线，用于描述音量和动态变化。
    - 返回整体平均能量、最大/最小能量、动态范围。
    """
    if not os.path.exists(file_path):
        return json.dumps({
            "status": "error",
            "message": f"找不到文件：{file_path}"
        }, ensure_ascii=False)

    try:
        y, sr = librosa.load(file_path, sr=None, mono=True)

        # RMS 能量（逐帧）
        rms = librosa.feature.rms(y=y)
        rms_db = librosa.amplitude_to_db(rms, ref=np.max)

        mean_energy = float(np.mean(rms))
        max_energy = float(np.max(rms))
        min_energy = float(np.min(rms[np.nonzero(rms)]))  # 非零最小值

        # 动态范围（dB）
        dynamic_range_db = round(float(np.max(rms_db) - np.min(rms_db)), 2)

        # 分段能量：前 1/3 vs 后 1/3 对比找高潮段
        n_frames = rms.shape[1]
        first_third = float(np.mean(rms[0, :n_frames // 3]))
        last_third = float(np.mean(rms[0, 2 * n_frames // 3:]))

        if last_third > first_third * 1.2:
            energy_trend = "渐强（高潮在后段）"
        elif first_third > last_third * 1.2:
            energy_trend = "渐弱（能量集中在前段）"
        else:
            energy_trend = "能量分布均匀"

        # 动态描述
        if dynamic_range_db > 30:
            dynamic_desc = "动态范围极大，戏剧性强"
        elif dynamic_range_db > 15:
            dynamic_desc = "动态适中，有起伏变化"
        else:
            dynamic_desc = "动态压缩，整体音量均匀"

        return json.dumps({
            "status": "success",
            "mean_rms_energy": round(mean_energy, 6),
            "max_rms_energy": round(max_energy, 6),
            "min_rms_energy": round(min_energy, 6),
            "dynamic_range_db": dynamic_range_db,
            "dynamic_desc": dynamic_desc,
            "energy_trend": energy_trend,
            "message": f"RMS 能量分析完成，动态范围 {dynamic_range_db} dB（{dynamic_desc}），{energy_trend}"
        }, ensure_ascii=False)

    except Exception as e:
        import traceback
        return json.dumps({
            "status": "error",
            "message": f"RMS 能量提取异常: {type(e).__name__}: {e}\n{traceback.format_exc()}"
        }, ensure_ascii=False)
