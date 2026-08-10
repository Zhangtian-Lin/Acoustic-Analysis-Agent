import os
import json
import librosa
import numpy as np


def detect_onset(file_path):
    """
    检测音频中的起音点（音符/节拍的起始位置）。
    统计 onset 密度，用于分析编曲复杂度、密恐程度和节奏感。
    """
    if not os.path.exists(file_path):
        return json.dumps({
            "status": "error",
            "message": f"找不到文件：{file_path}"
        }, ensure_ascii=False)

    try:
        y, sr = librosa.load(file_path, sr=None, mono=True)

        # 检测 onset（起音点）
        onset_frames = librosa.onset.onset_detect(y=y, sr=sr,
                                                   backtrack=True)
        onset_times = librosa.frames_to_time(onset_frames, sr=sr)
        onset_count = len(onset_times)
        duration = len(y) / sr

        # onset 密度（每秒事件数）
        onset_density = round(onset_count / duration, 2) if duration > 0 else 0

        # 密度解读
        if onset_density < 2:
            density_desc = "极为稀疏（环境音乐/氛围音乐特征）"
        elif onset_density < 5:
            density_desc = "适中（典型流行/爵士编排）"
        elif onset_density < 10:
            density_desc = "密集（编曲丰富，音符节奏快）"
        else:
            density_desc = "极度密集（高 BPM 电子/金属特征）"

        # 计算 onset 间隔的标准差（衡量节奏规律性）
        if len(onset_times) >= 2:
            intervals = np.diff(onset_times)
            interval_std = round(float(np.std(intervals)), 4)
            if interval_std < 0.1:
                rhythm_desc = "节奏极为规整"
            elif interval_std < 0.3:
                rhythm_desc = "节奏较为规整"
            else:
                rhythm_desc = "节奏多变，有摇摆感"
        else:
            interval_std = 0
            rhythm_desc = "起音点太少，无法判断"

        return json.dumps({
            "status": "success",
            "onset_count": onset_count,
            "duration_seconds": round(duration, 1),
            "onset_density_per_second": onset_density,
            "density_desc": density_desc,
            "interval_std": interval_std,
            "rhythm_desc": rhythm_desc,
            "message": f"检测到 {onset_count} 个起音点，密度 {onset_density}/秒（{density_desc}），{rhythm_desc}"
        }, ensure_ascii=False)

    except Exception as e:
        import traceback
        return json.dumps({
            "status": "error",
            "message": f"起音检测异常: {type(e).__name__}: {e}\n{traceback.format_exc()}"
        }, ensure_ascii=False)
