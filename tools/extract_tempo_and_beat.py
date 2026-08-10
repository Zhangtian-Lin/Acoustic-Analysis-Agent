import os
import json
import librosa
import numpy as np


def extract_tempo_and_beat(file_path):
    """
    提取音频的 BPM（每分钟节拍数）和节拍位置。
    用于分析音乐的律动感和节奏速度。
    """
    if not os.path.exists(file_path):
        return json.dumps({
            "status": "error",
            "message": f"找不到文件：{file_path}"
        }, ensure_ascii=False)

    try:
        y, sr = librosa.load(file_path, sr=None, mono=True)

        # 1. 全局 BPM 估计
        onset_env = librosa.onset.onset_strength(y=y, sr=sr)
        tempo, _ = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)
        bpm = round(float(tempo), 1)

        # 2. 节拍位置（时间点）
        beat_frames = librosa.beat.beat_track(onset_envelope=onset_env, sr=sr)[1]
        beat_times = librosa.frames_to_time(beat_frames, sr=sr)
        beat_times = beat_times.tolist()

        # 3. 节奏感描述
        if bpm < 60:
            mood = "缓慢沉稳 (Largo/Adagio)"
        elif bpm < 90:
            mood = "舒缓流畅 (Andante)"
        elif bpm < 120:
            mood = "中等速度 (Moderato)"
        elif bpm < 150:
            mood = "活泼欢快 (Allegro)"
        else:
            mood = "急速激烈 (Presto)"

        return json.dumps({
            "status": "success",
            "bpm": bpm,
            "beat_count": len(beat_times),
            "duration_seconds": round(float(len(y) / sr), 1),
            "tempo_mood": mood,
            "message": f"BPM 为 {bpm}（{mood}），共检测到 {len(beat_times)} 个节拍"
        }, ensure_ascii=False)

    except Exception as e:
        import traceback
        return json.dumps({
            "status": "error",
            "message": f"节奏提取异常: {type(e).__name__}: {e}\n{traceback.format_exc()}"
        }, ensure_ascii=False)
