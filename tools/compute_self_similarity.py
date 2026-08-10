import os
import json
import librosa
import numpy as np
from scipy.spatial.distance import pdist, squareform


def compute_self_similarity(file_path, n_segments=8):
    """
    计算音频自相似矩阵，自动将音频分割为结构段落
    （前奏 → 主歌 → 副歌 → 间奏 → 尾奏等）。

    原理：将音频均匀分段，用 MFCC 特征计算段间相似度，
    通过相似度聚类识别重复的段落结构。
    """
    if not os.path.exists(file_path):
        return json.dumps({
            "status": "error",
            "message": f"找不到文件：{file_path}"
        }, ensure_ascii=False)

    try:
        y, sr = librosa.load(file_path, sr=None, mono=True)
        duration = len(y) / sr

        # 计算每段的 MFCC 均值作为特征向量
        segment_len = len(y) // n_segments
        segment_features = []

        for i in range(n_segments):
            start = i * segment_len
            end = (i + 1) * segment_len
            segment_y = y[start:end]

            mfcc = librosa.feature.mfcc(y=segment_y, sr=sr, n_mfcc=13)
            segment_features.append(np.mean(mfcc, axis=1))

        segment_features = np.array(segment_features)

        # 计算段间相似度矩阵（1 - 归一化欧氏距离）
        dist_matrix = squareform(pdist(segment_features, metric='euclidean'))
        max_dist = np.max(dist_matrix)
        if max_dist > 0:
            similarity_matrix = 1 - dist_matrix / max_dist
        else:
            similarity_matrix = np.ones((n_segments, n_segments))

        # 简化的段落标记：根据相似度聚类
        labels = [chr(65 + i) for i in range(n_segments)]
        structure_labels = []
        for i in range(n_segments):
            group = []
            for j in range(n_segments):
                if similarity_matrix[i, j] > 0.75:
                    group.append(labels[j])
            # 取组内第一个标签
            unique_group = sorted(set(group), key=group.index)
            structure_labels.append(unique_group[0])

        # 合并相邻相同标签
        merged = []
        for label in structure_labels:
            if not merged or label != merged[-1]:
                merged.append(label)

        # 生成段落时间轴
        seg_duration = duration / n_segments
        segments = []
        current_label = structure_labels[0]
        seg_start = 0

        for i in range(1, n_segments):
            if structure_labels[i] != current_label:
                segments.append({
                    "section": current_label,
                    "start_seconds": round(seg_start, 1),
                    "end_seconds": round(i * seg_duration, 1)
                })
                current_label = structure_labels[i]
                seg_start = i * seg_duration

        segments.append({
            "section": current_label,
            "start_seconds": round(seg_start, 1),
            "end_seconds": round(duration, 1)
        })

        # 提取相似度矩阵摘要（用于可视化）
        sim_summary = [[round(float(similarity_matrix[i, j]), 3)
                        for j in range(n_segments)] for i in range(n_segments)]

        return json.dumps({
            "status": "success",
            "n_segments": n_segments,
            "segment_count": len(merged),
            "structure": " → ".join(merged),
            "segments": segments,
            "similarity_matrix": sim_summary,
            "message": f"结构分析完成，共 {len(merged)} 个段落：{' → '.join(merged)}"
        }, ensure_ascii=False)

    except Exception as e:
        import traceback
        return json.dumps({
            "status": "error",
            "message": f"自相似矩阵计算异常: {type(e).__name__}: {e}\n{traceback.format_exc()}"
        }, ensure_ascii=False)
