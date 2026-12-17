import sys

sys.path.append("../")

import os
import pickle
import random
from pathlib import Path

import numpy as np
from tqdm import tqdm

from sklearn.ensemble import RandomForestClassifier
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from accuracy import Accuracy, AccuracyRegression
from pytorch.common.datasets_parsers.av_parser import AVDBParser


# ===========================================================================
# 1. 数据加载
# ===========================================================================
def get_data(dataset_root, file_list, max_num_clips=0, max_num_samples=0):
    dataset_parser = AVDBParser(
        dataset_root,
        os.path.join(dataset_root, file_list),
        max_num_clips=max_num_clips,
        max_num_samples=max_num_samples,
        ungroup=False,
        load_image=False,
        normalize=False,
    )
    data = dataset_parser.get_data()
    print("clips count:", len(data))
    print("frames count:", dataset_parser.get_dataset_size())
    return data


# ===========================================================================
# 2. 几何特征计算
# ===========================================================================
def _align_landmarks(pts):
    left_eye = pts[36:42].mean(axis=0)
    right_eye = pts[42:48].mean(axis=0)

    center = 0.5 * (left_eye + right_eye)
    p = pts - center

    d = np.linalg.norm(right_eye - left_eye) + 1e-6
    p = p / d

    ang = np.arctan2(right_eye[1] - left_eye[1], right_eye[0] - left_eye[0])
    c, s = np.cos(-ang), np.sin(-ang)
    R = np.array([[c, -s], [s, c]])
    p = p @ R.T
    return p


def _dist(a, b):
    return float(np.linalg.norm(a - b) + 1e-8)


def calc_frame_features(pts):
    if pts is None or len(pts) != 68:
        return None

    pts = np.asarray(pts, dtype=np.float32)
    p = _align_landmarks(pts)

    l_eye = p[36:42]
    r_eye = p[42:48]

    l_eye_open = _dist(l_eye[1], l_eye[5]) + _dist(l_eye[2], l_eye[4])
    l_eye_w = _dist(l_eye[0], l_eye[3]) + 1e-6
    r_eye_open = _dist(r_eye[1], r_eye[5]) + _dist(r_eye[2], r_eye[4])
    r_eye_w = _dist(r_eye[0], r_eye[3]) + 1e-6

    l_brow_eye = _dist(p[17:22].mean(axis=0), l_eye.mean(axis=0))
    r_brow_eye = _dist(p[22:27].mean(axis=0), r_eye.mean(axis=0))

    mouth_outer = p[48:60]
    mouth_inner = p[60:68]
    mouth_w = _dist(mouth_outer[0], mouth_outer[6]) + 1e-6
    mouth_h = _dist(mouth_outer[3], mouth_outer[9]) + 1e-6
    inner_h = _dist(mouth_inner[2], mouth_inner[6]) + 1e-6
    inner_w = _dist(mouth_inner[0], mouth_inner[4]) + 1e-6
    mouth_center = mouth_outer.mean(axis=0)

    left_corner = mouth_outer[0]
    right_corner = mouth_outer[6]
    left_corner_dy = float(left_corner[1] - mouth_center[1])
    right_corner_dy = float(right_corner[1] - mouth_center[1])

    mouth_ang = float(np.arctan2(right_corner[1] - left_corner[1],
                                 right_corner[0] - left_corner[0] + 1e-6))

    nose_tip = p[30]
    nose_mouth = _dist(nose_tip, mouth_center)
    eye_nose = _dist(nose_tip, 0.5 * (l_eye.mean(axis=0) + r_eye.mean(axis=0)))
    face_w = _dist(p[0], p[16]) + 1e-6
    chin = p[8]
    face_h = _dist(0.5 * (p[19] + p[24]), chin) + 1e-6

    feats = np.array([
        l_eye_open / l_eye_w, r_eye_open / r_eye_w,
        l_brow_eye, r_brow_eye, _dist(p[21], p[22]),
        mouth_w / inner_w, mouth_h / mouth_w,
        inner_h / inner_w, inner_h / mouth_h,
        left_corner_dy, right_corner_dy, mouth_ang,
        nose_mouth, eye_nose, face_w, face_h,
        mouth_center[0], mouth_center[1],
        nose_tip[0], nose_tip[1],
    ], dtype=np.float32)
    return feats


# ===========================================================================
# 3. 聚合特征
# ===========================================================================
def _aggregate_clip(frame_feats):
    F = np.asarray(frame_feats, dtype=np.float32)
    if F.shape[0] == 0:
        return None
    mean = F.mean(axis=0)
    std = F.std(axis=0) if F.shape[0] > 1 else np.zeros_like(mean)
    if F.shape[0] > 1:
        diff = np.abs(np.diff(F, axis=0)).mean(axis=0)
    else:
        diff = np.zeros_like(mean)
    return np.concatenate([mean, std, diff], axis=0).astype(np.float32)


def calc_features(data):
    progresser = tqdm(range(len(data)), desc="calc video features", unit="clips")
    X_frames, y_frames = [], []
    X_clips, y_clips, va_clips = [], [], []

    for i in progresser:
        clip = data[i]
        frame_feats = []
        frame_labels = []

        for sample in clip.data_samples:
            pts = getattr(sample, "landmarks", None)
            f = calc_frame_features(pts)
            if f is None:
                continue
            frame_feats.append(f)
            X_frames.append(f)
            lab = getattr(sample, "labels", None)
            if lab is None:
                lab = clip.labels
            frame_labels.append(int(lab))
            y_frames.append(int(lab))

        if len(frame_feats) == 0:
            continue

        X_clips.append(_aggregate_clip(frame_feats))
        y_clips.append(int(np.median(frame_labels)))

        v = getattr(clip, "valence", 0.0)
        a = getattr(clip, "arousal", 0.0)
        va_clips.append([float(v), float(a)])

    print("frames:", len(X_frames), "clips:", len(X_clips))
    return (
        np.asarray(X_frames, dtype=np.float32),
        np.asarray(X_clips, dtype=np.float32),
        np.asarray(y_frames, dtype=np.int32),
        np.asarray(y_clips, dtype=np.int32),
        np.asarray(va_clips, dtype=np.float32),
    )


# ===========================================================================
# 4. 分类器训练与评估
# ===========================================================================
def classification(X_train_frames, X_test_frames, y_train_frames, y_test_frames, accuracy_fn):
    print("  -> Starting Classification...")

    # 训练帧级分类器
    print(f"  -> Training frame-level RandomForest (n_samples={len(X_train_frames)})...")
    clf_frames = Pipeline([
        ("scaler", StandardScaler()),
        ("rf", RandomForestClassifier(n_estimators=100, max_depth=15, n_jobs=-1, random_state=42)),
    ])
    clf_frames.fit(X_train_frames, y_train_frames)
    print("  -> Frame-level model trained. Predicting...")

    # 预测帧级结果
    y_pred_frames = clf_frames.predict(X_test_frames)

    print("\n--- Evaluation by Frames ---")
    accuracy_fn.by_frames(y_pred_frames)

    # 关键：把帧级预测结果传给 by_clips，让它自己按切片求中位数得出 Clip 结果
    print("\n--- Evaluation by Clips ---")
    accuracy_fn.by_clips(y_pred_frames)
    print("  -> Classification finished!")
    return clf_frames


# ===========================================================================
# 5. main
# ===========================================================================
if __name__ == "__main__":
    experiment_name = "exp_video_ravdess"
    use_dump = False

    # 请确保这是你真实的路径
    base_dir = Path(r"C:\Users\23069\Desktop\NeuralNetworksData\NeuralNetworksData\data\Ryerson")

    train_dataset_root = base_dir
    train_file_list = "train_data_with_landmarks.txt"
    test_dataset_root = base_dir
    test_file_list = "test_data_with_landmarks.txt"

    if not use_dump:
        train_data = get_data(train_dataset_root, train_file_list, max_num_clips=0)
        test_data = get_data(test_dataset_root, test_file_list, max_num_clips=0)

        X_tr_f, X_tr_c, y_tr_f, y_tr_c, va_tr = calc_features(train_data)
        X_te_f, X_te_c, y_te_f, y_te_c, va_te = calc_features(test_data)

        accuracy_fn = Accuracy(test_data, experiment_name=experiment_name)

        with open(experiment_name + ".pickle", "wb") as f:
            pickle.dump([X_tr_f, X_tr_c, y_tr_f, y_tr_c, va_tr, X_te_f, X_te_c, y_te_f, y_te_c, va_te, accuracy_fn], f,
                        protocol=2)
    else:
        with open(experiment_name + ".pickle", "rb") as f:
            (X_tr_f, X_tr_c, y_tr_f, y_tr_c, va_tr, X_te_f, X_te_c, y_te_f, y_te_c, va_te, accuracy_fn) = pickle.load(f)

    print("\n=== Classification ===")
    # 这里直接传帧级的数据去训练和预测
    classification(
        X_train_frames=X_tr_f,
        X_test_frames=X_te_f,
        y_train_frames=y_tr_f,
        y_test_frames=y_te_f,
        accuracy_fn=accuracy_fn,
    )