import sys

sys.path.append("../")

import os
import pickle
import random
from pathlib import Path

import numpy as np
from tqdm import tqdm

from voice_feature_extraction import OpenSMILE
from pytorch.common.datasets_parsers.av_parser import AVDBParser

from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor

from accuracy import Accuracy, AccuracyRegression

# ================= 绝对路径配置 =================
BASE_DIR = Path(r"C:\Users\23069\Desktop\NeuralNetworksData\NeuralNetworksData")

# 注意你的目录结构可能是两层 opensmile-2.3.0
OPENSMILE_DIR = BASE_DIR / "opensmile-2.3.0" / "opensmile-2.3.0"
OPENSMILE_CONF = OPENSMILE_DIR / "config" / "emobase.conf"


def get_data(dataset_root, file_list, max_num_clips: int = 0):
    dataset_parser = AVDBParser(dataset_root, file_list, max_num_clips=max_num_clips)
    data = dataset_parser.get_data()
    print("clips count:", len(data))
    return data


def calc_features(data, opensmile_root_dir, opensmile_config_path, base_data_path, mode="classification"):
    vfe = OpenSMILE(opensmile_root_dir, opensmile_config_path)

    progresser = tqdm(iterable=range(0, len(data)), desc="calc audio features", total=len(data))

    feat, targets, valid_clips = [], [], []

    for i in progresser:
        clip = data[i]
        try:
            # wav_rel_path 可能是相对路径，需要拼接
            wav_path = os.path.join(base_data_path, clip.wav_rel_path)
            if not os.path.exists(wav_path):
                wav_path = clip.wav_rel_path  # 如果已经是绝对路径

            voice_feat = vfe.process(wav_path)
            feat.append(voice_feat)
            valid_clips.append(clip)

            if mode == "classification":
                targets.append(clip.labels)
            else:
                targets.append([clip.valence, clip.arousal])

        except Exception as e:
            print(f"\n⚠️ 处理出错: {clip.wav_rel_path} -> {e}")

    print("\n成功提取特征数:", len(feat))
    return np.asarray(feat, dtype=np.float32), np.asarray(targets, dtype=np.float32), valid_clips


def classification(X_train, X_test, y_train, y_test, accuracy_fn, pca_dim: int = 0):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    if pca_dim > 0 and pca_dim < X_train.shape[1]:
        pca = PCA(n_components=pca_dim, random_state=42)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)
        print(f"PCA 降维至 {pca_dim} 维，保留方差比例: {pca.explained_variance_ratio_.sum():.3f}")

    combined = list(zip(X_train, y_train))
    random.shuffle(combined)
    X_train[:], y_train[:] = zip(*combined)

    # 音频特征通常是高维稠密的，SVM 效果通常比 MLP 好
    clf = SVC(kernel="rbf", C=10.0, gamma="scale", random_state=42)

    print("\n开始训练分类器...")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    accuracy_fn.by_clips(y_pred)
    return y_pred


def regression(X_train, X_test, y_train, y_test, accuracy_fn, pca_dim: int = 0):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    if pca_dim > 0 and pca_dim < X_train.shape[1]:
        pca = PCA(n_components=pca_dim, random_state=42)
        X_train = pca.fit_transform(X_train)
        X_test = pca.transform(X_test)

    reg = MultiOutputRegressor(RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42, n_jobs=-1))
    print("\n开始训练回归器...")
    reg.fit(X_train, y_train)
    y_pred = reg.predict(X_test)

    accuracy_fn.by_clips(y_test, y_pred)
    return y_pred


if __name__ == "__main__":
    experiment_name = "exp_audio_ryerson"
    max_num_clips = 0  # 调试用，跑通后改成 0

    # ================= 数据路径配置 =================
    train_dataset_root = BASE_DIR / "data" / "Ryerson" / "Video"
    train_file_list = BASE_DIR / "data" / "Ryerson" / "train_data_with_landmarks.txt"
    test_dataset_root = BASE_DIR / "data" / "Ryerson" / "Video"
    test_file_list = BASE_DIR / "data" / "Ryerson" / "test_data_with_landmarks.txt"

    # ================= 提取特征 =================
    print("正在加载数据集...")
    train_data = get_data(train_dataset_root, train_file_list, max_num_clips=max_num_clips)
    test_data = get_data(test_dataset_root, test_file_list, max_num_clips=max_num_clips)

    print("\n正在提取训练集音频特征...")
    # 注意：base_data_path 需要传进去，以便拼接 wav_rel_path
    train_feat, train_targets, valid_train_clips = calc_features(
        train_data, OPENSMILE_DIR, OPENSMILE_CONF,
        base_data_path=str(BASE_DIR), mode="classification"
    )

    print("\n正在提取测试集音频特征...")
    test_feat, test_targets, valid_test_clips = calc_features(
        test_data, OPENSMILE_DIR, OPENSMILE_CONF,
        base_data_path=str(BASE_DIR), mode="classification"
    )

    # ================= 分类任务 =================
    # 非常重要：传入过滤后的 valid_test_clips，否则 Accuracy 无法对齐
    accuracy_fn = Accuracy(valid_test_clips, experiment_name=experiment_name)

    classification(
        train_feat, test_feat, train_targets, test_targets,
        accuracy_fn=accuracy_fn,
        pca_dim=50
    )

    # ================= 回归任务 =================
    # 切换到 OMG 数据集的代码，测试时请注释掉上面分类的代码
    # accuracy_reg_fn = AccuracyRegression(valid_test_clips, threshold=0.1)
    # regression(
    #     train_feat, test_feat, train_targets, test_targets,
    #     accuracy_fn=accuracy_reg_fn, pca_dim=50
    # )