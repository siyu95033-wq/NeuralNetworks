import sys
import os
import re
from pathlib import Path

sys.path.append("../")
import matplotlib

matplotlib.use("Agg")
import cv2
import numpy as np
import matplotlib.pyplot as plt

from scipy.spatial.distance import squareform
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import pairwise_distances
from sklearn.manifold._t_sne import _joint_probabilities

from t_sne.tsne import TSNE as torchTSNE
from t_sne.wrapper import Wrapper
from pytorch.common.datasets_parsers.av_parser import AVDBParser


def get_data(dataset_root, file_list, max_num_clips=0):
    dataset_parser = AVDBParser(
        dataset_root,
        os.path.join(dataset_root, file_list),
        max_num_clips=max_num_clips,
        ungroup=False,
        load_image=False,
    )
    data = dataset_parser.get_data()
    print("clips count:", len(data))
    print("frames count:", dataset_parser.get_dataset_size())
    return data


def parse_ravdess_label(path_str):
    """从路径如 'Actor 21\01-01-03-01-01-01-21.mp4\0.jpg' 中提取情绪标签"""
    match = re.search(r'(\d{2})-\d{2}-(\d{2})-\d{2}-\d{2}-\d{2}-\d{2}', path_str)
    if match:
        return int(match.group(2))
    return -1


def _frame_features(landmarks, ref_idx=30):
    """单帧 68 点 -> 归一化几何特征"""
    lm = np.asarray(landmarks, dtype=np.float32)
    left_eye_center = lm[36:42].mean(axis=0)
    right_eye_center = lm[42:48].mean(axis=0)
    eye_dist = np.linalg.norm(left_eye_center - right_eye_center) + 1e-6

    ref = lm[ref_idx]
    centered = (lm - ref) / eye_dist
    dists = np.linalg.norm(lm - ref, axis=1) / eye_dist
    return np.concatenate([centered.ravel(), dists], axis=0).astype(np.float32)


def calc_features(data, draw: bool = False):
    feat, targets = [], []
    for clip in data:
        # 从相对路径中重新解析真实的 RAVDESS 情绪标签
        img_path = clip.data_samples[0].img_rel_path
        label = parse_ravdess_label(img_path)

        # 只保留 disgust(7) 和 surprised(8)
        if label not in [7, 8]:
            continue

        clip_feats = []
        for i, sample in enumerate(clip.data_samples):
            if i % 8 != 0:  # 降采样
                continue

            clip_feats.append(_frame_features(sample.landmarks))

            if draw:
                full_path = os.path.join(base_dir, "Ryerson", sample.img_rel_path)
                img = cv2.imread(full_path)
                if img is not None:
                    for lm in sample.landmarks:
                        cv2.circle(img, (int(lm[0]), int(lm[1])), 3, (0, 0, 255), -1)
                    cv2.imshow(f"Label: {label}", img)
                    cv2.waitKey(100)

        if len(clip_feats) == 0:
            continue

        clip_feats = np.stack(clip_feats, axis=0)
        # 时序聚合：均值 + 标准差
        feat_vec = np.concatenate([clip_feats.mean(axis=0), clip_feats.std(axis=0)], axis=0)

        feat.append(feat_vec)
        targets.append(label)

    print("feat count:", len(feat))
    return np.asarray(feat, dtype=np.float32), np.asarray(targets, dtype=np.float32)


def draw(points2D, targets, sawe=False, filename="scatter.png"):
    fig = plt.figure(figsize=(8, 6))
    # 用不同颜色绘制两类
    scatter = plt.scatter(points2D[:, 0], points2D[:, 1], c=targets, cmap="viridis", s=15, alpha=0.8)
    plt.axis("off")
    plt.title("Disgust (Purple) vs Surprised (Yellow)")
    if sawe:
        plt.savefig(filename, bbox_inches="tight", dpi=150)
        plt.close(fig)
    else:
        plt.show()


def run_tsne(feat, targets, pca_dim=50, tsne_dim=2):
    if pca_dim > 0 and feat.shape[1] > pca_dim:
        feat = PCA(n_components=pca_dim).fit_transform(feat)

    distances2 = pairwise_distances(feat, metric="euclidean", squared=True)
    pij = _joint_probabilities(distances2, 30, False)
    pij = squareform(pij)

    i, j = np.indices(pij.shape)
    i, j = i.ravel(), j.ravel()
    pij = pij.ravel().astype("float32")

    idx = i != j
    i, j, pij = i[idx], j[idx], pij[idx]

    model = torchTSNE(n_points=feat.shape[0], n_dim=tsne_dim)
    w = Wrapper(model, cuda=True, batchsize=feat.shape[0], epochs=5)

    for itr in range(15):
        w.fit(pij, i, j)
        embed = model.logits.weight.cpu().data.numpy()
        draw(embed, targets, sawe=True, filename=f"tsne_iter_{itr}.png")
        print(f"t-SNE iteration {itr} saved.")


def run_pca(feat, targets):
    pts = PCA(n_components=2).fit_transform(feat)
    draw(pts, targets, sawe=True, filename="pca_result.png")
    print("PCA result saved.")


if __name__ == "__main__":
    # 你的真实数据根目录
    base_dir = Path(r"C:\Users\23069\Desktop\NeuralNetworksData\NeuralNetworksData\data")

    # Ryerson 数据集路径
    dataset_root = base_dir / "Ryerson"
    file_list = "train_data_with_landmarks.txt"

    # 1. 加载数据
    data = get_data(dataset_root, file_list, max_num_clips=0)

    # 2. 提取特征 (默认只挑 7=disgust, 8=surprised)
    feat, targets = calc_features(data, draw=False)

    # 3. 分别运行 PCA 与 t-SNE
    print("Running PCA...")
    run_pca(feat, targets)

    print("Running t-SNE...")
    run_tsne(feat, targets, pca_dim=50)