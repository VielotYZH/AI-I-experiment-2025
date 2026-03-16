import numpy as np
import torchvision
import pandas as pd
from skimage.feature import hog
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
import matplotlib.pyplot as plt
import tracemalloc
import time
import seaborn as sns
from scipy.spatial.distance import cdist
from sklearn.mixture import GaussianMixture

# ==========================================
# 1. 全局配置
# ==========================================
CONFIG = {
    "seed": 37,
    "num_classes": 5,
    "samples_per_class": 600,
    "target_classes": [0, 1, 2, 3, 4],  # CIFAR-10: 0-airplane, 1-auto, 2-bird, 3-cat, 4-deer
    "pca_dim_cluster": 50,
    "pca_dim_vis": 2,
    "k_range": range(2, 13),
    "csv_filename": "cifar10_subset_info.csv"
}

def set_seed(seed):
    np.random.seed(seed)

# ==========================================
# 2. 数据与预处理(特征: HoG)
# ==========================================
def load_and_preprocess_data():
    print(">>> 正在下载并加载CIFAR-10数据集...")
    dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True)

    selected_images = []
    selected_labels = []
    selected_indices = []

    class_counts = {c: 0 for c in CONFIG["target_classes"]}

    # 筛选数据
    for idx, (img, label) in enumerate(dataset):
        if label in CONFIG["target_classes"] and class_counts[label] < CONFIG["samples_per_class"]:
            selected_images.append(np.array(img))
            selected_labels.append(label)
            selected_indices.append(idx)
            class_counts[label] += 1
        
        if all(count == CONFIG["samples_per_class"] for count in class_counts.values()):
            break

    selected_images = np.array(selected_images)
    selected_labels = np.array(selected_labels)

    # 导出样本列表(CSV)
    df = pd.DataFrame({"original_index": selected_indices, "label": selected_labels})
    df.to_csv(CONFIG["csv_filename"], index=False)
    print(f">>> 已导出样本列表至{CONFIG['csv_filename']}, 共{len(df)}条样本")

    # 提取HoG特征
    print(">>> 正在提取HoG特征...")
    features = []
    for img in selected_images:
        fd = hog(img, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), visualize=False, channel_axis=-1)
        features.append(fd)
    
    features = np.array(features)

    # 标准化特征
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(features)

    return features_scaled, selected_images, selected_labels

# ==========================================
# 3. PCA 降维
# ==========================================
def perform_pca(features):
    print(f">>> 执行PCA降维...")
    # 50维用于聚类
    pca_50 = PCA(n_components=CONFIG["pca_dim_cluster"], random_state=CONFIG["seed"])
    features_50d = pca_50.fit_transform(features)
    var_50 = sum(pca_50.explained_variance_ratio_)
    print(f"    - 50D解释方差占比: {var_50:.2%}")

    # 2维用于可视化
    pca_2 = PCA(n_components=CONFIG["pca_dim_vis"], random_state=CONFIG["seed"])
    features_2d = pca_2.fit_transform(features)
    var_2 = sum(pca_2.explained_variance_ratio_)
    print(f"    - 2D解释方差占比: {var_2:.2%}")

    return features_50d, features_2d

# ==========================================
# 4. K-Means聚类与参数扫描
# ==========================================
def scan_kmeans(features_50d):
    print(">>> 扫描k-means的k值[2, 12]...")
    sse_list = []
    sil_list = []

    for k in CONFIG["k_range"]:
        kmeans = KMeans(n_clusters=k, random_state=CONFIG["seed"], n_init=10)
        labels = kmeans.fit_predict(features_50d)

        sse_list.append(kmeans.inertia_)
        sil_score = silhouette_score(features_50d, labels)
        sil_list.append(sil_score)

    # 绘制肘部曲线与轮廓系数曲线
    fig, ax1 = plt.subplots(figsize=(8, 5))

    color = 'tab:red'
    ax1.set_xlabel('Number of Clusters (k)')
    ax1.set_ylabel('SSE (Inertia)', color=color)
    ax1.plot(CONFIG["k_range"], sse_list, marker='o', color=color)
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Silhouette Score', color=color)
    ax2.plot(CONFIG["k_range"], sil_list, marker='s', color=color)
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title("K-Means: SSE and Silhouette Score vs k")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("kmeans_k_selection.png")
    print("    - 已保存k值选择评估图(kmeans_k_selection.png)")

    # 自动选择Silhouette分数最高的k
    best_k = CONFIG["k_range"][np.argmax(sil_list)]
    print(f"    ->根据Silhouette Score, 推荐的k值为: {best_k}")
    return best_k

# ==========================================
# 5. 性能评估与资源监控
# ==========================================
def evaluate_clustering(model, data, scale_fraction=1.0):
    # 截取缩放后的数据
    n_samples = int(len(data) * scale_fraction)
    subset_data = data[:n_samples]

    tracemalloc.start()
    start_time = time.time()

    # 运行聚类
    labels = model.fit_predict(subset_data)

    end_time = time.time()
    current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    exec_time = end_time - start_time
    peak_memory_mb = peak / 10**6

    # 计算指标
    sil = silhouette_score(subset_data, labels)
    ch = calinski_harabasz_score(subset_data, labels)
    db = davies_bouldin_score(subset_data, labels)

    return {"Time(s)": exec_time, "Memory(MB)": peak_memory_mb, "Silhouette": sil, "CH": ch, "DB": db}, labels

# ==========================================
# 6. 可视化
# ==========================================
def plot_scatter(features_2d, lables, title, filename):
    # 计算所有点到各个聚类中心的距离
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=features_2d[:, 0], y=features_2d[:, 1], hue=lables, palette="tab10", s=30, alpha=0.8)
    plt.title(title)
    plt.xlabel("PCA Component 1")
    plt.ylabel("PCA Component 2")
    plt.legend(title="Cluster")
    plt.tight_layout()
    plt.savefig(filename)

def plot_closest_images(features_50d, images, labels, centers, k, filename):
    # 计算所有点到各个聚类中心的距离
    distances = cdist(features_50d, centers, metric='euclidean')

    fig, axes = plt.subplots(k, 3, figsize=(6, 2*k))
    fig.suptitle("Top 3 Closest Images to Each Cluster Center", fontsize=14)

    for cluster_idx in range(k):
        # 找到属于当前簇的样本的索引
        cluster_mask = (labels == cluster_idx)
        cluster_indices = np.where(cluster_mask)[0]

        if len(cluster_indices) == 0:
            continue

        # 提取这些样本到当前簇中心的距离
        cluster_distances = distances[cluster_indices, cluster_idx]

        # 找到距离最小的3个样本的局部索引
        top3_local_idx = np.argsort(cluster_distances)[:3]
        # 映射回全局索引
        top3_global_idx = cluster_indices[top3_local_idx]

        for i, idx in enumerate(top3_global_idx):
            ax = axes[cluster_idx, i]
            ax.imshow(images[idx])
            ax.axis('off')
            if i == 0:
                ax.set_title(f"Cluster {cluster_idx}", loc='left')

    plt.tight_layout()
    plt.savefig(filename)

# ==========================================
# 7. 主控
# ==========================================
def main():
    set_seed(CONFIG["seed"])

    # 1. 加载数据与提取特征
    features, images, true_labels = load_and_preprocess_data()

    # 2. PCA
    features_50d, features_2d = perform_pca(features)

    # 3. K-Means扫描并选择K
    best_k = scan_kmeans(features_50d)

    target_k = 5
    print(f"\n>>> 最终选择k={target_k}进行全面评估分析")

    # 4&5. 模型定义与资源分析
    kmeans = KMeans(n_clusters=target_k, random_state=CONFIG["seed"], n_init=10)
    gmm = GaussianMixture(n_components=target_k, random_state=CONFIG["seed"])

    print("\n>>> [100%数据规模]对比K-Means与GMM:")
    km_metrics, km_labels = evaluate_clustering(kmeans, features_50d, scale_fraction=1.0)
    gmm_metrics, gmm_labels = evaluate_clustering(gmm, features_50d, scale_fraction=1.0)

    df_metrics = pd.DataFrame([km_metrics, gmm_metrics], index=["K-Means", "GMM"])
    print(df_metrics.to_markdown())

    print("\n>>> [数据规模敏感性分析(K-Means)]:")
    for scale in [0.25, 0.5, 1.0]:
        res, _ = evaluate_clustering(kmeans, features_50d, scale_fraction=scale)
        print(f"  - 规模{scale*100:3.0f}% | 耗时: {res['Time(s)']:.4f}s | 峰值内存: {res['Memory(MB)']:.2f}MB")

    # 6. 可视化结果
    print("\n>>> 生成可视化结果图...")
    plot_scatter(features_2d, km_labels, f"K-Means (k={target_k}) PCA-2D Scatter", "kmeans_scatter_2d.png")

    # 获取K-means的聚类中心并绘制代表图像
    kmeans.fit(features_50d)  # 重新拟合以获取centers
    plot_closest_images(features_50d, images, km_labels, kmeans.cluster_centers_, target_k, "kmeans_closest_images.png")
    print(">>> 试验完成. 所有图像已保存到当前目录.")

if __name__ == "__main__":
    main()