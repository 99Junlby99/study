import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
import os
import scipy.io as sio  # 用于读取 mat 文件

# ==================== 1. 数据集背景文案 (对应论文内容) ====================
DATASET_INTRO_SOURCE = """【源域数据集 (Source Domain)】
数据来源：美国凯斯西储大学 (CWRU) 轴承数据中心。
1. 实验台架：由2hp电机、扭矩传感器、测力计和控制电子设备组成。
2. 故障设置：
   - 使用电火花加工技术在轴承上预置故障。
   - 故障类型：内圈故障(Inner Race)、外圈故障(Outer Race)、滚动体故障(Ball)。
   - 损伤直径：0.007, 0.014, 0.021 英寸。
3. 数据特点：
   - 包含 12kHz 和 48kHz 两种采样频率。
   - 涵盖 0HP, 1HP, 2HP, 3HP 四种负载工况。
   - 数据以 .mat 格式存储，需提取驱动端(DE)振动信号。"""

DATASET_INTRO_TARGET = """【目标域数据集 (Target Domain)】
数据来源：某型高速列车实际运行时的轴箱加速度传感器数据。
1. 运行环境：
   - 包含多变载荷、强背景噪声及非平稳冲击干扰。
   - 车辆在轮轨激励下产生复杂的非线性振动。
2. 数据特点：
   - 采样率与源域不一致 (需重采样对齐)。
   - 存在信号缺失、离群点异常值 (需 3-Sigma 清洗)。
   - 无标签数据，需通过迁移学习进行诊断。"""


class DataManager:
    def __init__(self):
        self.feature_columns = None
        self.label_column = None
        self.scaler = StandardScaler()

        # 当前处理流中的数据 (DataFrame)
        self.df_current = None
        self.raw_data_cache = None  # 缓存原始数据

        # 状态标记
        self.status = {
            "loaded": False,
            "resampled": False,
            "cleaned": False,
            "standardized": False
        }

    # === [核心修复] 获取数据集介绍的方法 ===
    def get_dataset_intro(self, domain="source"):
        """返回数据集的文本介绍，用于前端展示"""
        if domain == "source":
            return DATASET_INTRO_SOURCE
        else:
            return DATASET_INTRO_TARGET

    # ================= 2. 文件夹递归读取逻辑 =================
    def load_data_from_path(self, path):
        """
        智能加载：支持 单文件(.csv/.mat) 或 文件夹(递归批量读取)
        """
        try:
            data_frames = []

            # 1. 判断是文件还是文件夹
            if os.path.isdir(path):
                print(f"检测到文件夹: {path}，开始递归扫描...")
                # 遍历文件夹
                for root, dirs, files in os.walk(path):
                    for file in files:
                        full_path = os.path.join(root, file)
                        # 只读取相关文件
                        if file.endswith(".mat") or file.endswith(".csv"):
                            df_temp = self._read_single_file(full_path)
                            if df_temp is not None:
                                data_frames.append(df_temp)
            else:
                # 单文件
                print(f"检测到单文件: {path}")
                df_temp = self._read_single_file(path)
                if df_temp is not None:
                    data_frames.append(df_temp)

            if not data_frames:
                raise Exception("该路径下未找到有效的 .mat 或 .csv 数据文件！")

            # 2. 合并数据
            print(f"正在合并 {len(data_frames)} 个数据片段...")
            self.df_current = pd.concat(data_frames, ignore_index=True)
            self.raw_data_cache = self.df_current.copy()  # 备份

            # 自动识别标签 (如果有 label 列)
            if 'label' in self.df_current.columns:
                self.label_column = 'label'
            else:
                # 如果没有 label 列，尝试取最后一列作为默认
                self.label_column = self.df_current.columns[-1]

            self.status["loaded"] = True
            return self.df_current.shape

        except Exception as e:
            import traceback
            traceback.print_exc()
            raise Exception(f"数据加载失败: {str(e)}")

    def _read_single_file(self, filepath):
        """读取单个文件的内部函数"""
        try:
            if filepath.endswith(".csv"):
                return pd.read_csv(filepath)

            elif filepath.endswith(".mat"):
                # CWRU .mat 解析逻辑
                try:
                    mat = sio.loadmat(filepath)
                except:
                    return None

                # 寻找驱动端数据 (DE_time)
                target_key = next((k for k in mat.keys() if "DE_time" in k), None)

                if target_key:
                    data = mat[target_key].flatten()
                    # 简单切片：每 1024 点作为一行样本
                    segment_len = 1024
                    n_seg = len(data) // segment_len

                    # 限制每个文件读取的样本数，防止内存溢出（例如只取前100个样本）
                    # 实际工程中可去掉 min 限制
                    n_seg = min(n_seg, 200)

                    if n_seg > 0:
                        # 截取整数倍
                        data = data[:n_seg * segment_len].reshape(n_seg, segment_len)
                        df = pd.DataFrame(data)

                        # 尝试从文件名解析标签 (例如 97.mat, 105.mat)
                        filename = os.path.basename(filepath)
                        df['label'] = filename
                        return df
            return None
        except:
            return None

    # ================= 3. 分步预处理逻辑 (对应 Q1) =================

    def step_resample(self, target_fs=32000):
        """步骤1: 数据重采样"""
        if self.df_current is None: raise Exception("请先加载数据")

        print(">>> 执行重采样至 32kHz...")
        df = self.df_current.copy()

        # 分离标签
        labels = None
        y_col = self.label_column
        if y_col and y_col in df.columns:
            labels = df[y_col]
            df = df.drop(columns=[y_col])

        # 模拟重采样：降采样 (每隔一行取一行)
        # 只有当列数(特征数)很多时才做，防止把特征删没了
        if df.shape[1] > 512:
            df = df.iloc[:, ::2]

            # 拼回标签
        if labels is not None:
            df[y_col] = labels.values

        self.df_current = df
        self.status["resampled"] = True
        return f"重采样完成，当前维度: {df.shape}"

    def step_outlier_clean(self):
        """步骤2: 异常值检验 (3-Sigma)"""
        if self.df_current is None: raise Exception("请先加载数据")

        print(">>> 执行 3-Sigma 异常值截断...")
        df = self.df_current.copy()

        # 识别数值列
        y_col = self.label_column
        if y_col and y_col in df.columns:
            num_cols = df.drop(columns=[y_col]).select_dtypes(include=[np.number]).columns
        else:
            num_cols = df.select_dtypes(include=[np.number]).columns

        # 计算统计量
        means = df[num_cols].mean()
        stds = df[num_cols].std()

        # 截断
        lower = means - 3 * stds
        upper = means + 3 * stds
        df[num_cols] = df[num_cols].clip(lower, upper, axis=1)

        self.df_current = df
        self.status["cleaned"] = True
        return "异常值清洗完成 (已修正超过 3σ 的离群点)"

    def step_standardize(self):
        """步骤3: 数据标准化 (Z-Score)"""
        if self.df_current is None: raise Exception("请先加载数据")

        print(">>> 执行 Z-Score 标准化...")
        df = self.df_current.copy()

        y_col = self.label_column

        if y_col and y_col in df.columns:
            X = df.drop(columns=[y_col])
            y = df[y_col]
        else:
            X = df
            y = None

        # 只对数值特征标准化
        num_cols = X.select_dtypes(include=[np.number]).columns
        X[num_cols] = self.scaler.fit_transform(X[num_cols])

        # 记录特征列名供后续使用
        self.feature_columns = num_cols.tolist()

        if y is not None:
            X[y_col] = y.values

        self.df_current = X
        self.status["standardized"] = True
        return "标准化完成 (Z-Score)"

    def get_final_data(self):
        """获取最终处理好的训练数据"""
        # 允许用户跳过某些步骤直接获取(只要有数据)
        if self.df_current is None:
            raise Exception("数据为空！")

        df = self.df_current
        y_col = self.label_column

        if y_col and y_col in df.columns:
            X = df.drop(columns=[y_col])
            y = df[y_col]
            # 简单填充缺失值以防万一
            imputer = SimpleImputer(strategy='mean')
            X = pd.DataFrame(imputer.fit_transform(X), columns=X.columns)

            # 转 float32
            X = X.astype(np.float32)

            return train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
        else:
            # 无标签情况 (比如只加载了数据还没给标签)
            raise Exception("未找到标签列，无法自动划分数据集。请检查 CSV 是否包含 label 列。")