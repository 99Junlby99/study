import numpy as np
from scipy.signal import welch
from scipy.stats import kurtosis, skew

class FeatureExtractor:
    """
    对应 Q1_3: 特征提取逻辑
    """

    @staticmethod
    def time_features(x):
        """提取时域特征"""
        x = np.asarray(x).ravel()
        if len(x) == 0: return {}

        # 基础统计
        mean_val = np.mean(x)
        std_val = np.std(x)
        rms = np.sqrt(np.mean(x**2))
        peak = np.max(np.abs(x))
        mean_abs = np.mean(np.abs(x))

        # 避免除以0
        eps = 1e-12

        # 形状指标
        shape_factor = rms / (mean_abs + eps)
        # 峭度指标
        kurtosis_val = kurtosis(x)
        # 偏度
        skewness_val = skew(x)
        # 峰值因子
        crest_factor = peak / (rms + eps)
        # 脉冲因子
        impulse_factor = peak / (mean_abs + eps)
        # 裕度因子
        margin_factor = peak / (np.mean(np.sqrt(np.abs(x)))**2 + eps)

        return {
            "Mean": mean_val,
            "Std": std_val,
            "RMS": rms,
            "Peak": peak,
            "Skewness": skewness_val,
            "Kurtosis": kurtosis_val,
            "ShapeFactor": shape_factor,
            "CrestFactor": crest_factor,
            "ImpulseFactor": impulse_factor,
            "MarginFactor": margin_factor
        }

    @staticmethod
    def freq_features(x, fs=12000):
        """提取频域特征 (简单版)"""
        f, Pxx = welch(x, fs=fs, nperseg=1024)
        Pxx = Pxx / (np.sum(Pxx) + 1e-12) # 归一化

        # 频谱重心
        spectral_centroid = np.sum(f * Pxx)
        # 频谱标准差
        spectral_std = np.sqrt(np.sum(((f - spectral_centroid)**2) * Pxx))
        # 频谱均方根频率
        rms_freq = np.sqrt(np.sum((f**2) * Pxx))

        return {
            "SpectralCentroid": spectral_centroid,
            "SpectralStd": spectral_std,
            "RMS_Freq": rms_freq
        }

    @staticmethod
    def extract_row(signal_data, fs=12000):
        """对单条信号进行全特征提取"""
        t_feats = FeatureExtractor.time_features(signal_data)
        f_feats = FeatureExtractor.freq_features(signal_data, fs)
        return {**t_feats, **f_feats}