import shap
import matplotlib.pyplot as plt
import numpy as np
import lightgbm as lgb


class ExplainabilityModule:
    def __init__(self, model_engine):
        self.model = model_engine.model
        self.scaler = model_engine.scaler
        self.explainer = None

    def prepare_explainer(self):
        if self.explainer is None:
            # TreeExplainer 完美支持 LightGBM
            self.explainer = shap.TreeExplainer(self.model)

    def explain_single_sample(self, X_sample_row, feature_names):
        self.prepare_explainer()

        # 归一化输入
        X_input = np.array(X_sample_row).reshape(1, -1)
        X_scaled = self.scaler.transform(X_input)

        # 计算 SHAP
        shap_values = self.explainer(X_scaled)
        shap_values.feature_names = feature_names

        return shap_values[0]

    def plot_waterfall(self, shap_obj, class_index=0):
        fig, ax = plt.subplots(figsize=(8, 6))

        # LightGBM 二分类只返回一维 SHAP 值，多分类返回 (n_features, n_classes)
        if len(shap_obj.values.shape) > 1:
            # 多分类
            from shap import Explanation
            idx = class_index if class_index < shap_obj.values.shape[1] else 0
            sv_slice = Explanation(
                values=shap_obj.values[:, idx],
                base_values=shap_obj.base_values[idx],
                data=shap_obj.data,
                feature_names=shap_obj.feature_names
            )
            shap.plots.waterfall(sv_slice, max_display=10, show=False)
        else:
            # 二分类
            shap.plots.waterfall(shap_obj, max_display=10, show=False)

        plt.tight_layout()
        return fig