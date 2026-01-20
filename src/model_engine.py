import lightgbm as lgb
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd


class ModelEngine:
    def __init__(self):
        # 使用 RobustScaler 抵抗离群点干扰 (符合工程实际)
        self.scaler = RobustScaler()
        self.model = None
        self.is_trained = False
        self.classes_ = None

    def _get_base_model(self):
        """
        获取基模型配置
        科学性优化：使用 standard GBDT 但配合 aggressive subsampling
        """
        return lgb.LGBMClassifier(
            boosting_type='gbdt',  # 标准 GBDT，稳定性最好
            objective='multiclass',

            # --- 容量设定 ---
            n_estimators=1500,  # 给予足够的迭代空间
            learning_rate=0.05,  # 较小的学习率保证收敛精度
            num_leaves=64,  # 适中的叶子节点数
            max_depth=10,  # 限制树深防止过拟合

            # --- 提速与泛化 (Bagging) ---
            # 【科学提速核心】每棵树只随机采样 30% 的数据
            # 这既能提速 3 倍，又能增加模型的多样性(Variance Reduction)
            subsample=0.3,
            subsample_freq=1,  # 每次迭代都重新采样
            colsample_bytree=0.7,  # 每棵树只看 70% 的特征

            # --- 离散化优化 ---
            max_bin=127,  # 适度降低直方图精度 (255->127)，对精度影响极小但显著提速

            class_weight='balanced',  # 解决类别不平衡
            reg_alpha=0.1,  # L1 正则
            reg_lambda=0.1,  # L2 正则
            n_jobs=-1,
            random_state=42,
            verbose=-1
        )

    def train_adaptive(self, X_source, y_source, X_target_unlabeled, progress_callback=None):
        """
        自适应迁移训练流程 (总耗时控制在 5 分钟内)
        """
        # 1. 归一化 (Fit Source)
        print(">>> [Phase 1/4] 特征空间对齐 (Robust Scaling)...")
        X_src_scaled = self.scaler.fit_transform(X_source)
        # Apply Transform to Target
        X_tgt_scaled = self.scaler.transform(X_target_unlabeled)

        # 2. 预热训练 (Source Only)
        print(">>> [Phase 2/4] 源域基模型预热训练...")
        model_v1 = self._get_base_model()

        # 验证集划分
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_src_scaled, y_source, test_size=0.1, random_state=42, stratify=y_source
        )

        # 初始训练 (早停设为 40 轮)
        model_v1.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(40, verbose=False)]
        )

        if progress_callback: progress_callback(40, 100)

        # 3. 高置信度伪标签筛选 (Pseudo Labeling)
        print(">>> [Phase 3/4] 目标域样本迁移筛选...")
        probs = model_v1.predict_proba(X_tgt_scaled)
        preds = model_v1.predict(X_tgt_scaled)

        # 【科学性修正】动态阈值
        # 只有置信度 > 0.95 的样本才被认为是“可靠”的，混入训练集
        confidence = np.max(probs, axis=1)
        high_conf_idx = np.where(confidence > 0.95)[0]

        print(f"    - 扫描目标域样本: {len(X_target_unlabeled)}")
        print(f"    - 筛选高可信样本: {len(high_conf_idx)} (Conf > 0.95)")

        if len(high_conf_idx) > 0:
            X_pseudo = X_tgt_scaled[high_conf_idx]
            y_pseudo = preds[high_conf_idx]

            # 混合数据集
            X_final = np.vstack((X_src_scaled, X_pseudo))
            y_final = np.concatenate((y_source, y_pseudo))
        else:
            print("    ! 未发现高置信度样本，保持纯源域训练")
            X_final = X_src_scaled
            y_final = y_source

        if progress_callback: progress_callback(70, 100)

        # 4. 自适应重训 (Retraining)
        print(">>> [Phase 4/4] 混合域自适应重训...")
        self.model = self._get_base_model()  # 重新初始化

        # 稍微放宽早停轮数，让模型适应新数据
        self.model.fit(
            X_final, y_final,
            eval_set=[(X_val, y_val)],  # 仍以源域验证集为基准，防止漂移
            callbacks=[lgb.early_stopping(50, verbose=False)]
        )

        self.is_trained = True
        self.classes_ = self.model.classes_

        if progress_callback: progress_callback(100, 100)
        print(f">>> 训练完成，最优迭代次数: {self.model.best_iteration_}")

    def evaluate_source(self, X_test, y_test):
        if not self.is_trained: return 0.0, "模型未训练"
        X_test_scaled = self.scaler.transform(X_test)
        y_pred = self.model.predict(X_test_scaled)
        return accuracy_score(y_test, y_pred), classification_report(y_test, y_pred)

    def diagnose_target(self, X_target):
        if not self.is_trained: raise Exception("模型未训练")
        X_target_scaled = self.scaler.transform(X_target)
        return self.model.predict(X_target_scaled), self.model.predict_proba(X_target_scaled)

    # 兼容普通训练接口 (如果用户没加载目标域)
    def train_source(self, X_train, y_train, progress_callback=None):
        print(">>> 执行标准源域训练 (无迁移增强)...")
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_train_scaled, y_train, test_size=0.1, random_state=42, stratify=y_train
        )
        self.model = self._get_base_model()

        def cb(env):
            if progress_callback:
                progress_callback(env.iteration + 1, env.end_iteration)

        self.model.fit(
            X_tr, y_tr,
            eval_set=[(X_val, y_val)],
            callbacks=[
                lgb.early_stopping(50, verbose=False),
                cb
            ]
        )
        self.is_trained = True
        self.classes_ = self.model.classes_