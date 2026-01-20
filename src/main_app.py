import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import threading
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import os

# 引入自定义模块 (确保这些文件在同一目录下)
from data_manager import DataManager
from model_engine import ModelEngine
from explainability import ExplainabilityModule

# ==================== 样式配置 ====================
COLOR_BG_SIDEBAR = "#2c3e50"  # 深蓝灰侧边栏
COLOR_BTN_NORMAL = "#2c3e50"  # 按钮默认
COLOR_BTN_HOVER = "#34495e"  # 按钮悬停
COLOR_BTN_ACTIVE = "#1abc9c"  # 按钮激活 (青色)
COLOR_TEXT_SIDEBAR = "white"
COLOR_BG_MAIN = "#f5f6fa"  # 主区域背景 (极浅灰)
FONT_TITLE = ("微软雅黑", 12, "bold")
FONT_NORMAL = ("微软雅黑", 10)
FONT_LOG = ("Consolas", 10)  # 等宽字体用于日志


class ModernButton(tk.Button):
    """自定义扁平化侧边栏按钮"""

    def __init__(self, master, text, command, icon_char=""):
        super().__init__(master, text=f" {icon_char}  {text}", command=command,
                         font=FONT_NORMAL, bg=COLOR_BTN_NORMAL, fg=COLOR_TEXT_SIDEBAR,
                         bd=0, activebackground=COLOR_BTN_ACTIVE, activeforeground="white",
                         anchor="w", padx=20, pady=12, cursor="hand2")
        self.bind("<Enter>", self.on_enter)
        self.bind("<Leave>", self.on_leave)

    def on_enter(self, e):
        if self['bg'] != COLOR_BTN_ACTIVE: self['bg'] = COLOR_BTN_HOVER

    def on_leave(self, e):
        if self['bg'] != COLOR_BTN_ACTIVE: self['bg'] = COLOR_BTN_NORMAL

    def set_active(self, active=True):
        if active:
            self.config(bg=COLOR_BTN_ACTIVE, font=("微软雅黑", 10, "bold"))
        else:
            self.config(bg=COLOR_BTN_NORMAL, font=FONT_NORMAL)


class MainApp:
    def __init__(self, root):
        self.root = root
        self.root.title("高铁轴承智能故障诊断系统 v4.0 Ultimate")
        self.root.geometry("1400x850")  # 宽屏设计

        # --- 后台核心模块 ---
        self.data_manager = DataManager()
        self.model_engine = ModelEngine()
        self.explainer_mod = None

        # --- 运行时数据缓存 ---
        self.df_source_train = None
        self.df_source_test = None
        self.y_source_train = None
        self.y_source_test = None
        self.df_target = None
        self.target_preds = None

        # 辅助数据 (用于迁移学习)
        self.df_target_unlabeled_raw = None

        # --- 界面初始化 ---
        self.setup_layout()  # 搭建骨架
        self.init_all_pages()  # 初始化所有页面(隐藏状态)
        self.switch_page("data")  # 默认进入第一页

    # ==================== 1. 整体布局框架 ====================
    def setup_layout(self):
        # 1.1 左侧侧边栏
        self.sidebar = tk.Frame(self.root, bg=COLOR_BG_SIDEBAR, width=260)
        self.sidebar.pack(side=tk.LEFT, fill=tk.Y)
        self.sidebar.pack_propagate(False)

        # Logo 区
        tk.Label(self.sidebar, text="🚄 故障诊断平台",
                 bg=COLOR_BG_SIDEBAR, fg="white", font=("微软雅黑", 16, "bold"), pady=40).pack(fill=tk.X)

        # 导航按钮
        self.nav_btns = {}
        self.nav_btns["data"] = ModernButton(self.sidebar, "数据预处理", lambda: self.switch_page("data"), "🛠️")
        self.nav_btns["data"].pack(fill=tk.X)

        self.nav_btns["train"] = ModernButton(self.sidebar, "模型训练", lambda: self.switch_page("train"), "🧠")
        self.nav_btns["train"].pack(fill=tk.X)

        self.nav_btns["diag"] = ModernButton(self.sidebar, "迁移诊断", lambda: self.switch_page("diag"), "⚡")
        self.nav_btns["diag"].pack(fill=tk.X)

        self.nav_btns["shap"] = ModernButton(self.sidebar, "可解释性分析", lambda: self.switch_page("shap"), "📊")
        self.nav_btns["shap"].pack(fill=tk.X)

        # 底部版权
        tk.Label(self.sidebar, text="System Ready | V4.0", bg=COLOR_BG_SIDEBAR, fg="#95a5a6", font=("Arial", 8)).pack(
            side=tk.BOTTOM, pady=20)

        # 1.2 右侧主工作区
        self.main_area = tk.Frame(self.root, bg=COLOR_BG_MAIN)
        self.main_area.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # 顶部 Header
        self.header = tk.Frame(self.main_area, bg="white", height=60, bd=1, relief="solid")
        self.header.pack(fill=tk.X, padx=20, pady=20)

        self.lbl_page_title = tk.Label(self.header, text="首页", bg="white", font=("微软雅黑", 18, "bold"),
                                       fg="#2c3e50")
        self.lbl_page_title.pack(side=tk.LEFT, padx=20, pady=10)

        self.lbl_sys_status = tk.Label(self.header, text="系统空闲", bg="#2ecc71", fg="white", padx=10, pady=2,
                                       font=("微软雅黑", 9))
        self.lbl_sys_status.pack(side=tk.RIGHT, padx=20)

        # 页面容器 (用于堆叠不同页面)
        self.page_container = tk.Frame(self.main_area, bg=COLOR_BG_MAIN)
        self.page_container.pack(fill=tk.BOTH, expand=True, padx=20, pady=(0, 20))

    def init_all_pages(self):
        """一次性创建所有页面，切换时只隐藏不销毁，保留状态"""
        self.pages = {}

        self.pages["data"] = tk.Frame(self.page_container, bg=COLOR_BG_MAIN)
        self.build_data_page(self.pages["data"])

        self.pages["train"] = tk.Frame(self.page_container, bg=COLOR_BG_MAIN)
        self.build_train_page(self.pages["train"])

        self.pages["diag"] = tk.Frame(self.page_container, bg=COLOR_BG_MAIN)
        self.build_diag_page(self.pages["diag"])

        self.pages["shap"] = tk.Frame(self.page_container, bg=COLOR_BG_MAIN)
        self.build_shap_page(self.pages["shap"])

    def switch_page(self, page_name):
        # 1. 隐藏所有
        for frame in self.pages.values(): frame.pack_forget()
        # 2. 显示目标
        if page_name in self.pages: self.pages[page_name].pack(fill=tk.BOTH, expand=True)
        # 3. 更新按钮样式
        for btn in self.nav_btns.values(): btn.set_active(False)
        if page_name in self.nav_btns: self.nav_btns[page_name].set_active(True)
        # 4. 更新标题
        titles = {
            "data": "问题1: 数据分析与预处理流水线",
            "train": "问题2: 模型构建与自适应训练",
            "diag": "问题3: 目标域迁移诊断",
            "shap": "问题4: 诊断结果可解释性 (XAI)"
        }
        self.lbl_page_title.config(text=titles.get(page_name, ""))

    # ==================== 2. 页面构建逻辑 ====================

    # --- Tab 1: 数据预处理 (支持文件夹递归 + 分步处理) ---
    def build_data_page(self, parent):
        # 左右分栏
        left_pane = tk.Frame(parent, bg=COLOR_BG_MAIN, width=420)
        left_pane.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 10))
        right_pane = tk.Frame(parent, bg=COLOR_BG_MAIN)
        right_pane.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # [左侧] 数据集背景卡片
        info_card = tk.LabelFrame(left_pane, text="数据集背景 (Context)", bg="white", font=FONT_TITLE, fg="#34495e",
                                  padx=10, pady=10)
        info_card.pack(fill=tk.X, pady=(0, 20))

        txt_info = tk.Text(info_card, height=10, width=45, font=("微软雅黑", 9), bg="#fdfefe", relief=tk.FLAT,
                           wrap=tk.WORD)
        txt_info.pack(fill=tk.BOTH)
        txt_info.insert(tk.END, self.data_manager.get_dataset_intro("source"))
        txt_info.config(state=tk.DISABLED)

        # [左侧] 流水线控制卡片
        pipe_card = tk.LabelFrame(left_pane, text="预处理流水线 (Pipeline)", bg="white", font=FONT_TITLE, fg="#e67e22",
                                  padx=10, pady=10)
        pipe_card.pack(fill=tk.BOTH, expand=True)

        # 步骤1：加载
        load_frame = tk.Frame(pipe_card, bg="white")
        load_frame.pack(fill=tk.X, pady=5)
        self.btn_load_dir = ttk.Button(load_frame, text="1. 加载文件夹 (递归)", command=self.step_load_dir)
        self.btn_load_dir.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 2))
        self.btn_load_file = ttk.Button(load_frame, text="或 单文件", command=self.step_load_file)
        self.btn_load_file.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(2, 0))

        # 步骤2-4
        self.btn_resample = ttk.Button(pipe_card, text="2. 重采样 (32kHz)", command=self.step_resample,
                                       state=tk.DISABLED)
        self.btn_resample.pack(fill=tk.X, pady=5)

        self.btn_clean = ttk.Button(pipe_card, text="3. 异常值清洗 (3σ)", command=self.step_clean, state=tk.DISABLED)
        self.btn_clean.pack(fill=tk.X, pady=5)

        self.btn_std = ttk.Button(pipe_card, text="4. Z-Score 标准化", command=self.step_std, state=tk.DISABLED)
        self.btn_std.pack(fill=tk.X, pady=5)

        tk.Label(pipe_card, text="---", bg="white").pack(pady=5)

        # 最终确认
        self.btn_finalize = ttk.Button(pipe_card, text="✅ 确认并生成训练集", command=self.step_finalize,
                                       state=tk.DISABLED)
        self.btn_finalize.pack(fill=tk.X, pady=5)

        # [右侧] 预览与日志
        preview_frame = tk.Frame(right_pane, bg="white", height=350)
        preview_frame.pack(fill=tk.X, pady=(0, 10))
        preview_frame.pack_propagate(False)
        tk.Label(preview_frame, text="数据实时预览", bg="white", font=("微软雅黑", 10, "bold")).pack(anchor="w",
                                                                                                     padx=10, pady=5)
        self.tree_data = self.create_treeview(preview_frame)

        log_frame = tk.LabelFrame(right_pane, text="处理日志 (Process Log)", bg="white", font=FONT_TITLE)
        log_frame.pack(fill=tk.BOTH, expand=True)
        self.txt_data_log = tk.Text(log_frame, bg="#f4f6f7", font=FONT_LOG)
        self.txt_data_log.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    # --- Tab 2: 模型训练 (支持自适应) ---
    def build_train_page(self, parent):
        card = tk.Frame(parent, bg="white", bd=0, padx=20, pady=20)
        card.pack(fill=tk.X)

        tk.Label(card, text="训练配置 (LightGBM)", bg="white", font=FONT_TITLE).pack(anchor="w", pady=(0, 10))

        # 辅助数据加载
        tips = tk.Label(card, text="💡 提示: 加载无标签目标域数据可启用【伪标签迁移学习】以提升精度。", bg="#eaf2f8",
                        fg="#2980b9", padx=10, pady=5)
        tips.pack(fill=tk.X, pady=5)

        self.btn_load_unlabeled = ttk.Button(card, text="📂 加载目标域辅助数据 (可选)",
                                             command=self.load_unlabeled_target)
        self.btn_load_unlabeled.pack(anchor="w", pady=5)
        self.lbl_unlabeled_status = tk.Label(card, text="未加载 (将执行标准源域训练)", bg="white", fg="#95a5a6")
        self.lbl_unlabeled_status.pack(anchor="w")

        tk.Frame(card, height=10, bg="white").pack()  # Spacer

        # 启动按钮
        self.btn_start_train = ttk.Button(card, text="🚀 启动训练", command=self.start_training_thread)
        self.btn_start_train.pack(anchor="w")

        # 进度条
        tk.Label(card, text="训练进度:", bg="white").pack(anchor="w", pady=(15, 5))
        self.progress_bar = ttk.Progressbar(card, orient="horizontal", length=600, mode="determinate")
        self.progress_bar.pack(fill=tk.X)
        self.lbl_progress_txt = tk.Label(card, text="0%", bg="white", fg="#1abc9c", font=("Arial", 12, "bold"))
        self.lbl_progress_txt.pack(anchor="e")

        # 极客风日志
        log_frame = tk.LabelFrame(parent, text="系统终端 (Terminal)", bg="white", font=FONT_TITLE, bd=0)
        log_frame.pack(fill=tk.BOTH, expand=True, pady=20)

        self.txt_train_log = tk.Text(log_frame, bg="#1e1e1e", fg="#00ff00", font=FONT_LOG, insertbackground="white")
        self.txt_train_log.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

    # --- Tab 3: 诊断页面 ---
    def build_diag_page(self, parent):
        bar = tk.Frame(parent, bg="white", padx=20, pady=20)
        bar.pack(fill=tk.X)

        ttk.Button(bar, text="📂 加载待诊断数据", command=self.load_target_data).pack(side=tk.LEFT, padx=10)
        ttk.Button(bar, text="⚡ 执行智能诊断", command=self.run_diagnosis).pack(side=tk.LEFT, padx=10)

        res_frame = tk.Frame(parent, bg="white", pady=20)
        res_frame.pack(fill=tk.BOTH, expand=True, pady=20)

        tk.Label(res_frame, text="诊断结果列表", bg="white", font=FONT_TITLE).pack(anchor="w", padx=10)
        self.tree_diag = self.create_treeview(res_frame)

    # --- Tab 4: SHAP 解释 ---
    def build_shap_page(self, parent):
        bar = tk.Frame(parent, bg="white", padx=20, pady=10)
        bar.pack(fill=tk.X)

        tk.Label(bar, text="样本索引 ID:", bg="white").pack(side=tk.LEFT)
        self.ent_shap_idx = ttk.Entry(bar, width=10)
        self.ent_shap_idx.pack(side=tk.LEFT, padx=10)
        ttk.Button(bar, text="生成归因瀑布图", command=self.show_shap).pack(side=tk.LEFT)

        self.plot_frame = tk.Frame(parent, bg="white")
        self.plot_frame.pack(fill=tk.BOTH, expand=True, pady=20)
        tk.Label(self.plot_frame, text="等待生成图表...", bg="white", fg="#bdc3c7", font=("微软雅黑", 14)).pack(
            expand=True)

    # ==================== 3. 业务逻辑实现 ====================

    # --- 通用工具 ---
    def create_treeview(self, parent):
        tree = ttk.Treeview(parent, show='headings', selectmode="browse")
        ys = ttk.Scrollbar(parent, orient="vertical", command=tree.yview)
        xs = ttk.Scrollbar(parent, orient="horizontal", command=tree.xview)
        tree.configure(yscroll=ys.set, xscroll=xs.set)
        tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        ys.pack(side=tk.RIGHT, fill=tk.Y)
        xs.pack(side=tk.BOTTOM, fill=tk.X)
        return tree

    def log_data(self, msg):
        self.txt_data_log.insert(tk.END, f">> {msg}\n")
        self.txt_data_log.see(tk.END)

    def update_data_preview(self, df):
        t = self.tree_data
        t.delete(*t.get_children())
        t['columns'] = list(df.columns)
        for c in df.columns[:10]:  # 只显示前10列
            t.heading(c, text=c)
            t.column(c, width=80)
        for _, r in df.head(30).iterrows():
            t.insert("", "end", values=list(r))

    # --- Tab 1 逻辑 ---
    def step_load_dir(self):
        path = filedialog.askdirectory()
        if path: self._perform_load(path)

    def step_load_file(self):
        path = filedialog.askopenfilename(filetypes=[("Data", "*.csv *.mat")])
        if path: self._perform_load(path)

    def _perform_load(self, path):
        def _task():
            try:
                self.root.after(0, lambda: self.log_data(f"正在加载路径: {path} ..."))
                rows_shape = self.data_manager.load_data_from_path(path)
                self.root.after(0, lambda: self._on_load_success(rows_shape))
            except Exception as e:
                self.root.after(0, lambda: messagebox.showerror("错误", str(e)))

        threading.Thread(target=_task, daemon=True).start()

    def _on_load_success(self, shape):
        self.log_data(f"加载成功! 数据形状: {shape}")
        self.update_data_preview(self.data_manager.df_current)
        self.btn_resample.config(state=tk.NORMAL)
        self.lbl_sys_status.config(text="数据已加载", bg="#1abc9c")

    def step_resample(self):
        try:
            msg = self.data_manager.step_resample()
            self.log_data(msg)
            self.update_data_preview(self.data_manager.df_current)
            self.btn_resample.config(state=tk.DISABLED)
            self.btn_clean.config(state=tk.NORMAL)
        except Exception as e:
            self.log_data(f"Error: {e}")

    def step_clean(self):
        try:
            msg = self.data_manager.step_outlier_clean()
            self.log_data(msg)
            self.update_data_preview(self.data_manager.df_current)
            self.btn_clean.config(state=tk.DISABLED)
            self.btn_std.config(state=tk.NORMAL)
        except Exception as e:
            self.log_data(f"Error: {e}")

    def step_std(self):
        try:
            msg = self.data_manager.step_standardize()
            self.log_data(msg)
            self.update_data_preview(self.data_manager.df_current)
            self.btn_std.config(state=tk.DISABLED)
            self.btn_finalize.config(state=tk.NORMAL)
        except Exception as e:
            self.log_data(f"Error: {e}")

    def step_finalize(self):
        try:
            # 准备数据
            df = self.data_manager.df_current
            y_col = self.data_manager.label_column

            if y_col and y_col in df.columns:
                from sklearn.model_selection import train_test_split
                X = df.drop(columns=[y_col])
                y = df[y_col]
                self.df_source_train, self.df_source_test, self.y_source_train, self.y_source_test = \
                    train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
            else:
                self.log_data("警告: 未检测到标签列，无法自动划分训练集。")
                self.df_source_train = df
                self.y_source_train = pd.Series([0] * len(df))  # 伪标签防止报错

            self.log_data("✅ 预处理流水线结束。数据已就绪。")
            messagebox.showinfo("完成", "预处理完成，请前往【模型训练】页面。")
            self.switch_page("train")
        except Exception as e:
            messagebox.showerror("错误", str(e))

    # --- Tab 2 逻辑 ---
    def load_unlabeled_target(self):
        path = filedialog.askopenfilename(filetypes=[("Data", "*.csv *.mat")])
        if not path: return
        try:
            # 复用 DataManager 读取逻辑，但不影响主流程 df_current
            # 我们需要一个临时的 DataManager 实例或者直接调底层函数
            # 这里简单处理：直接调 load_data_from_path 然后取 df_current，最后还原
            backup_df = self.data_manager.df_current
            self.data_manager.load_data_from_path(path)
            self.df_target_unlabeled_raw = self.data_manager.df_current.copy()
            self.data_manager.df_current = backup_df  # 还原

            self.lbl_unlabeled_status.config(text=f"已加载: {len(self.df_target_unlabeled_raw)} 样本", fg="#27ae60")
        except Exception as e:
            messagebox.showerror("辅助数据加载失败", str(e))

    def start_training_thread(self):
        if self.df_source_train is None:
            messagebox.showwarning("提示", "请先在【数据预处理】页完成数据准备")
            return

        self.btn_start_train.config(state=tk.DISABLED, text="⏳ 正在训练...")
        self.lbl_sys_status.config(text="模型训练中...", bg="#e67e22")
        self.txt_train_log.delete(1.0, tk.END)
        self.txt_train_log.insert(tk.END, ">>> 初始化 LightGBM 训练进程...\n")

        threading.Thread(target=self.run_training, daemon=True).start()

    def run_training(self):
        try:
            def callback(curr, total):
                p = (curr / total) * 100
                self.root.after(0, lambda: self.update_progress(p))

            # 判断是否自适应
            if self.df_target_unlabeled_raw is not None:
                self.root.after(0, lambda: self.txt_train_log.insert(tk.END,
                                                                     ">>> 检测到辅助数据，启用【自适应伪标签迁移】...\n"))
                # 对齐特征
                feats = self.data_manager.feature_columns
                df_tgt = self.df_target_unlabeled_raw.copy()
                # 简单对齐：缺少的列补0，多余的列扔掉
                X_tgt = pd.DataFrame(0, index=df_tgt.index, columns=feats)
                common_cols = list(set(df_tgt.columns) & set(feats))
                X_tgt[common_cols] = df_tgt[common_cols]

                self.model_engine.train_adaptive(self.df_source_train, self.y_source_train, X_tgt, callback)
            else:
                self.root.after(0, lambda: self.txt_train_log.insert(tk.END,
                                                                     ">>> 未检测到辅助数据，启用【标准源域训练】...\n"))
                self.model_engine.train_source(self.df_source_train, self.y_source_train, callback)

            acc, report = self.model_engine.evaluate_source(self.df_source_test, self.y_source_test)
            self.explainer_mod = ExplainabilityModule(self.model_engine)

            self.root.after(0, lambda: self.finish_training(acc, report))

        except Exception as e:
            # import traceback; traceback.print_exc()
            self.root.after(0, lambda: self.fail_training(str(e)))

    def update_progress(self, val):
        self.progress_bar["value"] = val
        self.lbl_progress_txt.config(text=f"{val:.1f}%")

    def finish_training(self, acc, report):
        self.btn_start_train.config(state=tk.NORMAL, text="🚀 重新训练")
        self.lbl_sys_status.config(text="模型就绪", bg="#2ecc71")
        self.progress_bar["value"] = 100
        self.lbl_progress_txt.config(text="100%")
        self.txt_train_log.insert(tk.END, f"\n[SUCCESS] 训练完成！\n测试集准确率: {acc:.4f}\n{report}\n")
        messagebox.showinfo("完成", "模型训练完成")

    def fail_training(self, msg):
        self.btn_start_train.config(state=tk.NORMAL, text="🚀 开始训练")
        self.lbl_sys_status.config(text="错误", bg="#c0392b")
        self.txt_train_log.insert(tk.END, f"\n[ERROR] {msg}\n")
        messagebox.showerror("训练出错", msg)

    # --- Tab 3 & 4 逻辑 ---
    def load_target_data(self):
        path = filedialog.askopenfilename()
        if not path: return
        try:
            # 借用 DataManager 读取，但不改变 df_current
            # 这里为了简单，直接读
            if path.endswith(".csv"):
                df = pd.read_csv(path)
            elif path.endswith(".mat"):
                df = self.data_manager._read_single_file(path)
            else:
                return

            self.df_target = df

            # 更新预览
            t = self.tree_diag
            t.delete(*t.get_children())
            t['columns'] = list(df.columns)
            for c in df.columns[:10]:
                t.heading(c, text=c);
                t.column(c, width=80)
            for _, r in df.head(30).iterrows():
                t.insert("", "end", values=list(r))

        except Exception as e:
            messagebox.showerror("错误", str(e))

    def run_diagnosis(self):
        if self.df_target is None or not self.model_engine.is_trained:
            return messagebox.showerror("错误", "数据未加载或模型未训练")
        try:
            # 对齐
            feats = self.data_manager.feature_columns
            if not feats: return

            X_tgt = pd.DataFrame(0, index=self.df_target.index, columns=feats)
            common = list(set(self.df_target.columns) & set(feats))
            X_tgt[common] = self.df_target[common]

            preds, _ = self.model_engine.diagnose_target(X_tgt)
            self.target_preds = preds

            disp = self.df_target.copy()
            disp.insert(0, "PRED_RESULT", preds)

            # 刷新
            t = self.tree_diag
            t.delete(*t.get_children())
            t['columns'] = list(disp.columns)
            for c in disp.columns[:10]:
                t.heading(c, text=c);
                t.column(c, width=80)
            for _, r in disp.head(30).iterrows():
                t.insert("", "end", values=list(r))

            messagebox.showinfo("诊断完成", "已生成诊断结果")
        except Exception as e:
            messagebox.showerror("错误", str(e))

    def show_shap(self):
        if self.df_target is None: return
        try:
            idx = int(self.ent_shap_idx.get())
            # 构造输入
            feats = self.data_manager.feature_columns
            row = self.df_target.iloc[idx]
            # 对齐
            row_aligned = pd.Series(0, index=feats)
            common = list(set(row.index) & set(feats))
            row_aligned[common] = row[common]

            shap_obj = self.explainer_mod.explain_single_sample(row_aligned, feats)

            for w in self.plot_frame.winfo_children(): w.destroy()
            fig = self.explainer_mod.plot_waterfall(shap_obj)
            canvas = FigureCanvasTkAgg(fig, master=self.plot_frame)
            canvas.draw()
            canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        except Exception as e:
            messagebox.showerror("错误", str(e))


if __name__ == "__main__":
    # Windows 高分屏适配
    try:
        from ctypes import windll

        windll.shcore.SetProcessDpiAwareness(1)
    except:
        pass

    # 解决中文乱码
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial']
    plt.rcParams['axes.unicode_minus'] = False

    root = tk.Tk()
    app = MainApp(root)
    root.mainloop()