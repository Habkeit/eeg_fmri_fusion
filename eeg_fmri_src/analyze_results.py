import os
import sys
import numpy as np
import pandas as pd

# Thiết lập backend headless ngay trước khi import pyplot theo yêu cầu
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, brier_score_loss
)

# Cấu hình xuất chuẩn UTF-8 trên Windows console
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

# ==============================================================================
# HẰNG SỐ & CẤU HÌNH THƯ MỤC
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FEATURES_DIR = os.path.join(BASE_DIR, "results", "features")
EVAL_DIR = os.path.join(BASE_DIR, "results", "evaluation")
FIGURES_DIR = os.path.join(BASE_DIR, "results", "figures")

MODES = ['eeg_only', 'fmri_only', 'late_fusion']
MODE_LABELS = {
    'eeg_only': 'EEG-Only',
    'fmri_only': 'fMRI-Only',
    'late_fusion': 'Late Fusion'
}
PALETTE = {
    'eeg_only': '#1f77b4',   # Xanh dương
    'fmri_only': '#ff7f0e',  # Cam
    'late_fusion': '#2ca02c' # Xanh lá
}

EEG_CHANNELS = ['FC1', 'FC2', 'C1', 'C2', 'C3', 'C4', 'CP1', 'CP2']
EEG_FEATURE_NAMES = (
    [f"Mu_Mean_{ch}" for ch in EEG_CHANNELS] +
    [f"Beta_Mean_{ch}" for ch in EEG_CHANNELS] +
    [f"Mu_SD_{ch}" for ch in EEG_CHANNELS] +
    [f"Beta_SD_{ch}" for ch in EEG_CHANNELS]
)
FMRI_FEATURE_NAMES = [
    'Precentral_L', 
    'Precentral_R', 
    'Supp_Motor_Area_L', 
    'Supp_Motor_Area_R'
]

# Cấu hình phong cách biểu đồ học thuật
sns.set_theme(style='whitegrid', font='sans-serif')
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 13,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.titlesize': 14
})

# ==============================================================================
# 1. HÀM TẢI & XÁC MINH TỆP DỮ LIỆU ĐẦU VÀO
# ==============================================================================
def load_evaluation_data():
    """Tải và kiểm tra sự tồn tại của 3 tệp kết quả từ results/evaluation/."""
    metrics_path = os.path.join(EVAL_DIR, 'loso_metrics_by_subject.csv')
    preds_path = os.path.join(EVAL_DIR, 'loso_predictions.csv')
    weights_path = os.path.join(EVAL_DIR, 'loso_weights.npz')

    for p in [metrics_path, preds_path, weights_path]:
        if not os.path.exists(p):
            print(f"LỖI: Không tìm thấy tệp đầu vào cần thiết: {p}")
            print("Vui lòng chạy 'python src/train_loso.py' trước để tạo kết quả đánh giá.")
            sys.exit(1)

    df_metrics = pd.read_csv(metrics_path)
    df_preds = pd.read_csv(preds_path)
    weights_dict = np.load(weights_path)
    
    os.makedirs(FIGURES_DIR, exist_ok=True)
    return df_metrics, df_preds, weights_dict

# ==============================================================================
# PHẦN A: THỐNG KÊ TỔNG HỢP & KIỂM ĐỊNH GIẢ THUYẾT BẮT CẶP
# ==============================================================================
def compute_summary_metrics(df_metrics, df_preds):
    """Tính toán và in bảng tổng hợp Mean ± SD, Median [IQR], Min-Max và Brier Score."""
    print("\n" + "=" * 80)
    print("=== PHẦN A: BẢNG TỔNG HỢP HIỆU NĂNG 3 NHÁNH (9-FOLD LOSO-CV) ===")
    print("=" * 80)

    # 1. Tính Brier Score theo từng subject và mode từ loso_predictions.csv
    brier_records = []
    subjects = sorted(df_preds['subject_id'].unique())
    for sub in subjects:
        sub_preds = df_preds[df_preds['subject_id'] == sub]
        y_true = sub_preds['true_label'].values
        for mode in MODES:
            prob_col = f"prob_{mode}"
            if prob_col in sub_preds.columns:
                bs = brier_score_loss(y_true, sub_preds[prob_col].values)
                brier_records.append({'subject_id': sub, 'mode': mode, 'brier_score': bs})
    df_brier = pd.DataFrame(brier_records)

    # Gộp brier_score vào df_metrics
    df_merged = pd.merge(df_metrics, df_brier, on=['subject_id', 'mode'])

    target_metrics = ['balanced_acc', 'accuracy', 'f1_score', 'roc_auc', 'brier_score']
    metric_labels = {
        'balanced_acc': 'Balanced Acc',
        'accuracy': 'Accuracy',
        'f1_score': 'F1-Score',
        'roc_auc': 'ROC-AUC',
        'brier_score': 'Brier Score'
    }

    summary_rows = []
    print(f"{'Chế độ':<16} | {'Chỉ số':<14} | {'Mean ± SD':<18} | {'Median [IQR]':<18} | {'Min – Max':<14}")
    print("-" * 86)

    for mode in MODES:
        sub_df = df_merged[df_merged['mode'] == mode]
        for met in target_metrics:
            vals = sub_df[met].values
            mean_v = np.mean(vals)
            std_v = np.std(vals, ddof=1)
            med_v = np.median(vals)
            q25, q75 = np.percentile(vals, [25, 75])
            iqr_v = q75 - q25
            min_v = np.min(vals)
            max_v = np.max(vals)

            summary_rows.append({
                'mode': mode,
                'metric': met,
                'mean': mean_v,
                'std': std_v,
                'median': med_v,
                'iqr': iqr_v,
                'min': min_v,
                'max': max_v
            })

            print(f"{MODE_LABELS[mode]:<16} | {metric_labels[met]:<14} | "
                  f"{mean_v:.3f} ± {std_v:.3f}    | "
                  f"{med_v:.3f} [{q25:.3f}–{q75:.3f}] | "
                  f"{min_v:.3f} – {max_v:.3f}")
        print("-" * 86)

    summary_csv = os.path.join(EVAL_DIR, 'loso_summary_detailed.csv')
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    print(f"-> Đã lưu bảng thống kê chi tiết (kèm Brier Score) ra: {summary_csv}")

    return df_merged

def run_paired_statistical_tests(df_metrics):
    """
    Thực hiện kiểm định giả thuyết bắt cặp (Wilcoxon, Paired t-test) và đếm Win/Tie/Loss.
    Sử dụng df_metrics.pivot(index='subject_id', columns='mode', values=metric) để đảm bảo ghép cặp chuẩn xác.
    """
    print("\n" + "=" * 80)
    print("=== KIỂM ĐỊNH GIẢ THUYẾT BẮT CẶP (PAIRED STATISTICAL TESTS) ===")
    print("=" * 80)

    pairs = [
        ('late_fusion', 'eeg_only'),
        ('late_fusion', 'fmri_only'),
        ('eeg_only', 'fmri_only')
    ]
    test_metrics = ['balanced_acc', 'roc_auc']
    test_results = []

    for metric in test_metrics:
        # PIVOT bảng theo subject_id đảm bảo ghép đúng cặp 100%
        df_piv = df_metrics.pivot(index='subject_id', columns='mode', values=metric)

        print(f"\n--- ĐỘ ĐO: {metric.upper()} ---")
        for mode_a, mode_b in pairs:
            vec_a = df_piv[mode_a].values
            vec_b = df_piv[mode_b].values
            diff = vec_a - vec_b
            mean_diff = np.mean(diff)
            std_diff = np.std(diff, ddof=1)

            # Đếm số đối tượng Thắng / Hòa / Thua
            wins = int(np.sum(diff > 1e-6))
            ties = int(np.sum(np.abs(diff) <= 1e-6))
            losses = int(np.sum(diff < -1e-6))

            # 1. Wilcoxon signed-rank test (xử lý ngoại lệ nếu toàn bộ diff == 0)
            if np.all(np.abs(diff) < 1e-6):
                w_stat, w_p = np.nan, 1.0
            else:
                try:
                    w_res = stats.wilcoxon(vec_a, vec_b)
                    w_stat, w_p = w_res.statistic, w_res.pvalue
                except Exception as e:
                    w_stat, w_p = np.nan, 1.0

            # 2. Paired Student's t-test
            t_res = stats.ttest_rel(vec_a, vec_b)
            t_stat, t_p = t_res.statistic, t_res.pvalue

            test_results.append({
                'metric': metric,
                'comparison': f"{MODE_LABELS[mode_a]} vs {MODE_LABELS[mode_b]}",
                'mode_a': mode_a,
                'mode_b': mode_b,
                'mean_a': np.mean(vec_a),
                'mean_b': np.mean(vec_b),
                'mean_diff': mean_diff,
                'std_diff': std_diff,
                'wins': wins,
                'ties': ties,
                'losses': losses,
                'wilcoxon_stat': w_stat,
                'wilcoxon_p': w_p,
                'paired_t_stat': t_stat,
                'paired_t_p': t_p
            })

            sig_w = "*" if w_p < 0.05 else "n.s."
            sig_t = "*" if t_p < 0.05 else "n.s."
            print(f"[{MODE_LABELS[mode_a]} vs {MODE_LABELS[mode_b]}]:")
            print(f"   Hiệu số (Diff): {mean_diff:+.3f} ± {std_diff:.3f} | Win/Tie/Loss: {wins}/{ties}/{losses}")
            print(f"   Wilcoxon signed-rank: W = {w_stat:.1f}, p = {w_p:.4f} ({sig_w})")
            print(f"   Paired t-test       : t = {t_stat:.3f}, p = {t_p:.4f} ({sig_t})")

    df_test_res = pd.DataFrame(test_results)
    csv_out = os.path.join(EVAL_DIR, 'statistical_tests.csv')
    df_test_res.to_csv(csv_out, index=False)
    print(f"\n-> Đã lưu kết quả kiểm định giả thuyết ra: {csv_out}")
    return df_test_res

# ==============================================================================
# PHẦN B: KẾT XUẤT 5 BIỂU ĐỒ HIỆU NĂNG (RESULTS/FIGURES/)
# ==============================================================================
def plot_fig1_subject_comparison(df_metrics):
    """Fig 1: Grouped bar chart so sánh Balanced Accuracy của 9 đối tượng trên 3 nhánh."""
    fig, ax = plt.subplots(figsize=(11, 6))

    subjects = sorted(df_metrics['subject_id'].unique())
    x = np.arange(len(subjects))
    bar_width = 0.26

    df_piv = df_metrics.pivot(index='subject_id', columns='mode', values='balanced_acc')

    for i, mode in enumerate(MODES):
        offset = (i - 1) * bar_width
        vals = df_piv[mode].loc[subjects].values * 100
        bars = ax.bar(x + offset, vals, width=bar_width, label=MODE_LABELS[mode],
                      color=PALETTE[mode], edgecolor='black', alpha=0.9, linewidth=0.8)
        
        # Thêm nhãn số % trên đầu mỗi cột
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., h + 1.2, f"{h:.0f}%",
                    ha='center', va='bottom', fontsize=8.5, rotation=0)

    # Đường nét đứt Chance Level 50%
    ax.axhline(50, color='gray', linestyle='--', linewidth=1.5, label='Chance Level (50%)')

    ax.set_xticks(x)
    ax.set_xticklabels([s.replace('sub-', '') for s in subjects], fontweight='bold')
    ax.set_xlabel("Participant ID (LOSO Test Fold)", fontweight='bold')
    ax.set_ylabel("Balanced Accuracy (%)", fontweight='bold')
    ax.set_title("Subject-Level Balanced Accuracy across Decoding Modes (LOSO-CV)", fontweight='bold', pad=32)
    ax.set_ylim(35, 112)
    ax.legend(frameon=True, facecolor='white', framealpha=0.9,
              loc='upper center', bbox_to_anchor=(0.5, 1.02), ncol=4)

    out_path = os.path.join(FIGURES_DIR, "fig1_subject_comparison.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Fig 1] Saved: {out_path}")

def plot_fig2_performance_distribution(df_metrics, df_tests):
    """Fig 2: 1x2 Boxplot + Swarmplot (showfliers=False) kèm chú thích p-value Wilcoxon."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    plot_configs = [
        (ax1, 'balanced_acc', 'Balanced Accuracy', [0.35, 1.22]),
        (ax2, 'roc_auc', 'ROC-AUC Score', [0.35, 1.22])
    ]

    for ax, met, title, ylim in plot_configs:
        # Boxplot với showfliers=False để không trùng chấm với stripplot
        sns.boxplot(
            x='mode', y=met, data=df_metrics, order=MODES, hue='mode', legend=False,
            palette=PALETTE, showfliers=False, width=0.45,
            boxprops=dict(alpha=0.6, edgecolor='black', linewidth=1.2),
            whiskerprops=dict(color='black', linewidth=1.2),
            medianprops=dict(color='darkred', linewidth=2.0),
            capprops=dict(color='black', linewidth=1.2),
            ax=ax
        )

        # Swarmplot / Stripplot hiển thị từng đối tượng
        sns.stripplot(
            x='mode', y=met, data=df_metrics, order=MODES, hue='mode', legend=False,
            palette=PALETTE, size=8, jitter=0.15,
            edgecolor='black', linewidth=1.0, alpha=0.95,
            ax=ax
        )

        ax.set_xticks(range(len(MODES)))
        ax.set_xticklabels([MODE_LABELS[m] for m in MODES], fontweight='bold')
        ax.set_xlabel("Decoding Mode", fontweight='bold')
        ax.set_ylabel(title, fontweight='bold')
        ax.set_title(f"Distribution of {title} (N=9)", fontweight='bold', pad=10)
        ax.set_ylim(ylim)
        ax.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        ax.axhline(0.5, color='gray', linestyle=':', linewidth=1.2, label='Chance (0.5)')

        sub_tests = df_tests[df_tests['metric'] == met]

        # Cặp Late Fusion (x=2) vs fMRI-Only (x=1) đặt ở y = 1.05
        p_late_fmri = sub_tests[sub_tests['comparison'].str.contains('Late Fusion vs fMRI-Only')]['wilcoxon_p'].values
        if len(p_late_fmri) > 0:
            p_val = p_late_fmri[0]
            p_str = f"p = {p_val:.3f}" if p_val >= 0.001 else "p < 0.001"
            y_bar = 1.05
            ax.plot([1, 1, 2, 2], [y_bar - 0.015, y_bar, y_bar, y_bar - 0.015], color='black', lw=1.2)
            ax.text(1.5, y_bar + 0.01, p_str, ha='center', va='bottom', fontsize=9.5, fontweight='bold')

        # Cặp Late Fusion (x=2) vs EEG-Only (x=0) đặt ở y = 1.13
        p_late_eeg = sub_tests[sub_tests['comparison'].str.contains('Late Fusion vs EEG-Only')]['wilcoxon_p'].values
        if len(p_late_eeg) > 0:
            p_val = p_late_eeg[0]
            p_str = f"p = {p_val:.3f}" if p_val >= 0.001 else "p < 0.001"
            y_bar = 1.13
            ax.plot([0, 0, 2, 2], [y_bar - 0.015, y_bar, y_bar, y_bar - 0.015], color='black', lw=1.2)
            ax.text(1.0, y_bar + 0.01, p_str, ha='center', va='bottom', fontsize=9.5, fontweight='bold')

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig2_performance_distribution.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Fig 2] Saved: {out_path}")

def plot_fig3_roc_curves(df_preds, df_metrics):
    """Fig 3: Đường cong ROC tổng hợp (Pooled AUC và Fold AUC ± SD trong legend)."""
    fig, ax = plt.subplots(figsize=(7.5, 6.5))

    y_true = df_preds['true_label'].values

    for mode in MODES:
        prob_col = f"prob_{mode}"
        y_prob = df_preds[prob_col].values
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        pooled_auc = roc_auc_score(y_true, y_prob)

        # Lấy Mean và SD Fold AUC từ df_metrics
        mode_folds = df_metrics[df_metrics['mode'] == mode]['roc_auc'].values
        mean_fold_auc = np.mean(mode_folds)
        std_fold_auc = np.std(mode_folds, ddof=1)

        legend_label = (
            f"{MODE_LABELS[mode]}\n"
            f"  (Pooled AUC = {pooled_auc:.3f}, Fold AUC = {mean_fold_auc:.3f} ± {std_fold_auc:.3f})"
        )
        ax.plot(fpr, tpr, color=PALETTE[mode], lw=2.4, label=legend_label)

    # Đường tham chiếu ngẫu nhiên
    ax.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--', label='Chance Level (AUC = 0.500)')

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("False Positive Rate (1 - Specificity)", fontweight='bold')
    ax.set_ylabel("True Positive Rate (Sensitivity / Recall)", fontweight='bold')
    ax.set_title("Pooled Receiver Operating Characteristic (ROC) Curves\n(144 Total Protocol Blocks across 9 Subjects)", fontweight='bold', pad=12)
    ax.legend(loc='lower right', frameon=True, facecolor='white', framealpha=0.95, fontsize=9.5)

    out_path = os.path.join(FIGURES_DIR, "fig3_roc_curves.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Fig 3] Saved: {out_path}")

def plot_fig4_confusion_matrices(df_preds):
    """Fig 4: 1x3 Heatmap Ma trận nhầm lẫn 144 khối (số lượng và tỷ lệ % theo hàng)."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    y_true = df_preds['true_label'].values
    class_names = ['Rest (0)', 'Task (1)']

    for ax, mode in zip(axes, MODES):
        pred_col = f"pred_{mode}"
        y_pred = df_preds[pred_col].values

        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        # Tỷ lệ % theo hàng (Row-normalized recall/specificity)
        cm_perc = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis] * 100

        # Tạo chuỗi văn bản hiển thị cả N và %
        annot_matrix = np.empty_like(cm, dtype=object)
        for i in range(2):
            for j in range(2):
                annot_matrix[i, j] = f"{cm[i, j]}\n({cm_perc[i, j]:.1f}%)"

        sns.heatmap(
            cm, annot=annot_matrix, fmt='', cmap='Blues', cbar=False,
            annot_kws={'size': 13, 'fontweight': 'bold'},
            xticklabels=class_names, yticklabels=class_names,
            linewidths=1.5, linecolor='white', ax=ax
        )

        acc = (cm[0, 0] + cm[1, 1]) / cm.sum() * 100
        ax.set_title(f"{MODE_LABELS[mode]}\nPooled Acc = {acc:.1f}% (N=144)", fontweight='bold', pad=10)
        ax.set_xlabel("Predicted Label", fontweight='bold')
        ax.set_ylabel("True Label", fontweight='bold')

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig4_confusion_matrices.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Fig 4] Saved: {out_path}")

def plot_fig5_probability_dynamics(df_preds):
    """Fig 5: Scatter plot giữa P_eeg và P_fmri, đường biên Soft-Voting và vùng sửa sai."""
    fig, ax = plt.subplots(figsize=(8.5, 7.5))

    prob_eeg = df_preds['prob_eeg_only'].values
    prob_fmri = df_preds['prob_fmri_only'].values
    y_true = df_preds['true_label'].values

    # Vẽ các điểm Rest (0) và Task (1)
    mask_rest = (y_true == 0)
    mask_task = (y_true == 1)

    ax.scatter(prob_eeg[mask_rest], prob_fmri[mask_rest], color='#1f77b4',
               marker='o', s=65, alpha=0.8, edgecolor='black', linewidth=0.7,
               label='True Rest (0) [N=72]')
    ax.scatter(prob_eeg[mask_task], prob_fmri[mask_task], color='#d62728',
               marker='^', s=75, alpha=0.8, edgecolor='black', linewidth=0.7,
               label='True Task (1) [N=72]')

    # Vẽ đường ngưỡng đơn phương thức 0.5
    ax.axvline(0.5, color='black', linestyle=':', lw=1.5, alpha=0.6, label='EEG-Only Boundary ($P_{EEG} = 0.5$)')
    ax.axhline(0.5, color='black', linestyle='-.', lw=1.5, alpha=0.6, label='fMRI-Only Boundary ($P_{fMRI} = 0.5$)')

    # Đường biên quyết định Late Fusion Soft-Voting: 0.5*x + 0.5*y = 0.5 <=> y = 1 - x
    x_line = np.linspace(0, 1, 200)
    y_line = 1.0 - x_line
    ax.plot(x_line, y_line, color='#2ca02c', lw=2.8, linestyle='-',
            label='Late Fusion Boundary ($0.5 P_{EEG} + 0.5 P_{fMRI} = 0.5$)')

    # Tô màu nhẹ 2 miền quyết định của Late Fusion
    ax.fill_between(x_line, y_line, 1.05, color='#2ca02c', alpha=0.06)
    ax.text(0.82, 0.92, "Late Fusion: TASK", color='#1b611b', fontweight='bold', fontsize=11, ha='center')
    ax.text(0.18, 0.08, "Late Fusion: REST", color='#1b611b', fontweight='bold', fontsize=11, ha='center')

    ax.set_xlim([-0.02, 1.02])
    ax.set_ylim([-0.02, 1.02])
    ax.set_xlabel("EEG-Only Predicted Probability $P(Task | X_{EEG})$", fontweight='bold')
    ax.set_ylabel("fMRI-Only Predicted Probability $P(Task | X_{fMRI})$", fontweight='bold')
    ax.set_title("Multimodal Probability Dynamics & Late Fusion Decision Boundary\n(Cross-Modal Rescuing Mechanism across 144 Blocks)",
                 fontweight='bold', pad=12)
    ax.legend(bbox_to_anchor=(1.02, 1), loc='upper left',
              frameon=True, facecolor='white', framealpha=0.95, fontsize=9.2)

    out_path = os.path.join(FIGURES_DIR, "fig5_probability_dynamics.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Fig 5] Saved: {out_path}")

# ==============================================================================
# PHẦN C: PHÂN TÍCH HIỆU TASK - REST CHƯA Z-SCORE (THAY THẾ ĐỌC TRỌNG SỐ)
# ==============================================================================
def compute_raw_task_minus_rest():
    """
    Tính hiệu Task - Rest trực tiếp trên đặc trưng thô (X_raw chưa z-score)
    cho cả fMRI (LSS Beta) và EEG (Log10-bandpower).
    """
    fmri_files = sorted([
        f for f in os.listdir(FEATURES_DIR)
        if f.endswith('_fmri_features.npz') and 'sub-xp102' not in f
    ])
    eeg_files = sorted([
        f for f in os.listdir(FEATURES_DIR)
        if f.endswith('_eeg_features.npz') and 'sub-xp102' not in f
    ])

    fmri_rows = []
    for fname in fmri_files:
        sid = fname.split('_')[0]
        data = np.load(os.path.join(FEATURES_DIR, fname))
        if 'X_raw' not in data:
            raise KeyError(f"Thiếu khóa 'X_raw' trong {fname}. Vui lòng chạy lại trích xuất đặc trưng.")
        X_raw, y = data['X_raw'], data['y']
        diff = X_raw[y == 1].mean(axis=0) - X_raw[y == 0].mean(axis=0)
        row = {'subject_id': sid}
        for i, roi in enumerate(FMRI_FEATURE_NAMES):
            row[roi] = float(diff[i])
        fmri_rows.append(row)
    df_fmri_diff = pd.DataFrame(fmri_rows)

    eeg_rows = []
    for fname in eeg_files:
        sid = fname.split('_')[0]
        data = np.load(os.path.join(FEATURES_DIR, fname))
        if 'X_raw' not in data:
            raise KeyError(f"Thiếu khóa 'X_raw' trong {fname}. Vui lòng chạy lại trích xuất đặc trưng.")
        X_raw, y = data['X_raw'], data['y']
        diff = X_raw[y == 1].mean(axis=0) - X_raw[y == 0].mean(axis=0)

        for band_name, offset in [('Mu (8-13 Hz)', 0), ('Beta (13-30 Hz)', 8)]:
            row = {'subject_id': sid, 'band': band_name}
            for i, ch in enumerate(EEG_CHANNELS):
                row[ch] = float(diff[offset + i])
            row['C3_minus_C4'] = row['C3'] - row['C4']
            row['C1_minus_C2'] = row['C1'] - row['C2']
            eeg_rows.append(row)
    df_eeg_diff = pd.DataFrame(eeg_rows)

    fmri_csv = os.path.join(EVAL_DIR, 'fmri_task_minus_rest_raw.csv')
    eeg_csv = os.path.join(EVAL_DIR, 'eeg_task_minus_rest_raw.csv')
    df_fmri_diff.to_csv(fmri_csv, index=False)
    df_eeg_diff.to_csv(eeg_csv, index=False)
    print(f"-> Đã lưu hiệu Task - Rest fMRI thô ra: {fmri_csv}")
    print(f"-> Đã lưu hiệu Task - Rest EEG thô ra:  {eeg_csv}")

    return df_fmri_diff, df_eeg_diff

def plot_fig6_fmri_task_minus_rest(df_fmri_diff):
    """Fig 6: Phân phối hiệu Task - Rest của LSS Beta chưa z-score trên 4 ROI fMRI (9 đối tượng)."""
    fig, ax = plt.subplots(figsize=(8.5, 5.2))

    df_melt = df_fmri_diff.melt(id_vars='subject_id', value_vars=FMRI_FEATURE_NAMES,
                                var_name='ROI', value_name='Beta_Diff')

    sns.boxplot(data=df_melt, x='ROI', y='Beta_Diff', ax=ax, width=0.45,
                color='#ff7f0e', boxprops=dict(alpha=0.35), showfliers=False)
    sns.swarmplot(data=df_melt, x='ROI', y='Beta_Diff', ax=ax, color='#d62728',
                  size=6.5, edgecolor='black', linewidth=0.7)

    ax.axhline(0, color='black', linestyle='--', linewidth=1.1)
    clean_labels = [
        'Precentral (L)\n[Left M1]',
        'Precentral (R)\n[Right M1]',
        'SMA (L)\n[Left SMA]',
        'SMA (R)\n[Right SMA]'
    ]
    ax.set_xticks(range(len(FMRI_FEATURE_NAMES)))
    ax.set_xticklabels(clean_labels, fontweight='bold')
    ax.set_ylabel("Raw LSS Beta Contrast: Task − Rest", fontweight='bold')
    ax.set_title("fMRI Motor ROI Activation Contrast (Task − Rest, Unscaled LSS Beta, N=9)",
                 fontweight='bold', pad=12)

    y_top = df_melt['Beta_Diff'].max()
    y_bot = df_melt['Beta_Diff'].min()
    span = max(y_top - y_bot, 0.2)
    ax.set_ylim(y_bot - 0.15 * span, y_top + 0.22 * span)

    for idx, roi in enumerate(FMRI_FEATURE_NAMES):
        vals = df_fmri_diff[roi].values
        n_pos = int(np.sum(vals > 0))
        med = float(np.median(vals))
        ax.text(idx, y_top + 0.08 * span, f"Pos: {n_pos}/9\nMed: {med:+.3f}",
                ha='center', va='bottom', fontsize=9, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='gray', alpha=0.85))

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig6_fmri_task_minus_rest.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Fig 6] Saved: {out_path}")

def plot_fig7_eeg_task_minus_rest(df_eeg_diff):
    """Fig 7: Trung vị Task - Rest log-power (Mu & Beta) theo 8 kênh và bất đối xứng Trái-Phải."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), gridspec_kw={'width_ratios': [1.15, 1.0]})

    # Panel A: Heatmap trung vị qua 9 người
    med_mu = df_eeg_diff[df_eeg_diff['band'] == 'Mu (8-13 Hz)'][EEG_CHANNELS].median().values
    med_be = df_eeg_diff[df_eeg_diff['band'] == 'Beta (13-30 Hz)'][EEG_CHANNELS].median().values
    mat = np.column_stack([med_mu, med_be])

    v_max = max(np.max(np.abs(mat)) * 1.1, 0.05)
    sns.heatmap(
        mat, annot=True, fmt='+.3f', cmap='coolwarm', center=0,
        vmin=-v_max, vmax=v_max,
        xticklabels=['Mu Mean\n(8–13 Hz)', 'Beta Mean\n(13–30 Hz)'],
        yticklabels=EEG_CHANNELS,
        linewidths=1.2, linecolor='white',
        cbar_kws={'label': 'Median Log10-Power (Task − Rest)'},
        ax=ax1
    )
    ax1.set_title("A. Median EEG Log-Power Contrast (Task − Rest, N=9)", fontweight='bold', pad=12)
    ax1.set_xlabel("Frequency Band", fontweight='bold')
    ax1.set_ylabel("Motor Electrode Channel", fontweight='bold')

    # Panel B: Bất đối xứng trái - phải (C3 - C4, C1 - C2)
    asym_rows = []
    for _, r in df_eeg_diff.iterrows():
        b_short = 'Mu' if 'Mu' in r['band'] else 'Beta'
        asym_rows.append({'Pair': f"{b_short}: C3−C4", 'Diff': r['C3_minus_C4']})
        asym_rows.append({'Pair': f"{b_short}: C1−C2", 'Diff': r['C1_minus_C2']})
    df_asym = pd.DataFrame(asym_rows)

    sns.boxplot(data=df_asym, x='Pair', y='Diff', ax=ax2, width=0.45,
                color='#1f77b4', boxprops=dict(alpha=0.35), showfliers=False)
    sns.swarmplot(data=df_asym, x='Pair', y='Diff', ax=ax2, color='#1f77b4',
                  size=6.5, edgecolor='black', linewidth=0.7)
    ax2.axhline(0, color='black', linestyle='--', linewidth=1.1, label='Symmetry (0.0)')
    ax2.set_title("B. Contralateral vs Ipsilateral Asymmetry (Left − Right)", fontweight='bold', pad=12)
    ax2.set_xlabel("Hemispheric Electrode Pair", fontweight='bold')
    ax2.set_ylabel("Log10-Power Difference (Left − Right)", fontweight='bold')
    ax2.legend(loc='upper right', frameon=True, facecolor='white')

    plt.tight_layout()
    out_path = os.path.join(FIGURES_DIR, "fig7_eeg_task_minus_rest.png")
    plt.savefig(out_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"[Fig 7] Saved: {out_path}")

def report_task_minus_rest_summary(df_fmri_diff, df_eeg_diff):
    """In báo cáo định lượng hiệu Task - Rest chưa z-score cho fMRI và EEG."""
    print("\n" + "=" * 80)
    print("=== PHẦN C: PHÂN TÍCH HIỆU TASK - REST CHƯA Z-SCORE (fMRI & EEG) ===")
    print("=" * 80)

    print("\n1. fMRI LSS BETA (Task - Rest, chưa Z-score):")
    print(df_fmri_diff.round(4).to_string(index=False))
    for roi in FMRI_FEATURE_NAMES:
        vals = df_fmri_diff[roi].values
        print(f"   - {roi:<20}: Pos = {int(np.sum(vals > 0))}/9 | Median = {np.median(vals):+.4f} | Mean = {np.mean(vals):+.4f}")

    for band in ['Mu (8-13 Hz)', 'Beta (13-30 Hz)']:
        sub = df_eeg_diff[df_eeg_diff['band'] == band].drop(columns=['band'])
        print(f"\n2. EEG {band} LOG10-POWER (Task - Rest, chưa Z-score):")
        print(sub.round(4).to_string(index=False))
        med = sub[EEG_CHANNELS + ['C3_minus_C4', 'C1_minus_C2']].median().round(4).to_dict()
        q25 = sub[EEG_CHANNELS + ['C3_minus_C4', 'C1_minus_C2']].quantile(0.25)
        q75 = sub[EEG_CHANNELS + ['C3_minus_C4', 'C1_minus_C2']].quantile(0.75)
        iqr = (q75 - q25).round(4).to_dict()
        print(f"   -> Trung vị 9 người (Median): {med}")
        print(f"   -> Khoảng tứ phân vị (IQR)  : {iqr}")

# ==============================================================================
# HÀM CHÍNH (ENTRY POINT)
# ==============================================================================
def main():
    print("=" * 80)
    print("=== BẮT ĐẦU PHÂN TÍCH KẾT QUẢ GIẢI MÃ ĐA PHƯƠNG THỨC EEG-fMRI ===")
    print("=" * 80)

    # 1. Tải và kiểm tra tệp
    df_metrics, df_preds, _ = load_evaluation_data()
    print(f"-> Nạp thành công: {len(df_metrics)} dòng metrics, {len(df_preds)} dòng predictions.")

    # 2. Phần A: Thống kê & Kiểm định bắt cặp
    compute_summary_metrics(df_metrics, df_preds)
    df_tests = run_paired_statistical_tests(df_metrics)

    # 3. Phần B: Xuất 5 biểu đồ hiệu năng
    print("\n" + "=" * 80)
    print("=== PHẦN B: KẾT XUẤT 5 BIỂU ĐỒ HIỆU NĂNG MÔ HÌNH (300 DPI) ===")
    print("=" * 80)
    plot_fig1_subject_comparison(df_metrics)
    plot_fig2_performance_distribution(df_metrics, df_tests)
    plot_fig3_roc_curves(df_preds, df_metrics)
    plot_fig4_confusion_matrices(df_preds)
    plot_fig5_probability_dynamics(df_preds)

    # 4. Phần C: Phân tích hiệu Task - Rest chưa Z-score
    df_fmri_diff, df_eeg_diff = compute_raw_task_minus_rest()
    plot_fig6_fmri_task_minus_rest(df_fmri_diff)
    plot_fig7_eeg_task_minus_rest(df_eeg_diff)
    report_task_minus_rest_summary(df_fmri_diff, df_eeg_diff)

    print("\n" + "=" * 80)
    print("=== TOÀN BỘ QUÁ TRÌNH PHÂN TÍCH VÀ XUẤT BIỂU ĐỒ HOÀN TẤT THÀNH CÔNG! ===")
    print(f"-> Thư mục biểu đồ: {FIGURES_DIR}")
    print(f"-> Thư mục bảng số liệu: {EVAL_DIR}")
    print("=" * 80)

if __name__ == "__main__":
    main()
