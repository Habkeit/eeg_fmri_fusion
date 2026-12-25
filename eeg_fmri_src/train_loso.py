import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats

# Bảo đảm xuất chuẩn UTF-8 trên Windows console (tránh lỗi UnicodeEncodeError cp1252)
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, 
    precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
)

# Thêm thư mục src vào đường dẫn tìm kiếm module
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataloader import load_multimodal_data
from models import (
    get_base_classifier, prepare_data_by_mode, 
    LateFusionClassifier, MODES, MODE_NAMES
)

# ==============================================================================
# CẤU HÌNH ĐƯỜNG DẪN ĐẦU RA
# ==============================================================================
EVAL_DIR = r"D:\eeg_fmri_fusion\results\evaluation"
os.makedirs(EVAL_DIR, exist_ok=True)

# ==============================================================================
# HÀM TÍNH TOÁN 7 CHỈ SỐ PHÂN LOẠI KHOA HỌC
# ==============================================================================
def compute_classification_metrics(y_true, y_pred, y_prob):
    """
    Tính toán toàn diện 7 chỉ số hiệu năng phân loại chuẩn mực:
    Accuracy, Balanced Accuracy, Precision, Recall, Specificity, F1-Score, ROC-AUC.
    """
    acc = accuracy_score(y_true, y_pred)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    # Tính Specificity từ ma trận nhầm lẫn (True Negative Rate)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    
    # Tính ROC-AUC an toàn
    try:
        auc = roc_auc_score(y_true, y_prob)
    except ValueError:
        auc = 0.5
        
    return {
        'accuracy': float(acc),
        'balanced_acc': float(bal_acc),
        'precision': float(prec),
        'recall': float(rec),
        'specificity': float(spec),
        'f1_score': float(f1),
        'roc_auc': float(auc)
    }

# ==============================================================================
# HÀM CHÍNH: CHẠY VÒNG LẶP LOSO-CV 9 FOLDS CHO 3 NHÁNH CỐT LÕI
# ==============================================================================
def run_loso_cross_validation():
    print("=" * 85)
    print("=== BẮT ĐẦU QUY TRÌNH ĐÁNH GIÁ CHÉO LEAVE-ONE-SUBJECT-OUT (LOSO-CV) 9 FOLDS ===")
    print("=== KIẾN TRÚC 3 NHÁNH CỐT LÕI: EEG-ONLY, fMRI-ONLY, LATE FUSION (ZERO-LEAKAGE) ===")
    print("=" * 85)
    
    # 1. TẢI DỮ LIỆU ĐA PHƯƠNG THỨC TỪ DATALOADER (KÈM BLOCK_IDX THẬT)
    print("\n[BƯỚC 1] Nạp dữ liệu đồng bộ từ dataloader...")
    X_eeg, X_fmri, y, groups, block_indices = load_multimodal_data(return_block_idx=True)
    N_total = len(y)
    
    unique_subjects = np.unique(groups)
    n_subjects = len(unique_subjects)
    print(f"-> Đã nạp thành công N={N_total} khối từ {n_subjects} đối tượng: {list(unique_subjects)}")
    
    # Cấu trúc lưu trữ kết quả
    subject_metrics = {m: [] for m in MODES}
    predictions_records = []
    
    # Lưu trọng số mô hình qua từng fold (để phục vụ giải thích sinh học)
    weights_dict = {
        'weights_eeg': [],
        'intercepts_eeg': [],
        'weights_fmri': [],
        'intercepts_fmri': [],
        'weights_late_eeg': [],
        'weights_late_fmri': []
    }
    
    # Chuẩn bị trước các ma trận đặc trưng cho 3 chế độ
    X_dict = {m: prepare_data_by_mode(m, X_eeg, X_fmri) for m in MODES}
    
    print("\n[BƯỚC 2] Bắt đầu duyệt qua 9 Folds LOSO-CV...")
    
    for fold_idx, test_sub in enumerate(unique_subjects, 1):
        subject_id_str = f"sub-xp{test_sub}"
        train_mask = (groups != test_sub)
        test_mask = (groups == test_sub)
        
        y_train, y_test = y[train_mask], y[test_mask]
        n_train, n_test = len(y_train), len(y_test)
        test_block_indices = block_indices[test_mask]
        
        print("\n" + "-" * 85)
        print(f"FOLD {fold_idx}/{n_subjects}: TEST SUBJECT = {subject_id_str} (Train: {n_train} mẫu, Test: {n_test} mẫu)")
        print("-" * 85)
        print(f"{'Chế độ (Mode)':<25} {'Accuracy':<10} {'Bal_Acc':<10} {'Precision':<10} {'Recall':<10} {'Spec':<10} {'F1-Score':<10} {'ROC-AUC':<10}")
        print("-" * 85)
        
        # Bảng ghi nhận dự đoán từng khối của đối tượng này
        fold_preds = {
            'subject_id': [subject_id_str] * n_test,
            'fold': [fold_idx] * n_test,
            'block_idx': test_block_indices.tolist(),
            'true_label': y_test.tolist()
        }
        
        for mode in MODES:
            X_mode = X_dict[mode]
            X_train, X_test = X_mode[train_mask], X_mode[test_mask]
            
            # Khởi tạo mô hình Pipeline chuẩn mực:
            # - EEG-Only  : Pipeline(StandardScaler() + LogisticRegression())
            # - fMRI-Only : Pipeline(StandardScaler() + LogisticRegression())
            # - Late Fusion: LateFusionClassifier (2 nhánh con đều bọc StandardScaler())
            if mode == 'eeg_only':
                clf = get_base_classifier(use_scaler=True)
            elif mode == 'fmri_only':
                clf = get_base_classifier(use_scaler=True)
            elif mode == 'late_fusion':
                clf = LateFusionClassifier(weight_eeg=0.5, fusion_rule='soft_vote')
                
            # Huấn luyện mô hình (scaler CHỈ fit trên tập Train fold)
            clf.fit(X_train, y_train)
            y_pred = clf.predict(X_test)
            y_prob = clf.predict_proba(X_test)[:, 1]
            
            # Tính các chỉ số đánh giá cho fold này
            metrics = compute_classification_metrics(y_test, y_pred, y_prob)
            metrics['subject_id'] = subject_id_str
            metrics['fold'] = fold_idx
            metrics['mode'] = mode
            subject_metrics[mode].append(metrics)
            
            # Lưu dự đoán từng khối
            fold_preds[f'pred_{mode}'] = y_pred.tolist()
            fold_preds[f'prob_{mode}'] = np.round(y_prob, 4).tolist()
            
            # Thu thập trọng số mô hình giải thích khoa học
            if mode == 'eeg_only':
                lr_step = clf.named_steps['logisticregression'] if hasattr(clf, 'named_steps') else clf
                weights_dict['weights_eeg'].append(lr_step.coef_[0].copy())
                weights_dict['intercepts_eeg'].append(lr_step.intercept_[0])
            elif mode == 'fmri_only':
                lr_step = clf.named_steps['logisticregression'] if hasattr(clf, 'named_steps') else clf
                weights_dict['weights_fmri'].append(lr_step.coef_[0].copy())
                weights_dict['intercepts_fmri'].append(lr_step.intercept_[0])
            elif mode == 'late_fusion':
                lr_eeg = clf.clf_eeg_.named_steps['logisticregression'] if hasattr(clf.clf_eeg_, 'named_steps') else clf.clf_eeg_
                lr_fmri = clf.clf_fmri_.named_steps['logisticregression'] if hasattr(clf.clf_fmri_, 'named_steps') else clf.clf_fmri_
                weights_dict['weights_late_eeg'].append(lr_eeg.coef_[0].copy())
                weights_dict['weights_late_fmri'].append(lr_fmri.coef_[0].copy())
                
            print(
                f"{MODE_NAMES[mode]:<25} "
                f"{metrics['accuracy']*100:>8.1f}% "
                f"{metrics['balanced_acc']*100:>8.1f}% "
                f"{metrics['precision']*100:>8.1f}% "
                f"{metrics['recall']*100:>8.1f}% "
                f"{metrics['specificity']*100:>8.1f}% "
                f"{metrics['f1_score']*100:>8.1f}% "
                f"{metrics['roc_auc']:>9.3f}"
            )
            
        # Thêm dự đoán của fold này vào danh sách tổng
        fold_df = pd.DataFrame(fold_preds)
        predictions_records.append(fold_df)
        
    print("\n" + "=" * 85)
    print("=== HOÀN TẤT 9 FOLDS! TỔNG HỢP VÀ ĐÁNH GIÁ THỐNG KÊ (MACRO-AVERAGE) ===")
    print("=" * 85)
    
    # 3. TẠO DATAFRAME KẾT QUẢ THEO TỪNG ĐỐI TƯỢNG (9 subjects x 3 modes = 27 dòng)
    all_subject_rows = []
    for mode in MODES:
        all_subject_rows.extend(subject_metrics[mode])
    df_subject_metrics = pd.DataFrame(all_subject_rows)
    
    # 4. TÍNH BẢNG THỐNG KÊ TỔNG HỢP (MEAN ± STD) VÀ KIỂM ĐỊNH P-VALUE
    summary_rows = []
    eeg_accuracies = [m['accuracy'] for m in subject_metrics['eeg_only']]
    fmri_accuracies = [m['accuracy'] for m in subject_metrics['fmri_only']]
    
    print(f"\n{'Chế độ (Mode)':<25} {'Accuracy (Mean±SD)':<22} {'Bal_Acc (Mean±SD)':<22} {'F1-Score (Mean±SD)':<22} {'ROC-AUC (Mean±SD)':<20} {'p vs EEG':<10} {'p vs fMRI':<10}")
    print("-" * 135)
    
    for mode in MODES:
        sub_list = subject_metrics[mode]
        accs = [m['accuracy'] for m in sub_list]
        bal_accs = [m['balanced_acc'] for m in sub_list]
        f1s = [m['f1_score'] for m in sub_list]
        aucs = [m['roc_auc'] for m in sub_list]
        precs = [m['precision'] for m in sub_list]
        recs = [m['recall'] for m in sub_list]
        specs = [m['specificity'] for m in sub_list]
        
        # Kiểm định Paired t-test so sánh với EEG-Only và fMRI-Only
        if mode == 'eeg_only':
            p_vs_eeg = 1.000
            _, p_vs_fmri = stats.ttest_rel(accs, fmri_accuracies)
        elif mode == 'fmri_only':
            _, p_vs_eeg = stats.ttest_rel(accs, eeg_accuracies)
            p_vs_fmri = 1.000
        else:
            _, p_vs_eeg = stats.ttest_rel(accs, eeg_accuracies)
            _, p_vs_fmri = stats.ttest_rel(accs, fmri_accuracies)
            
        summary_rows.append({
            'mode': mode,
            'mode_name': MODE_NAMES[mode],
            'mean_accuracy': float(np.mean(accs)),
            'std_accuracy': float(np.std(accs)),
            'mean_balanced_acc': float(np.mean(bal_accs)),
            'std_balanced_acc': float(np.std(bal_accs)),
            'mean_precision': float(np.mean(precs)),
            'std_precision': float(np.std(precs)),
            'mean_recall': float(np.mean(recs)),
            'std_recall': float(np.std(recs)),
            'mean_specificity': float(np.mean(specs)),
            'std_specificity': float(np.std(specs)),
            'mean_f1': float(np.mean(f1s)),
            'std_f1': float(np.std(f1s)),
            'mean_auc': float(np.mean(aucs)),
            'std_auc': float(np.std(aucs)),
            'p_value_vs_eeg': float(p_vs_eeg),
            'p_value_vs_fmri': float(p_vs_fmri)
        })
        
        print(
            f"{MODE_NAMES[mode]:<25} "
            f"{np.mean(accs)*100:5.1f}% ± {np.std(accs)*100:4.1f}%       "
            f"{np.mean(bal_accs)*100:5.1f}% ± {np.std(bal_accs)*100:4.1f}%       "
            f"{np.mean(f1s)*100:5.1f}% ± {np.std(f1s)*100:4.1f}%       "
            f"{np.mean(aucs):.3f} ± {np.std(aucs):.3f}         "
            f"{p_vs_eeg:<10.4f} "
            f"{p_vs_fmri:<10.4f}"
        )
        
    df_summary = pd.DataFrame(summary_rows)
    df_all_predictions = pd.concat(predictions_records, ignore_index=True)
    
    # 5. LƯU CẢ 4 TỆP TIN KẾT QUẢ VÀO results/evaluation/
    print("\n[BƯỚC 3] Lưu trữ kết quả thực nghiệm 3 nhánh cốt lõi vào results/evaluation/...")
    
    # 1. loso_predictions.csv (144 dòng)
    pred_path = os.path.join(EVAL_DIR, "loso_predictions.csv")
    df_all_predictions.to_csv(pred_path, index=False)
    print(f"-> 1. Đã lưu bảng dự đoán chi tiết ({len(df_all_predictions)} dòng): {pred_path}")
    
    # 2. loso_metrics_by_subject.csv (27 dòng: 9 đối tượng x 3 chế độ)
    metrics_path = os.path.join(EVAL_DIR, "loso_metrics_by_subject.csv")
    ordered_cols = ['mode', 'subject_id', 'fold', 'accuracy', 'balanced_acc', 'precision', 'recall', 'specificity', 'f1_score', 'roc_auc']
    df_subject_metrics = df_subject_metrics[ordered_cols]
    df_subject_metrics.to_csv(metrics_path, index=False)
    print(f"-> 2. Đã lưu bảng chỉ số từng đối tượng ({len(df_subject_metrics)} dòng): {metrics_path}")
    
    # 3. loso_summary.csv (3 dòng cho 3 chế độ cốt lõi)
    summary_path = os.path.join(EVAL_DIR, "loso_summary.csv")
    df_summary.to_csv(summary_path, index=False)
    print(f"-> 3. Đã lưu bảng thống kê tổng hợp (Macro-Average): {summary_path}")
    
    # 4. loso_weights.npz
    weights_path = os.path.join(EVAL_DIR, "loso_weights.npz")
    np.savez(
        weights_path,
        weights_eeg=np.array(weights_dict['weights_eeg']),         # Shape: (9, 32)
        intercepts_eeg=np.array(weights_dict['intercepts_eeg']),   # Shape: (9,)
        weights_fmri=np.array(weights_dict['weights_fmri']),       # Shape: (9, 4)
        intercepts_fmri=np.array(weights_dict['intercepts_fmri']), # Shape: (9,)
        weights_late_eeg=np.array(weights_dict['weights_late_eeg']),# Shape: (9, 32)
        weights_late_fmri=np.array(weights_dict['weights_late_fmri']),# Shape: (9, 4)
        subjects=unique_subjects
    )
    print(f"-> 4. Đã lưu ma trận trọng số mô hình giải thích (3 nhánh): {weights_path}")
    
    print("\n" + "=" * 85)
    print("=== TOÀN BỘ QUY TRÌNH LOSO-CV 3 NHÁNH CỐT LÕI HOÀN TẤT THÀNH CÔNG RỰC RỠ! ===")
    print("=" * 85)
    
    return df_summary, df_subject_metrics, df_all_predictions

# ==============================================================================
# ĐIỂM BẮT ĐẦU THỰC THI (ENTRY POINT)
# ==============================================================================
if __name__ == "__main__":
    run_loso_cross_validation()
