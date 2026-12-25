import os
import sys
import warnings

# Bảo đảm xuất chuẩn UTF-8 trên Windows console (tránh lỗi UnicodeEncodeError cp1252)
if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score

# Thêm src vào đường dẫn tìm kiếm module nếu cần
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataloader import load_multimodal_data

# ==============================================================================
# DANH MỤC 3 CHẾ ĐỘ GIẢI MÃ CỐT LÕI BẮT BUỘC
# ==============================================================================
MODES = ['eeg_only', 'fmri_only', 'late_fusion']
MODE_NAMES = {
    'eeg_only': 'EEG-Only (32 dims)',
    'fmri_only': 'fMRI-Only (4 dims)',
    'late_fusion': 'Late Fusion (Soft-Vote)'
}

# ==============================================================================
# 1. HÀM KHỞI TẠO BỘ PHÂN LOẠI CƠ SỞ (BASE CLASSIFIER FACTORY)
# ==============================================================================

def get_base_classifier(penalty='l2', C=1.0, solver='lbfgs', max_iter=1000, random_state=42, use_scaler=True):
    """
    Khởi tạo bộ phân loại Logistic Regression chuẩn mực với điều chuẩn L2 (Ridge).
    
    Tham số:
        use_scaler: bool (mặc định True). 
            Nếu True, bọc trong Pipeline(StandardScaler() + LogisticRegression())
            đảm bảo scaler CHỈ được fit trên tập Train của từng fold trong LOSO-CV (Zero Data Leakage).
    """
    clf = LogisticRegression(
        penalty=penalty,
        C=C,
        solver=solver,
        max_iter=max_iter,
        random_state=random_state
    )
    if use_scaler:
        return make_pipeline(StandardScaler(), clf)
    return clf

# ==============================================================================
# 2. CÁC HÀM CHUẨN BỊ DỮ LIỆU CHO 3 CHẾ ĐỘ GIẢI MÃ (DATA PREPARATION)
# ==============================================================================

def prepare_eeg_only(X_eeg):
    """Chuẩn bị dữ liệu chế độ EEG-Only: ma trận (N, 32)."""
    assert X_eeg.shape[1] == 32, f"Kỳ vọng 32 đặc trưng EEG, nhận được {X_eeg.shape[1]}"
    return np.array(X_eeg, copy=True, dtype=np.float64)

def prepare_fmri_only(X_fmri):
    """Chuẩn bị dữ liệu chế độ fMRI-Only: ma trận (N, 4)."""
    assert X_fmri.shape[1] == 4, f"Kỳ vọng 4 đặc trưng fMRI, nhận được {X_fmri.shape[1]}"
    return np.array(X_fmri, copy=True, dtype=np.float64)

def prepare_late_fusion(X_eeg, X_fmri):
    """
    Chuẩn bị dữ liệu chế độ Late Fusion: ma trận (N, 36).
    
    Ghép nối 32 cột EEG và 4 cột fMRI để LateFusionClassifier tự động cắt lát.
    Cho phép Late Fusion dùng chung 1 giao diện fit(X, y) đồng nhất với 2 chế độ còn lại.
    """
    assert X_eeg.shape[1] == 32 and X_fmri.shape[1] == 4, (
        f"Kích thước không hợp lệ: EEG={X_eeg.shape}, fMRI={X_fmri.shape}"
    )
    return np.hstack([X_eeg, X_fmri])

def prepare_data_by_mode(mode, X_eeg, X_fmri):
    """
    Bộ điều phối (Dispatcher) chuẩn bị ma trận đặc trưng X cho 3 chế độ giải mã cốt lõi:
    - 'eeg_only'    -> X shape (N, 32)
    - 'fmri_only'   -> X shape (N, 4)
    - 'late_fusion' -> X shape (N, 36) sẵn sàng cho LateFusionClassifier
    """
    mode_clean = mode.lower().strip()
    if mode_clean in ['eeg_only', 'eeg']:
        return prepare_eeg_only(X_eeg)
    elif mode_clean in ['fmri_only', 'fmri']:
        return prepare_fmri_only(X_fmri)
    elif mode_clean in ['late_fusion', 'late']:
        return prepare_late_fusion(X_eeg, X_fmri)
    else:
        raise ValueError(
            f"Chế độ không hợp lệ: '{mode}'. Chọn 'eeg_only', 'fmri_only', hoặc 'late_fusion'."
        )

# ==============================================================================
# 3. LỚP HỢP NHẤT CẤP ĐỘ QUYẾT ĐỊNH (LATE FUSION CLASSIFIER)
# ==============================================================================

class LateFusionClassifier(BaseEstimator, ClassifierMixin):
    """
    Bộ phân loại hợp nhất cấp độ quyết định (Decision-level Late Fusion).
    
    Đặc điểm kiến trúc:
    1. Độc lập hoàn toàn về chuẩn hóa:
       - Nhánh EEG dùng Pipeline(StandardScaler() + LogisticRegression()) trên R^32.
       - Nhánh fMRI dùng Pipeline(StandardScaler() + LogisticRegression()) trên R^4.
       - Không hề có xung đột chuẩn hóa hay thiên vị số chiều 8:1 vì mỗi nhánh fit riêng trên tập Train.
    2. Hợp nhất bình đẳng trên không gian xác suất [0, 1] phi thứ nguyên qua Soft-Voting:
       P_late = w_eeg * P_eeg + (1 - w_eeg) * P_fmri
    3. Tương thích 100% chuẩn Scikit-Learn:
       - fit(X, y) nhận ma trận 2D shape (N, 36) với 32 cột đầu là EEG và 4 cột sau là fMRI.
       - predict(X) và predict_proba(X) nhận ma trận 2D shape (N, 36).
    """
    def __init__(
        self, 
        estimator_eeg=None, 
        estimator_fmri=None, 
        n_eeg_features=32, 
        weight_eeg=0.5, 
        fusion_rule='soft_vote'
    ):
        self.estimator_eeg = estimator_eeg
        self.estimator_fmri = estimator_fmri
        self.n_eeg_features = n_eeg_features
        self.weight_eeg = weight_eeg
        self.fusion_rule = fusion_rule
        
    def _split_input(self, X, X_fmri=None):
        """Tách ma trận 2D X (N, 36) thành (X_eeg, X_fmri) hoặc giữ nguyên nếu truyền riêng."""
        if X_fmri is not None:
            return np.asarray(X), np.asarray(X_fmri)
        if isinstance(X, (tuple, list)) and len(X) == 2:
            return np.asarray(X[0]), np.asarray(X[1])
        
        X_arr = np.asarray(X)
        assert X_arr.ndim == 2, f"Kỳ vọng ma trận 2D, nhận được ndim={X_arr.ndim}"
        assert X_arr.shape[1] > self.n_eeg_features, (
            f"Tổng số cột ({X_arr.shape[1]}) phải lớn hơn n_eeg_features ({self.n_eeg_features})"
        )
        X_eeg = X_arr[:, :self.n_eeg_features]
        X_fmri_part = X_arr[:, self.n_eeg_features:]
        return X_eeg, X_fmri_part

    def fit(self, X, y, X_fmri=None):
        """Huấn luyện độc lập 2 bộ phân loại con cho EEG và fMRI (fit scaler trên tập Train)."""
        X_eeg, X_fmri_arr = self._split_input(X, X_fmri)
        
        # Khởi tạo mô hình con mặc định với Pipeline(StandardScaler() + LogisticRegression())
        if self.estimator_eeg is None:
            self.clf_eeg_ = get_base_classifier(use_scaler=True)
        else:
            self.clf_eeg_ = clone(self.estimator_eeg)
            
        if self.estimator_fmri is None:
            self.clf_fmri_ = get_base_classifier(use_scaler=True)
        else:
            self.clf_fmri_ = clone(self.estimator_fmri)
            
        self.clf_eeg_.fit(X_eeg, y)
        self.clf_fmri_.fit(X_fmri_arr, y)
        self.classes_ = np.unique(y)
        return self

    def predict_proba(self, X, X_fmri=None):
        """Dự đoán phân phối xác suất hợp nhất (N, 2)."""
        X_eeg, X_fmri_arr = self._split_input(X, X_fmri)
        
        w_eeg = float(self.weight_eeg)
        w_fmri = 1.0 - w_eeg
        
        rule = self.fusion_rule.lower().strip()
        
        if rule == 'soft_vote':
            # Trung bình xác suất có trọng số
            proba_eeg = self.clf_eeg_.predict_proba(X_eeg)
            proba_fmri = self.clf_fmri_.predict_proba(X_fmri_arr)
            proba_fused = w_eeg * proba_eeg + w_fmri * proba_fmri
            
        elif rule == 'logit':
            # Logit fusion an toàn số học qua expit
            if hasattr(self.clf_eeg_, "decision_function") and hasattr(self.clf_fmri_, "decision_function"):
                z_eeg = self.clf_eeg_.decision_function(X_eeg)
                z_fmri = self.clf_fmri_.decision_function(X_fmri_arr)
            else:
                proba_eeg = self.clf_eeg_.predict_proba(X_eeg)[:, 1]
                proba_fmri = self.clf_fmri_.predict_proba(X_fmri_arr)[:, 1]
                p_eeg_clip = np.clip(proba_eeg, 1e-7, 1.0 - 1e-7)
                p_fmri_clip = np.clip(proba_fmri, 1e-7, 1.0 - 1e-7)
                z_eeg = np.log(p_eeg_clip / (1.0 - p_eeg_clip))
                z_fmri = np.log(p_fmri_clip / (1.0 - p_fmri_clip))
                
            z_fused = w_eeg * z_eeg + w_fmri * z_fmri
            p_task = expit(z_fused)
            proba_fused = np.column_stack([1.0 - p_task, p_task])
            
        else:
            raise ValueError(f"Quy tắc hợp nhất không hợp lệ: '{self.fusion_rule}'. Chọn 'soft_vote' hoặc 'logit'.")
            
        return proba_fused

    def predict(self, X, X_fmri=None, threshold=0.5):
        """Dự đoán nhãn nhị phân (0 hoặc 1)."""
        probas = self.predict_proba(X, X_fmri)
        return (probas[:, 1] >= threshold).astype(int)

    def decision_function(self, X, X_fmri=None):
        """Trả về logit hợp nhất."""
        X_eeg, X_fmri_arr = self._split_input(X, X_fmri)
        w_eeg = float(self.weight_eeg)
        w_fmri = 1.0 - w_eeg
        
        if hasattr(self.clf_eeg_, "decision_function") and hasattr(self.clf_fmri_, "decision_function"):
            z_eeg = self.clf_eeg_.decision_function(X_eeg)
            z_fmri = self.clf_fmri_.decision_function(X_fmri_arr)
            return w_eeg * z_eeg + w_fmri * z_fmri
        else:
            probas = self.predict_proba(X, X_fmri)
            p_task = np.clip(probas[:, 1], 1e-7, 1.0 - 1e-7)
            return np.log(p_task / (1.0 - p_task))

# ==============================================================================
# 4. KỊCH BẢN KIỂM THỬ ĐỘC LẬP & XÁC MINH (SANITY CHECKS)
# ==============================================================================

if __name__ == "__main__":
    print("=" * 70)
    print("=== KIỂM THỬ MODULE MODELS.PY (3 NHÁNH CỐT LÕI BẮT BUỘC) ===")
    print("=" * 70)
    
    # 1. TẢI DỮ LIỆU
    print("\n[BƯỚC 1] Nạp dữ liệu từ dataloader...")
    X_eeg, X_fmri, y, groups = load_multimodal_data()
    N = len(y)
    print(f"-> Đã nạp thành công N={N} khối thực nghiệm.")
    
    # 2. KIỂM TRA PIPELINE CHO 3 CHẾ ĐỘ TRÊN FOLD MẪU (SUB-101 LÀ TEST)
    print("\n[BƯỚC 2] Kiểm tra Pipeline StandardScaler + Logistic Regression trên 3 chế độ...")
    test_sub = 101
    tr_mask = (groups != test_sub)
    te_mask = (groups == test_sub)
    y_tr, y_te = y[tr_mask], y[te_mask]
    
    for mode in MODES:
        X_mode = prepare_data_by_mode(mode, X_eeg, X_fmri)
        X_tr, X_te = X_mode[tr_mask], X_mode[te_mask]
        
        if mode == 'eeg_only':
            clf = get_base_classifier(use_scaler=True)
        elif mode == 'fmri_only':
            clf = get_base_classifier(use_scaler=True)
        elif mode == 'late_fusion':
            clf = LateFusionClassifier(weight_eeg=0.5, fusion_rule='soft_vote')
            
        clf.fit(X_tr, y_tr)
        preds = clf.predict(X_te)
        probas = clf.predict_proba(X_te)
        acc = accuracy_score(y_te, preds)
        auc = roc_auc_score(y_te, probas[:, 1])
        
        print(f"   [{MODE_NAMES[mode]:<25}] Input shape: {X_mode.shape} | Test Acc: {acc*100:5.1f}% | Test AUC: {auc:.3f}")
        assert probas.shape == (len(y_te), 2), "Sai shape xác suất!"
        assert np.all(probas >= 0.0) and np.all(probas <= 1.0), "Xác suất ngoài [0, 1]!"

    print("\n" + "=" * 70)
    print("=== TOÀN BỘ KIỂM THỬ 3 NHÁNH CỐT LÕI HOÀN TẤT THÀNH CÔNG! ===")
    print("=" * 70)
