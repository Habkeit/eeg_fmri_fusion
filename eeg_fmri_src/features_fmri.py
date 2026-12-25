import os
import numpy as np
import pandas as pd
from scipy.stats import zscore
import nibabel as nib
from nilearn import datasets
from nilearn.maskers import NiftiLabelsMasker
from nilearn.glm.first_level import make_first_level_design_matrix
from sklearn.preprocessing import StandardScaler

# ==========================================
# CẤU HÌNH THÔNG SỐ TRÍCH XUẤT ĐẶC TRƯNG fMRI
# ==========================================
OUTPUT_DIR = r"D:\eeg_fmri_fusion\results\features"

# Tên 4 vùng vỏ cortex vận động trong Atlas AAL
TARGET_ROIS = [
    'Precentral_L', 
    'Precentral_R', 
    'Supp_Motor_Area_L',  # SMA_L
    'Supp_Motor_Area_R'   # SMA_R
]

def load_aal_roi_masker():
    """Tải Atlas AAL và trả về đường dẫn map cùng mã số nguyên ROI mục tiêu."""
    aal = datasets.fetch_atlas_aal(version='SPM12', verbose=0)
    labels = aal['labels']
    indices = aal['indices']
    
    # Ánh xạ trực tiếp theo mã số nguyên ROI thực tế trong AAL (ví dụ: 2001, 2002, 2401, 2402)
    target_codes = []
    for roi in TARGET_ROIS:
        if roi not in labels:
            raise ValueError(f"ROI '{roi}' không tồn tại trong Atlas AAL.")
        pos = labels.index(roi)
        target_codes.append(int(indices[pos]))
            
    return aal['maps'], target_codes

def extract_roi_timeseries(bold_img_path, aal_maps_path, target_codes):
    """Trích xuất chuỗi thời gian BOLD trung bình cho 4 vùng ROI AAL theo đúng mã số nguyên."""
    # Khởi tạo NiftiLabelsMasker
    masker = NiftiLabelsMasker(
        labels_img=aal_maps_path,
        resampling_target="data",
        standardize="psc", # Chuẩn hóa theo % thay đổi tín hiệu BOLD (Percent Signal Change)
        verbose=0
    )
    
    # Trích xuất toàn bộ signal: shape (n_volumes, 116) — NiftiLabelsMasker tự bỏ nhãn nền 0
    all_roi_signals = masker.fit_transform(bold_img_path)
    
    # Lọc bỏ nhãn nền 0 khỏi masker.labels_ để khớp 1-1 với các cột của all_roi_signals
    region_labels = [int(lbl) for lbl in masker.labels_ if int(lbl) != 0]
    assert len(region_labels) == all_roi_signals.shape[1], (
        f"Mismatch giữa số nhãn non-zero ({len(region_labels)}) và số cột ({all_roi_signals.shape[1]})."
    )
    
    selected_indices = [region_labels.index(code) for code in target_codes]
    for col_idx, expected_code in zip(selected_indices, target_codes):
        assert region_labels[col_idx] == expected_code, (
            f"Sai lệch ánh xạ ROI: cột {col_idx} có mã {region_labels[col_idx]} != {expected_code}"
        )
        
    roi_signals = all_roi_signals[:, selected_indices] # Shape: (n_volumes, 4)
    return roi_signals

def run_single_block_glm(roi_signals, valid_blocks, confounds_df, motion_cols, cosine_cols, tr, spike_cols=None):
    """
    Chạy LSS GLM (Least-Squares Separate) chuẩn cho thiết kế 2 trạng thái Rest/Task:
    - 'target_block': khối 20s mục tiêu hiện tại.
    - 'other_tasks': toàn bộ các khối Task (label == 1) ngoại trừ target_block
      (7 khối Task nếu target_block là Task; 8 khối Task nếu target_block là Rest).
    Không gộp khối Rest để tránh đa cộng tuyến với intercept và giữ Rest làm đường nền ngầm.
    """
    n_volumes = roi_signals.shape[0]
    frame_times = np.arange(n_volumes) * tr
    
    X_beta = []
    labels = []
    block_indices = []
    
    # Lấy ma trận nhiễu Confound (6 cử động + các cột cosine + spike)
    if spike_cols is None:
        spike_cols = []
    confound_cols = motion_cols + cosine_cols + spike_cols
    confounds_matrix = confounds_df[confound_cols].values
    
    for i, block in enumerate(valid_blocks):
        # Dựng đoạn sự kiện (events) chuẩn LSS cho khối đích + các khối Task khác
        events_list = [{
            'trial_type': 'target_block',
            'onset': block['start_sec'],
            'duration': block['duration_sec']
        }]
        for j, ob in enumerate(valid_blocks):
            if j != i and ob['label'] == 1:
                events_list.append({
                    'trial_type': 'other_tasks',
                    'onset': ob['start_sec'],
                    'duration': ob['duration_sec']
                })
        events = pd.DataFrame(events_list)
        
        # Tạo Ma trận Thiết kế (Design Matrix) với hàm HRF spm
        design_matrix = make_first_level_design_matrix(
            frame_times=frame_times,
            events=events,
            hrf_model='spm',
            add_regs=confounds_matrix,
            add_reg_names=confound_cols,
            drift_model=None # Đã dùng cột cosine làm high-pass filter
        )
        
        # Giải phương trình GLM tuyến tính (Ordinary Least Squares) cho 4 ROI
        X_mat = design_matrix.values
        Y_mat = roi_signals # Shape: (n_volumes, 4)
        
        beta_weights, _, _, _ = np.linalg.lstsq(X_mat, Y_mat, rcond=None)
        
        # Lấy đúng cột 'target_block' theo tên cột
        target_col_idx = list(design_matrix.columns).index('target_block')
        target_beta = beta_weights[target_col_idx, :] # Shape: (4,)
        
        X_beta.append(target_beta)
        labels.append(block['label'])
        block_indices.append(block['block_idx'])
        
    return np.array(X_beta), np.array(labels), block_indices

def process_and_save_fmri_features(prep_result):
    """Tổng hợp trích xuất đặc trưng fMRI và chuẩn hóa Z-score theo run."""
    if not prep_result or len(prep_result['valid_blocks']) == 0:
        return None
        
    subject_id = prep_result['subject_id']
    valid_blocks = prep_result['valid_blocks']
    n_rest = sum(1 for b in valid_blocks if b['label'] == 0)
    n_task = sum(1 for b in valid_blocks if b['label'] == 1)
    seq_str = "-".join(["R" if b['label'] == 0 else "T" for b in valid_blocks])
    print(f"[{subject_id}] Extracting fMRI Beta features for 4 ROIs across {len(valid_blocks)} blocks (Rest: {n_rest}, Task: {n_task}) | Sequence: {seq_str}...")
    
    # 1. Tải Atlas AAL và trích xuất chuỗi thời gian 4 ROI
    aal_maps, target_indices = load_aal_roi_masker()
    roi_signals = extract_roi_timeseries(prep_result['bold_path'], aal_maps, target_indices)
    
    # 2. Chạy Single-block GLM lấy 4 Beta đặc trưng
    X_raw, labels, block_indices = run_single_block_glm(
        roi_signals, 
        prep_result['valid_blocks'], 
        prep_result['confounds_df'], 
        prep_result['motion_cols'], 
        prep_result['cosine_cols'], 
        prep_result['tr'],
        prep_result.get('spike_cols', [])
    )
    
    # 3. CHUẨN HÓA Z-SCORE theo từng run (không dùng nhãn)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    
    # 4. LƯU TRỮ DỮ LIỆU
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # Lưu dạng NumPy (kèm X_raw chưa Z-score phục vụ tính hiệu Task - Rest)
    npz_path = os.path.join(OUTPUT_DIR, f"{subject_id}_fmri_features.npz")
    np.savez(npz_path, X=X_scaled, X_raw=X_raw, y=labels, block_idx=block_indices)
    
    # Lưu dạng CSV
    roi_cols = ['Beta_Precentral_L', 'Beta_Precentral_R', 'Beta_SMA_L', 'Beta_SMA_R']
    df = pd.DataFrame(X_scaled, columns=roi_cols)
    df.insert(0, 'subject_id', subject_id)
    df.insert(1, 'block_idx', block_indices)
    df.insert(2, 'label', labels)
    
    csv_path = os.path.join(OUTPUT_DIR, f"{subject_id}_fmri_features.csv")
    df.to_csv(csv_path, index=False)
    
    print(f"[{subject_id}] Saved fMRI Z-score Beta features to: {npz_path}")
    return X_scaled, labels

# ==========================================
# TEST & DEBUG SCRIPT
# ==========================================
if __name__ == "__main__":
    from preprocess_fmri import find_fmri_files, process_subject_fmri, FUNC_FMRI_DIR
    
    print("=== STARTING fMRI FEATURE EXTRACTION FOR ALL VALID SUBJECTS ===")
    
    fmri_files = sorted(find_fmri_files(FUNC_FMRI_DIR))
    if not fmri_files:
        print("ERROR: No fMRI files found!")
    else:
        for fpath in fmri_files:
            sid = os.path.basename(fpath).split('_')[0]
            if sid == 'sub-xp102':
                continue
            prep_res = process_subject_fmri(fpath)
            if prep_res:
                X, y = process_and_save_fmri_features(prep_res)
                print(f"[{sid}] Sanity check -> shape={X.shape}, mean={np.mean(X):.4f}, std={np.std(X):.4f}")
        print("==================================================")