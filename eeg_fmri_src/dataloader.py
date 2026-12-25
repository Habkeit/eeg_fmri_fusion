import os
import sys
import numpy as np

# Đảm bảo in tiếng Việt / ký tự đặc biệt an toàn trên Windows Console
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')

# Import các hàm xử lý từ 4 file đã viết
from preprocess_eeg import find_motorloc_files as find_eeg_files, process_subject_eeg
from features_eeg import process_and_save_run_features as extract_eeg_features

from preprocess_fmri import find_fmri_files, process_subject_fmri
from features_fmri import process_and_save_fmri_features as extract_fmri_features

# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN
# ==========================================
RAW_EEG_DIR = r"D:\eeg_fmri_fusion\data\raw\xp1"
EEG_DIR = r"D:\eeg_fmri_fusion\data\raw\xp1\derivatives"
FMRI_DIR = r"D:\eeg_fmri_fusion\data\derivatives"
FEATURES_DIR = r"D:\eeg_fmri_fusion\results\features"

def count_raw_run_markers(subject_id, raw_dir=RAW_EEG_DIR):
    """Đếm số lượng marker từng loại trong file raw .vmrk của run."""
    vmrk_path = os.path.join(raw_dir, subject_id, "eeg", f"{subject_id}_task-motorloc_eeg.vmrk")
    if not os.path.exists(vmrk_path):
        return {}
    counts = {}
    with open(vmrk_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if line.startswith('Mk'):
                parts = line.split('=')
                if len(parts) >= 2:
                    fields = parts[1].split(',')
                    if len(fields) >= 2:
                        desc = fields[1].strip()
                        if desc:
                            counts[desc] = counts.get(desc, 0) + 1
    return counts

def ensure_features_exist(subject_id, eeg_file, fmri_file):
    """
    Kiểm tra xem đặc trưng của subject đã được trích xuất chưa.
    Nếu chưa, tự động chạy pipeline trích xuất.
    """
    eeg_npz = os.path.join(FEATURES_DIR, f"{subject_id}_eeg_features.npz")
    fmri_npz = os.path.join(FEATURES_DIR, f"{subject_id}_fmri_features.npz")
    
    # 1. Kiểm tra & Trích xuất EEG
    if not os.path.exists(eeg_npz):
        print(f"[{subject_id}] Missing EEG features. Generating...")
        eeg_blocks = process_subject_eeg(eeg_file)
        if eeg_blocks:
            extract_eeg_features(eeg_blocks, subject_id)
            
    # 2. Kiểm tra & Trích xuất fMRI
    if not os.path.exists(fmri_npz):
        print(f"[{subject_id}] Missing fMRI features. Generating...")
        fmri_prep = process_subject_fmri(fmri_file)
        if fmri_prep:
            extract_fmri_features(fmri_prep)

def load_multimodal_data(return_block_idx=False):
    """
    Tải toàn bộ dữ liệu, thực hiện Inner Join giữa EEG và fMRI theo block_idx.
    Trả về: 
        Nếu return_block_idx=False: X_eeg, X_fmri, y, groups
        Nếu return_block_idx=True:  X_eeg, X_fmri, y, groups, block_idx
    """
    print("=== MULTIMODAL DATALOADER: GATHERING DATA ===")
    
    # Quét danh sách file hợp lệ
    eeg_files = find_eeg_files(EEG_DIR)
    fmri_files = find_fmri_files(FMRI_DIR)
    
    # Tạo dictionary map subject_id với đường dẫn file
    eeg_dict = {os.path.basename(f).split('_')[0]: f for f in eeg_files}
    fmri_dict = {os.path.basename(f).split('_')[0]: f for f in fmri_files}
    
    # Lấy danh sách các subject CÓ ĐẦY ĐỦ CẢ EEG LẪN fMRI (Bỏ qua sub-xp102 tự động)
    valid_subjects = sorted(list(set(eeg_dict.keys()) & set(fmri_dict.keys())))
    print(f"Found {len(valid_subjects)} subjects with both EEG and fMRI task-motorloc data.")
    
    X_eeg_all, X_fmri_all = [], []
    y_all, groups_all = [], []
    block_idx_all = []
    
    for subject_id in valid_subjects:
        # 1. Đảm bảo file .npz đặc trưng đã tồn tại
        ensure_features_exist(subject_id, eeg_dict[subject_id], fmri_dict[subject_id])
        
        eeg_npz_path = os.path.join(FEATURES_DIR, f"{subject_id}_eeg_features.npz")
        fmri_npz_path = os.path.join(FEATURES_DIR, f"{subject_id}_fmri_features.npz")
        
        # Nếu quá trình trích xuất thất bại (dữ liệu quá nhiễu bị loại hết), bỏ qua subject này
        if not os.path.exists(eeg_npz_path) or not os.path.exists(fmri_npz_path):
            print(f"[{subject_id}] WARNING: Could not load features. Skipping subject.")
            continue
            
        # 2. Tải dữ liệu từ file .npz
        data_eeg = np.load(eeg_npz_path)
        data_fmri = np.load(fmri_npz_path)
        
        eeg_blocks = data_eeg['block_idx']
        fmri_blocks = data_fmri['block_idx']
        
        # 3. THỰC HIỆN INNER JOIN: Chỉ lấy những khối tồn tại ở CẢ 2 nhánh
        common_blocks, eeg_idx, fmri_idx = np.intersect1d(eeg_blocks, fmri_blocks, return_indices=True)
        
        if len(common_blocks) == 0:
            print(f"[{subject_id}] WARNING: No common blocks between EEG and fMRI after QC. Skipping.")
            continue
            
        # KIỂM TRA AN TOÀN NGHIÊM NGẶT (Strict Safety Assertion): Đảm bảo nhãn khớp tuyệt đối giữa EEG và fMRI
        eeg_labels = data_eeg['y'][eeg_idx]
        fmri_labels = data_fmri['y'][fmri_idx]
        assert np.array_equal(eeg_labels, fmri_labels), (
            f"[{subject_id}] CRITICAL ERROR: Label mismatch between EEG and fMRI for aligned blocks!\n"
            f"Common blocks: {common_blocks}\n"
            f"EEG labels:  {eeg_labels}\n"
            f"fMRI labels: {fmri_labels}"
        )
        
        # 4. Trích xuất dữ liệu đã khớp cặp
        X_eeg_aligned = data_eeg['X'][eeg_idx]
        X_fmri_aligned = data_fmri['X'][fmri_idx]
        y_aligned = eeg_labels
        
        # 5. Lưu vào mảng tổng
        X_eeg_all.append(X_eeg_aligned)
        X_fmri_all.append(X_fmri_aligned)
        y_all.append(y_aligned)
        block_idx_all.append(common_blocks)
        
        # Tạo mảng groups chứa ID của subject (Dùng cho Leave-One-Subject-Out CV)
        # Chuyển ID chuỗi (sub-xp101) thành số nguyên (101)
        sub_num = int(subject_id[-3:]) 
        groups_all.append(np.full(len(common_blocks), sub_num))
        
        # Thống kê nhãn khối và kiểm tra tính luân phiên (R, T, R, T...)
        n_rest = int(np.sum(y_aligned == 0))
        n_task = int(np.sum(y_aligned == 1))
        seq_str = "-".join(["R" if y == 0 else "T" for y in y_aligned])
        is_alternating = all(y_aligned[i] == (i % 2) for i in range(len(y_aligned)))
        
        # Thống kê số lượng marker từng loại từ file raw .vmrk
        marker_counts = count_raw_run_markers(subject_id)
        marker_info = ", ".join([f"{k}: {v}" for k, v in sorted(marker_counts.items())])
        
        print(f"[{subject_id}] Aligned {len(common_blocks)} blocks | Rest={n_rest}, Task={n_task} | Alternating(R,T,...)={is_alternating}")
        print(f"  └─ Block Label Sequence : {seq_str}")
        print(f"  └─ Raw Markers in Run   : {marker_info}")
        
    # Ghép tất cả các subject lại thành 1 mảng lớn duy nhất
    X_eeg_final = np.concatenate(X_eeg_all, axis=0)
    X_fmri_final = np.concatenate(X_fmri_all, axis=0)
    y_final = np.concatenate(y_all, axis=0)
    groups_final = np.concatenate(groups_all, axis=0)
    block_idx_final = np.concatenate(block_idx_all, axis=0)
    
    total_rest = int(np.sum(y_final == 0))
    total_task = int(np.sum(y_final == 1))
    
    print("\n=== DATALOADER SUMMARY ===")
    print(f"Total Aligned Blocks (Samples): {len(y_final)}")
    print(f"  └─ Total Rest Blocks (Label 0): {total_rest} ({total_rest / len(y_final) * 100:.1f}%)")
    print(f"  └─ Total Task Blocks (Label 1): {total_task} ({total_task / len(y_final) * 100:.1f}%)")
    print(f"X_eeg shape                   : {X_eeg_final.shape}")
    print(f"X_fmri shape                  : {X_fmri_final.shape}")
    print(f"y shape                       : {y_final.shape}")
    print(f"Groups shape                  : {groups_final.shape}")
    print(f"Block Index shape             : {block_idx_final.shape}")
    print("==========================================\n")
    
    if return_block_idx:
        return X_eeg_final, X_fmri_final, y_final, groups_final, block_idx_final
    return X_eeg_final, X_fmri_final, y_final, groups_final

# ==========================================
# TEST & DEBUG SCRIPT
# ==========================================
if __name__ == "__main__":
    # Chạy thử Dataloader để kiểm tra quá trình nạp và ghép cặp dữ liệu
    X_eeg, X_fmri, y, groups = load_multimodal_data()
    
    print("--- SANITY CHECK FINAL DATA ---")
    print(f"Sample 0 - Target Label: {y[0]}")
    print(f"Sample 0 - Subject Group ID: {groups[0]}")
    print(f"Sample 0 - EEG features (first 3): {X_eeg[0, :3]}")
    print(f"Sample 0 - fMRI features (first 3): {X_fmri[0, :3]}")