import os
import numpy as np
import pandas as pd
from mne.time_frequency import psd_array_welch
from sklearn.preprocessing import StandardScaler

# ==========================================
# CẤU HÌNH THÔNG SỐ TRÍCH XUẤT ĐẶC TRƯNG
# ==========================================
SFREQ = 200            # Tần số lấy mẫu
MU_BAND = (8, 13)      # Dải Mu (Hz)
BETA_BAND = (13, 30)   # Dải Beta (Hz)
TARGET_CHANNELS = ['FC1', 'FC2', 'C1', 'C2', 'C3', 'C4', 'CP1', 'CP2']
OUTPUT_DIR = r"D:\eeg_fmri_fusion\results\features"

def calculate_window_log_bandpower(window_data):
    """
    Tính Log-bandpower (mu, beta) cho 1 cửa sổ 2s.
    window_data: ma trận (8 kênh, 400 mẫu)
    Trả về vector 16 chiều (8 mu + 8 beta).
    """
    # 1. Tính Mật độ phổ công suất (PSD) bằng phương pháp Welch
    psds, freqs = psd_array_welch(
        window_data, sfreq=SFREQ, fmin=1.0, fmax=45.0, 
        n_fft=256, verbose='ERROR'
    )
    
    # 2. Tìm index của các bin tần số thuộc dải Mu và Beta
    mu_idx = np.logical_and(freqs >= MU_BAND[0], freqs <= MU_BAND[1])
    beta_idx = np.logical_and(freqs >= BETA_BAND[0], freqs <= BETA_BAND[1])
    
    # 3. Tính tổng năng lượng trong dải tần (Bandpower)
    bp_mu = psds[:, mu_idx].sum(axis=1)      # Shape: (8,)
    bp_beta = psds[:, beta_idx].sum(axis=1)  # Shape: (8,)
    
    # 4. Chuyển sang Log10 để chuẩn hóa phân phối dữ liệu
    log_mu = np.log10(bp_mu)
    log_beta = np.log10(bp_beta)
    
    # Nối mảng -> 16 đặc trưng cho cửa sổ này
    window_features = np.concatenate([log_mu, log_beta])
    return window_features

def extract_block_features(block_windows):
    """
    Tính đặc trưng cho 1 khối 20s (gồm nhiều cửa sổ 2s hợp lệ).
    block_windows: ma trận (n_windows, 8 kênh, 400 mẫu)
    Trả về vector 32 chiều (16 Mean + 16 SD).
    """
    all_window_features = []
    
    # Duyệt qua từng cửa sổ trong khối
    for win in block_windows:
        win_feat = calculate_window_log_bandpower(win)
        all_window_features.append(win_feat)
        
    # Chuyển thành ma trận: (n_windows, 16)
    feat_matrix = np.array(all_window_features)
    
    # Tính Mean và SD dọc theo chiều các cửa sổ (axis=0)
    mean_feat = np.mean(feat_matrix, axis=0) # Shape: (16,)
    sd_feat = np.std(feat_matrix, axis=0)    # Shape: (16,)
    
    # Nối vector -> 32 đặc trưng cho toàn khối
    block_vector = np.concatenate([mean_feat, sd_feat])
    return block_vector

def process_and_save_run_features(subject_blocks, subject_id):
    """
    Trích xuất đặc trưng cho toàn bộ các khối trong 1 run,
    thực hiện chuẩn hóa z-score và lưu kết quả.
    """
    if not subject_blocks:
        return None
        
    n_rest = sum(1 for b in subject_blocks if b['label'] == 0)
    n_task = sum(1 for b in subject_blocks if b['label'] == 1)
    seq_str = "-".join(["R" if b['label'] == 0 else "T" for b in subject_blocks])
    print(f"[{subject_id}] Extracting features for {len(subject_blocks)} blocks (Rest: {n_rest}, Task: {n_task}) | Sequence: {seq_str}...")
    
    X_raw = []
    labels = []
    block_indices = []
    
    for block in subject_blocks:
        vec_32 = extract_block_features(block['windows'])
        X_raw.append(vec_32)
        labels.append(block['label'])
        block_indices.append(block['block_idx'])
        
    X_raw = np.array(X_raw) # Shape: (N_blocks, 32)
    labels = np.array(labels)
    
    # CHUẨN HÓA Z-SCORE: Fit và Transform trên toàn bộ Run (không dùng nhãn)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)
    
    # LƯU TRỮ DỮ LIỆU
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. Lưu dạng NumPy (kèm X_raw chưa Z-score phục vụ tính hiệu Task - Rest)
    npz_path = os.path.join(OUTPUT_DIR, f"{subject_id}_eeg_features.npz")
    np.savez(npz_path, X=X_scaled, X_raw=X_raw, y=labels, block_idx=block_indices)
    
    # 2. Lưu dạng CSV
    feat_cols = [f"Mu_Mean_Ch{i+1}" for i in range(8)] + \
                [f"Beta_Mean_Ch{i+1}" for i in range(8)] + \
                [f"Mu_SD_Ch{i+1}" for i in range(8)] + \
                [f"Beta_SD_Ch{i+1}" for i in range(8)]
                
    df = pd.DataFrame(X_scaled, columns=feat_cols)
    df.insert(0, 'subject_id', subject_id)
    df.insert(1, 'block_idx', block_indices)
    df.insert(2, 'label', labels)
    
    csv_path = os.path.join(OUTPUT_DIR, f"{subject_id}_eeg_features.csv")
    df.to_csv(csv_path, index=False)
    
    print(f"[{subject_id}] Saved Z-score feature vectors to: {npz_path}")
    return X_scaled, labels

# ==========================================
# TEST & DEBUG SCRIPT
# ==========================================
if __name__ == "__main__":
    from preprocess_eeg import find_motorloc_files, process_subject_eeg, DATA_DIR
    
    print("=== STARTING EEG FEATURE EXTRACTION MODULE TEST ===")
    
    files = find_motorloc_files(DATA_DIR)
    if files:
        test_file = files[0]
        subject_id = os.path.basename(test_file).split('_')[0]
        
        blocks = process_subject_eeg(test_file)
        
        if blocks:
            X, y = process_and_save_run_features(blocks, subject_id)
            
            print("\n--- SANITY CHECK FEATURE OUTPUT ---")
            print(f"Feature matrix shape (X): {X.shape} -> (Blocks, 32)")
            print(f"Overall Mean of X (Z-score should be ~= 0): {np.mean(X):.4f}")
            print(f"Overall Std of X (Z-score should be ~= 1): {np.std(X):.4f}")
            print(f"First 5 feature values of Block 1:\n{X[0, :5]}")
            print("==================================================")