import os
import glob
import warnings
import numpy as np
import pandas as pd
import nibabel as nib
import mne

warnings.filterwarnings('ignore')

# ==========================================
# CẤU HÌNH ĐƯỜNG DẪN & THÔNG SỐ fMRI
# ==========================================
RAW_EEG_DIR = r"D:\eeg_fmri_fusion\data\raw\xp1"
RAW_EEG_SFREQ = 5000.0  # Tần số lấy mẫu raw EEG (Brain Products: 5000 Hz, SamplingInterval=200us)
FUNC_FMRI_DIR = r"D:\eeg_fmri_fusion\data\derivatives"
BLOCK_SEC = 20          # Thời lượng 1 khối (giây)
FD_THRESH = 0.5         # Ngưỡng nảy giật đầu Framewise Displacement (mm)
MAX_FD_RATIO = 0.20     # Ngưỡng loại khối nếu > 20% volume bị nhiễu FD (> 0.5 mm)

def find_fmri_files(func_dir):
    """Quét và trả về danh sách các file fMRI task-motorloc preprocessed."""
    search_pattern = os.path.join(func_dir, "sub-xp1*", "func", "*task-motorloc_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz")
    return glob.glob(search_pattern)

def get_eeg_first_r128_and_onsets(vmrk_path, sfreq=RAW_EEG_SFREQ):
    """
    Đọc trực tiếp file .vmrk của raw EEG để tìm thời điểm xung R128 đầu tiên (t_fMRI = 0)
    và tính mốc Onset fMRI đồng bộ:
        t_fmri_sec = (sample_marker - sample_first_R128) / sfreq
    Tự động phục hồi mốc Rest (S 99) đầu tiên nếu bị thiếu (20s trước mốc Task đầu tiên)
    theo đặc tả của bộ dữ liệu ds002336.
    Áp dụng dung sai jitter phần cứng [-0.5s, 0.0s) riêng cho Block 0.
    """
    if not os.path.exists(vmrk_path):
        raise FileNotFoundError(f"Raw EEG marker file not found: {vmrk_path}")

    r128_samples = []
    protocol_events = []

    with open(vmrk_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            line = line.strip()
            if not line.startswith('Mk'):
                continue
            parts = line.split('=')
            if len(parts) < 2:
                continue
            fields = parts[1].split(',')
            if len(fields) < 3:
                continue
            m_desc = fields[1].strip()
            try:
                m_pos = int(fields[2].strip())
            except ValueError:
                continue

            if 'R128' in m_desc:
                r128_samples.append(m_pos)
            elif m_desc == 'S 99':
                protocol_events.append({'sample': m_pos, 'desc': 'S 99', 'label': 0})
            elif any(k == m_desc for k in ['S  1', 'S 1', 'S  2', 'S 2']):
                protocol_events.append({'sample': m_pos, 'desc': m_desc, 'label': 1})

    if not r128_samples:
        raise RuntimeError(f"CRITICAL ERROR: No scanner volume trigger (R128) found in {vmrk_path}!")

    first_r128 = r128_samples[0]

    # Phục hồi mốc Rest (S 99) nếu mốc giao thức đầu tiên là Task (bị thiếu mốc Rest đầu)
    if protocol_events and protocol_events[0]['label'] == 1:
        first_task_sample = protocol_events[0]['sample']
        inferred_sample = first_task_sample - int(round(BLOCK_SEC * sfreq))
        protocol_events.insert(0, {'sample': inferred_sample, 'desc': 'S 99 (inferred)', 'label': 0})

    onsets = []
    for idx, ev in enumerate(protocol_events):
        raw_t_sec = (ev['sample'] - first_r128) / sfreq

        if idx == 0:
            # Dung sai jitter phần cứng cho Block 0: cho phép [-0.5s, 0.0s)
            if -0.5 <= raw_t_sec < 0.0:
                print(f"WARNING: Minor hardware jitter detected on Block 0 (t = {raw_t_sec:.4f}s). Clamped to 0.0s.")
                t_sec = 0.0
            elif raw_t_sec < -0.5:
                raise ValueError(
                    f"Severe marker misalignment: Block 0 onset ({raw_t_sec:.4f}s) precedes scanner start by > 0.5s!"
                )
            else:
                t_sec = raw_t_sec
        else:
            # Các khối tiếp theo bắt buộc phải có timestamp dương hợp lệ
            if raw_t_sec < 0.0:
                raise ValueError(
                    f"Invalid negative onset on Block {idx} ({raw_t_sec:.4f}s) after scanner start!"
                )
            t_sec = raw_t_sec

        onsets.append({
            't_sec': t_sec,
            'label': ev['label'],
            'block_idx': idx  # 0-based protocol index trước khi lọc QC
        })

    return onsets

def process_subject_fmri(bold_path):
    """
    Tiền xử lý dữ liệu fMRI cho 1 subject:
    1. Đọc TR và BOLD image
    2. Đọc file Confounds TSV
    3. Trích xuất Onsets và lọc QC khối bị rung lắc đầu (FD > 0.5 mm)
    """
    subject_id = os.path.basename(bold_path).split('_')[0]
    print(f"\n[{subject_id}] Loading fMRI BOLD image...")
    
    # 1. Tải ảnh fMRI 4D và tự động đọc TR từ Header
    img = nib.load(bold_path)
    tr = float(img.header.get_zooms()[3])
    total_volumes = img.shape[3]
    vols_per_block = int(round(BLOCK_SEC / tr))
    print(f"[{subject_id}] Detected TR = {tr:.2f}s | Total Volumes = {total_volumes} | Vols/Block = {vols_per_block}")

    # 2. Đọc file Confounds TSV đi kèm
    confounds_path = bold_path.replace("space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz", "desc-confounds_timeseries.tsv")
    if not os.path.exists(confounds_path):
        print(f"[{subject_id}] ERROR: Confounds TSV file not found!")
        return None
        
    confounds_df = pd.read_csv(confounds_path, sep='\t')
    
    # Lấy 6 tham số cử động + cột cosine* + cột framewise_displacement
    motion_cols = ['trans_x', 'trans_y', 'trans_z', 'rot_x', 'rot_y', 'rot_z']
    cosine_cols = [c for c in confounds_df.columns if c.startswith('cosine')]
    
    # Thay thế NaN ở dòng đầu tiên của framewise_displacement bằng 0
    confounds_df['framewise_displacement'] = confounds_df['framewise_displacement'].fillna(0)
    
    # Quét các volume có FD > FD_THRESH (0.5 mm) để tạo cột spike regressor
    spike_indices = confounds_df.index[confounds_df['framewise_displacement'] > FD_THRESH].tolist()
    spike_cols = []
    
    if spike_indices:
        print(f"[{subject_id}] Motion Spike Detection: Found {len(spike_indices)} volume(s) with FD > {FD_THRESH} mm at index(es): {spike_indices}")
        for idx in spike_indices:
            col_name = f"spike_vol_{idx}"
            confounds_df[col_name] = 0.0
            confounds_df.loc[idx, col_name] = 1.0
            spike_cols.append(col_name)
    else:
        print(f"[{subject_id}] Motion Spike Detection: Scan is clean (0 volumes with FD > {FD_THRESH} mm).")
    
    # 3. Đồng bộ Onset từ file raw EEG .vmrk
    eeg_vmrk_path = os.path.join(RAW_EEG_DIR, subject_id, "eeg", f"{subject_id}_task-motorloc_eeg.vmrk")
    if not os.path.exists(eeg_vmrk_path):
        print(f"[{subject_id}] SKIPPED: Corresponding raw EEG marker file not found: {eeg_vmrk_path}")
        return None
        
    onsets = get_eeg_first_r128_and_onsets(eeg_vmrk_path)
    
    # 4. Cắt khối & Kiểm định chất lượng QC fMRI
    valid_blocks = []
    dropped_blocks = 0
    
    for onset_info in onsets:
        t_sec = onset_info['t_sec']
        label = onset_info['label']
        block_idx = onset_info['block_idx']
        
        # Đổi thời điểm giây sang vị trí Volume quét
        start_vol = int(round(t_sec / tr))
        end_vol = start_vol + vols_per_block
        
        # Bỏ qua nếu khối nằm vượt quá thời lượng quét fMRI
        if end_vol > total_volumes:
            continue
            
        # Kiểm tra chỉ số Framewise Displacement (FD) trong khối
        block_fd = confounds_df['framewise_displacement'].iloc[start_vol:end_vol].values
        noisy_vols = np.sum(block_fd > FD_THRESH)
        noisy_ratio = noisy_vols / vols_per_block
        
        # QC: Nếu > 20% số volume trong khối có FD > 0.5 mm -> Loại bỏ khối
        if noisy_ratio > MAX_FD_RATIO:
            dropped_blocks += 1
            continue
            
        valid_blocks.append({
            'subject_id': subject_id,
            'block_idx': block_idx,
            'label': label,
            'start_vol': start_vol,
            'end_vol': end_vol,
            'start_sec': t_sec,
            'duration_sec': BLOCK_SEC
        })
        
    n_rest = sum(1 for b in valid_blocks if b['label'] == 0)
    n_task = sum(1 for b in valid_blocks if b['label'] == 1)
    seq_str = "-".join(["R" if b['label'] == 0 else "T" for b in valid_blocks])
    print(f"[{subject_id}] COMPLETED: Extracted {len(valid_blocks)} valid fMRI blocks (Rest: {n_rest}, Task: {n_task}) | Sequence: {seq_str}")
    print(f"[{subject_id}] QC: Dropped {dropped_blocks} blocks due to head motion (FD > {FD_THRESH} mm).")
    
    return {
        'subject_id': subject_id,
        'bold_path': bold_path,
        'confounds_df': confounds_df,
        'motion_cols': motion_cols,
        'cosine_cols': cosine_cols,
        'spike_cols': spike_cols,
        'tr': tr,
        'valid_blocks': valid_blocks
    }

# ==========================================
# TEST & DEBUG SCRIPT
# ==========================================
if __name__ == "__main__":
    print("=== STARTING fMRI PREPROCESSING MODULE TEST ===")
    
    fmri_files = find_fmri_files(FUNC_FMRI_DIR)
    print(f"Found {len(fmri_files)} fMRI task-motorloc files.")
    
    if len(fmri_files) == 0:
        print("ERROR: Check FUNC_FMRI_DIR path. No files found!")
    else:
        # Test thử trên subject đầu tiên (sub-xp101)
        test_file = fmri_files[0]
        print(f"\n-> Testing file: {test_file}")
        
        result = process_subject_fmri(test_file)
        
        if result:
            print("\n--- SANITY CHECK fMRI OUTPUT ---")
            print(f"Subject ID: {result['subject_id']}")
            print(f"TR: {result['tr']} seconds")
            print(f"Number of motion parameters: {len(result['motion_cols'])}")
            print(f"Number of cosine high-pass columns: {len(result['cosine_cols'])}")
            print(f"Number of valid 20s blocks: {len(result['valid_blocks'])}")
            if len(result['valid_blocks']) > 0:
                print(f"First block info: {result['valid_blocks'][0]}")
            print("==========================================")