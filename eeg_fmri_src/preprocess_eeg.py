import os
import glob
import re
import warnings
import numpy as np
import mne

# Tắt các cảnh báo không cần thiết từ MNE/Python
warnings.filterwarnings('ignore', category=RuntimeWarning)

# ==========================================
# CẤU HÌNH CÁC HẰNG SỐ (Dễ dàng tinh chỉnh)
# ==========================================
RAW_EEG_DIR = r"D:\eeg_fmri_fusion\data\raw\xp1"
DATA_DIR = r"D:\eeg_fmri_fusion\data\raw\xp1\derivatives"
TARGET_CHANNELS = ['FC1', 'FC2', 'C1', 'C2', 'C3', 'C4', 'CP1', 'CP2']
L_FREQ = 1.0                 # Lọc thông cao (High-pass) 1 Hz (loại bỏ DC drift)
H_FREQ = 45.0                # Lọc thông thấp (Low-pass) 45 Hz
SFREQ = 200                  # Tần số lấy mẫu (Hz)
BLOCK_SEC = 20               # Thời lượng 1 khối (giây)
WINDOW_SEC = 2               # Thời lượng 1 cửa sổ (giây)
PTP_THRESH = 300             # Ngưỡng nhiễu Peak-to-Peak (microVolts)
WARN_IMPEDANCE_THRESH = 20.0 # Ngưỡng ghi nhận cảnh báo trở kháng (kOhm)
BAD_IMPEDANCE_THRESH = 50.0  # Ngưỡng xác định kênh hỏng do trở kháng cực đoan (kOhm)
FLAT_PTP_THRESH_UV = 1.0     # Ngưỡng phát hiện kênh phẳng theo PTP (microVolts)
FLAT_STD_THRESH_UV = 0.1     # Ngưỡng phát hiện kênh phẳng theo STD (microVolts)
MIN_VALID_WINDOWS = 8        # Yêu cầu >= 8/10 cửa sổ hợp lệ (>= 80% thời lượng sạch, tương đồng fMRI)
MAX_INTERPOLATE_TARGETS = 2  # Tối đa 2/8 kênh mục tiêu được phép nội suy

def find_motorloc_files(base_dir):
    """Quét và trả về danh sách các file .vhdr của task-motorloc."""
    search_pattern = os.path.join(base_dir, "sub-xp1*", "eeg_pp", "*task-motorloc_eeg_pp.vhdr")
    file_list = glob.glob(search_pattern)
    return file_list

def read_channel_impedances_from_raw_vhdr(raw_vhdr_path):
    """
    Trích xuất bảng trở kháng đầu ghi từ file header raw .vhdr gốc.
    Xử lý toàn diện cả giá trị số lẫn chuỗi phi số học của Brain Products
    (ví dụ 'Out of Range!', '???', 'High', '>...').
    Trả về dict: {channel_name: impedance_in_kohm}
    """
    if not os.path.exists(raw_vhdr_path):
        return {}
        
    imp_dict = {}
    with open(raw_vhdr_path, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()
        
    if 'Impedance [kOhm]' in text:
        imp_section = text.split('Impedance [kOhm]')[1]
        for line in imp_section.splitlines():
            line = line.strip()
            if not line or ':' not in line:
                continue
            parts = line.split(':')
            ch_name = parts[0].strip()
            val_str = parts[1].strip()
            
            val_upper = val_str.upper()
            # Bắt các trường hợp ngoài dải đo, hở mạch hoặc tuột điện cực
            if any(term in val_upper for term in ['OUT OF RANGE', 'HIGH', 'INF', '>']) or '?' in val_str or 'N/A' in val_upper:
                imp_dict[ch_name] = float('inf')
            else:
                try:
                    # Loại bỏ ký tự lạ, khoảng trắng thừa
                    clean_val = re.sub(r'[^\d.]', '', val_str)
                    imp_dict[ch_name] = float(clean_val) if clean_val else float('inf')
                except ValueError:
                    imp_dict[ch_name] = float('inf')
                    
    return imp_dict

def check_and_interpolate_bad_channels(raw, subject_id, target_channels):
    """
    1. Kiểm tra và bổ sung montage 3D nếu thiếu.
    2. Quét trở kháng và độ phẳng trên toàn bộ 63 kênh EEG sạch (đã bỏ ECG).
    3. Đưa các kênh hỏng vào raw.info['bads'] để loại khỏi tập donor channels.
    4. Nếu số kênh mục tiêu bị hỏng vượt quá MAX_INTERPOLATE_TARGETS (2 kênh):
       Trả về None (QC Critical Rejection).
    5. Nếu có 1..2 kênh mục tiêu bị hỏng:
       Nội suy bằng Spherical Spline từ các kênh sạch lân cận.
    6. Nếu cả 8 kênh mục tiêu đều sạch:
       Bỏ qua nội suy, giữ nguyên 100% tín hiệu thực nghiệm.
    """
    # 1. Bảo đảm có thông tin tọa độ không gian 3D
    if raw.get_montage() is None:
        print(f"[{subject_id}] Setting default standard_1020 montage...")
        raw.set_montage('standard_1020', on_missing='ignore')
        
    # 2. Đọc trở kháng từ file raw .vhdr gốc
    raw_vhdr_path = os.path.join(RAW_EEG_DIR, subject_id, "eeg", f"{subject_id}_task-motorloc_eeg.vhdr")
    impedances = read_channel_impedances_from_raw_vhdr(raw_vhdr_path)
    
    # 3. Quét toàn bộ 63 kênh EEG trên tín hiệu đã qua lọc 1-45 Hz (đơn vị uV)
    eeg_channels = raw.ch_names # Đã drop ECG từ trước
    eeg_data = raw.get_data() * 1e6
    ptp_per_ch = np.ptp(eeg_data, axis=1)
    std_per_ch = np.std(eeg_data, axis=1)
    
    bad_channels_all = []
    high_imp_warn = []
    
    for i, ch in enumerate(eeg_channels):
        imp = impedances.get(ch, None)
        
        # Ghi nhận cảnh báo trở kháng > 20 kOhm
        if imp is not None and imp > WARN_IMPEDANCE_THRESH:
            high_imp_warn.append(f"{ch} ({imp:.1f}k)")
            
        # Tiêu chí xác định kênh hỏng thực sự:
        is_flat = (ptp_per_ch[i] < FLAT_PTP_THRESH_UV) or (std_per_ch[i] < FLAT_STD_THRESH_UV)
        has_invalid = np.isnan(ptp_per_ch[i]) or np.isinf(ptp_per_ch[i])
        is_extreme_imp = (imp is not None) and (imp > BAD_IMPEDANCE_THRESH)
        
        if is_flat or has_invalid or is_extreme_imp:
            bad_channels_all.append(ch)
            reasons = []
            if is_flat: reasons.append(f"flat: ptp={ptp_per_ch[i]:.2f}uV, std={std_per_ch[i]:.2f}uV")
            if has_invalid: reasons.append("NaN/Inf")
            if is_extreme_imp: reasons.append(f"extreme imp={imp:.1f}k")
            print(f"[{subject_id}] BAD CHANNEL DETECTED: {ch} -> {', '.join(reasons)}")
            
    if high_imp_warn:
        print(f"[{subject_id}] QC WARNING: {len(high_imp_warn)} channels with impedance > {WARN_IMPEDANCE_THRESH} kOhm: {', '.join(high_imp_warn[:10])}...")
        
    # Gán tất cả kênh hỏng trên toàn đầu vào raw.info['bads']
    raw.info['bads'] = bad_channels_all
    
    # 4. Kiểm tra riêng 8 kênh mục tiêu
    bad_targets = [ch for ch in target_channels if ch in bad_channels_all]
    
    if len(bad_targets) == 0:
        print(f"[{subject_id}] All 8 target motor channels are clean. Skipping interpolation.")
        return raw
    elif len(bad_targets) <= MAX_INTERPOLATE_TARGETS:
        print(f"[{subject_id}] Interpolating {len(bad_targets)} target channel(s) {bad_targets} (total bads on scalp: {len(bad_channels_all)})...")
        raw.interpolate_bads(reset_bads=True, verbose='ERROR')
        print(f"[{subject_id}] Spherical spline interpolation completed.")
        return raw
    else:
        print(f"[{subject_id}] QC CRITICAL REJECTION: {len(bad_targets)} target channels are bad (> {MAX_INTERPOLATE_TARGETS}). Subject unusable!")
        return None

def process_subject_eeg(vhdr_path):
    """
    Tiền xử lý tín hiệu EEG cho 1 subject.
    Trả về danh sách các khối (blocks), mỗi khối chứa các cửa sổ 2s hợp lệ.
    """
    subject_id = os.path.basename(vhdr_path).split('_')[0]
    print(f"\n[{subject_id}] Loading data...")

    # 1. Đọc file raw
    raw = mne.io.read_raw_brainvision(vhdr_path, preload=True, verbose='ERROR')
    
    # BỎ KÊNH ECG NGAY LẬP TỨC TRƯỚC KHI LỌC VÀ NỘI SUY
    ecg_chs = [ch for ch in raw.ch_names if ch.upper() == 'ECG']
    if ecg_chs:
        raw.drop_channels(ecg_chs)
        print(f"[{subject_id}] Dropped non-EEG channels: {ecg_chs}")

    # 2. KIỂM TRA ĐỦ 8 KÊNH MỤC TIÊU TRONG FILE
    missing_chs = [ch for ch in TARGET_CHANNELS if ch not in raw.ch_names]
    if missing_chs:
        print(f"[{subject_id}] SKIPPED: Missing channels {missing_chs}")
        return None

    # 3. BẢO ĐẢM MONTAGE 3D
    if raw.get_montage() is None:
        raw.set_montage('standard_1020', on_missing='ignore')

    # 4. LỌC BĂNG THÔNG (Bandpass filter 1 - 45 Hz) - Triệt tiêu hoàn toàn DC drift
    print(f"[{subject_id}] Filtering bandpass {L_FREQ}-{H_FREQ} Hz...")
    raw.filter(l_freq=L_FREQ, h_freq=H_FREQ, verbose='ERROR')

    # 5. QUÉT 63 KÊNH & NỘI SUY KÊNH XẤU CÓ KIỂM SOÁT
    raw = check_and_interpolate_bad_channels(raw, subject_id, TARGET_CHANNELS)
    if raw is None:
        print(f"[{subject_id}] SKIPPED: Subject failed EEG channel quality control.")
        return None

    # 6. TRÍCH XUẤT 8 KÊNH MỤC TIÊU SẠCH SẼ
    raw.pick(TARGET_CHANNELS)
    
    # 7. Trích xuất Onset (Events)
    events, event_dict = mne.events_from_annotations(raw, verbose='ERROR')
    
    rest_id = None
    task_id = None
    
    # Tìm ID tương ứng với marker S 99 (Rest) và S 1 / S 2 (Task)
    for annot, e_id in event_dict.items():
        if 'S 99' in annot:
            rest_id = e_id
        elif any(task_mrk in annot for task_mrk in ['S  1', 'S 1', 'S  2', 'S 2']):
            task_id = e_id
            
    if rest_id is None or task_id is None:
        print(f"[{subject_id}] ERROR: Rest (S 99) or Task (S1/S2) markers not found.")
        return None
        
    print(f"[{subject_id}] Marker IDs -> Rest: {rest_id}, Task: {task_id}")

    # 8. Lấy danh sách protocol events và phục hồi mốc Rest (S 99) đầu nếu bị thiếu
    block_samples = BLOCK_SEC * SFREQ   # 20 * 200 = 4000 samples
    window_samples = WINDOW_SEC * SFREQ # 2 * 200 = 400 samples
    n_windows_per_block = BLOCK_SEC // WINDOW_SEC # 10 cửa sổ
    
    protocol_events = []
    for event in events:
        onset = event[0]
        e_type = event[2]
        if e_type == rest_id:
            protocol_events.append({'sample': onset, 'label': 0, 'desc': 'S 99'})
        elif e_type == task_id:
            protocol_events.append({'sample': onset, 'label': 1, 'desc': 'Task'})
            
    # Phục hồi mốc Rest (S 99) nếu mốc đầu tiên là Task (bị thiếu mốc Rest đầu)
    if protocol_events and protocol_events[0]['label'] == 1:
        first_task_sample = protocol_events[0]['sample']
        inferred_sample = first_task_sample - block_samples
        if inferred_sample >= 0:
            print(f"[{subject_id}] Reconstructed missing initial Rest (S 99) block at sample {inferred_sample}.")
            protocol_events.insert(0, {'sample': inferred_sample, 'label': 0, 'desc': 'S 99 (inferred)'})
        else:
            print(f"[{subject_id}] WARNING: Cannot infer initial Rest block; negative sample index.")

    # 9. Cắt khối & Kiểm định chất lượng (QC)
    data = raw.get_data() 
    
    subject_blocks = []
    total_windows = 0
    dropped_windows = 0
    
    for proto_idx, ev in enumerate(protocol_events):
        onset = ev['sample']
        label = ev['label']
        
        # Bỏ qua nếu khối nằm vượt quá chiều dài dữ liệu
        if onset + block_samples > data.shape[1]:
            continue
            
        # Trích xuất dữ liệu của khối 20s: shape (8 kênh, 4000 samples)
        block_data = data[:, onset : onset + block_samples]
        
        # Chia thành 10 cửa sổ (axis=1 là chia theo trục thời gian)
        windows = np.split(block_data, n_windows_per_block, axis=1)
        
        valid_windows = []
        for win in windows:
            total_windows += 1
            
            # Tính Peak-to-Peak. MNE dùng Volts -> Nhân 1e6 để ra microVolts (uV)
            ptp = np.ptp(win, axis=1) * 1e6 
            
            # QC: Nếu bất kỳ kênh nào trong cửa sổ nảy quá 300 uV thì loại bỏ cửa sổ đó
            if np.any(ptp > PTP_THRESH):
                dropped_windows += 1
                continue
                
            valid_windows.append(win)
            
        # ĐỒNG BỘ TIÊU CHUẨN QC VỚI fMRI: Yêu cầu >= 80% thời lượng sạch (MIN_VALID_WINDOWS = 8)
        if len(valid_windows) >= MIN_VALID_WINDOWS:
            subject_blocks.append({
                'subject_id': subject_id,
                'block_idx': proto_idx, # Preserve exact 0-based protocol block_idx!
                'label': label,
                'windows': np.array(valid_windows) # Shape: (n_valid >= 8, 8, 400)
            })
        else:
            print(f"[{subject_id}] QC DROP: Block {proto_idx} rejected (only {len(valid_windows)}/{n_windows_per_block} clean windows, requires >= {MIN_VALID_WINDOWS}).")
            
    n_rest = sum(1 for b in subject_blocks if b['label'] == 0)
    n_task = sum(1 for b in subject_blocks if b['label'] == 1)
    seq_str = "-".join(["R" if b['label'] == 0 else "T" for b in subject_blocks])
    print(f"[{subject_id}] COMPLETED: Extracted {len(subject_blocks)} valid blocks (Rest: {n_rest}, Task: {n_task}) | Sequence: {seq_str}")
    print(f"[{subject_id}] QC: Dropped {dropped_windows}/{total_windows} noisy windows (>{PTP_THRESH} uV).")
    
    return subject_blocks

# ==========================================
# TEST & DEBUG SCRIPT
# ==========================================
if __name__ == "__main__":
    print("=== STARTING EEG PREPROCESSING MODULE TEST ===")
    
    files = find_motorloc_files(DATA_DIR)
    print(f"Found {len(files)} task-motorloc files.")
    
    if len(files) == 0:
        print("ERROR: Check DATA_DIR path. No files found!")
    else:
        # Chạy test thử trên 1 subject đầu tiên để debug
        test_file = files[0]
        print(f"\n-> Testing file: {test_file}")
        
        blocks = process_subject_eeg(test_file)
        
        if blocks:
            # Kiểm tra cấu trúc của 1 khối đầu tiên
            first_block = blocks[0]
            print("\n--- SANITY CHECK OUTPUT ---")
            print(f"Number of 20s blocks extracted: {len(blocks)}")
            print(f"First block label (0=Rest, 1=Task): {first_block['label']}")
            print(f"Tensor shape of windows in block 1: {first_block['windows'].shape}")
            print(f"-> Meaning: (Valid windows, Channels ({len(TARGET_CHANNELS)}), Samples ({WINDOW_SEC*SFREQ}))")
            print("==========================================")
