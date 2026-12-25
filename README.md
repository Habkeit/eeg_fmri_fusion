# HƯỚNG DẪN DỰ ÁN GIẢI MÃ ĐA PHƯƠNG THỨC EEG–fMRI (XP1/XP2)

Tài liệu này cung cấp hướng dẫn đầy đủ từ khâu tải dữ liệu trên OpenNeuro, tiền xử lý fMRI bằng Docker (fMRIPrep), cài đặt môi trường Python, cho đến chạy toàn bộ quy trình trích xuất đặc trưng, huấn luyện Leave-One-Subject-Out (LOSO-CV) và phân tích thống kê sau khi bạn clone dự án từ GitHub.

---

## 📋 MỤC LỤC
1. [Yêu Cầu Phần Cứng & Phần Mềm](#1-yêu-cầu-phần-cứng--phần-mềm)
2. [Tải Mã Nguồn Từ GitHub & Dữ Liệu OpenNeuro (ds002336)](#2-tải-mã-nguồn-từ-github--dữ-liệu-openneuro-ds002336)
3. [Chuẩn Bị File License FreeSurfer](#3-chuẩn-bị-file-license-freesurfer)
4. [Cấu Hình Docker Desktop](#4-cấu-hình-docker-desktop)
5. [Chạy fMRIPrep Bằng Docker](#5-chạy-fmriprep-bằng-docker)
6. [Kiểm Tra Kết Quả Đầu Ra (Outputs)](#6-kiểm-tra-kết-quả-đầu-ra-outputs)
7. [Cấu Trúc Thư Mục Dự Án](#7-cấu-trúc-thư-mục-dự-án)
8. [Cài Đặt Môi Trường Python & Cấu Hình Đường Dẫn](#8-cài-đặt-môi-trường-python--cấu-hình-đường-dẫn)
9. [Giải Thích Kiến Trúc Tiền Xử Lý & Trích Xuất Đặc Trưng](#9-giải-thích-kiến-trúc-tiền-xử-lý--trích-xuất-đặc-trưng)
10. [Mô Hình Học Máy & Giải Mã Đa Phương Thức (`models.py`)](#10-mô-hình-học-máy--giải-mã-đa-phương-thức-modelspy)
11. [Huấn Luyện & Đánh Giá Leave-One-Subject-Out (`train_loso.py`)](#11-huấn-luyện--đánh-giá-leave-one-subject-out-train_losopy)
12. [Phân Tích Thống Kê, Trực Quan Hóa & Tương Phản `Task − Rest` (`analyze_results.py`)](#12-phân-tích-thống-kê-trực-quan-hóa--tương-phản-task--rest-analyze_resultspy)
13. [Hướng Dẫn Chạy Toàn Bộ Dự Án (End-to-End Execution Guide)](#13-hướng-dẫn-chạy-toàn-bộ-dự-án-end-to-end-execution-guide)

---

## 1. YÊU CẦU PHẦN CỨNG & PHẦN MỀM

### Phần cứng tối thiểu:
- **RAM:** Tối thiểu 16 GB (Khuyến nghị 32 GB trở lên vì fMRIPrep tốn nhiều RAM).
- **Dung lượng ổ cứng:** Trống tối thiểu **100 GB - 150 GB** (SSD là bắt buộc để tránh nghẽn I/O).

### Phần mềm cần cài trước:
1. **Git** (để clone mã nguồn từ GitHub).
2. **Docker Desktop**: [Tải tại đây](https://www.docker.com/products/docker-desktop/) (Nếu dùng Windows, nhớ bật tính năng WSL2).
3. **Python (≥ 3.9)** & `pip`.
4. **AWS CLI** hoặc **OpenNeuro Python CLI** (để tải dữ liệu).

---

## 2. TẢI MÃ NGUỒN TỪ GITHUB & DỮ LIỆU OPENNEURO (ds002336)

### Bước 2.1: Clone repository
```bash
git clone <URL_GITHUB_REPO_CUA_BAN> D:\eeg_fmri_fusion
cd D:\eeg_fmri_fusion
```
*(Khuyến nghị đặt dự án tại `D:\eeg_fmri_fusion` để khớp sẵn với cấu hình đường dẫn mặc định trong mã nguồn; nếu đặt ở thư mục khác, xem mục [Cấu hình đường dẫn](#8-cài-đặt-môi-trường-python--cấu-hình-đường-dẫn)).*

### Bước 2.2: Tải dữ liệu OpenNeuro (`ds002336`)
Bộ dữ liệu **XP1/XP2** chính là mã **ds002336** trên OpenNeuro. Hãy tải dữ liệu vào thư mục `data/`:

#### Cách 1: Tải bằng `openneuro-py` (Khuyên dùng - Dễ nhất)
```bash
pip install openneuro-py
openneuro-py download --dataset=ds002336 --target_dir=D:/eeg_fmri_fusion/data
```

#### Cách 2: Tải bằng AWS CLI (Tốc độ cao nhất)
```bash
pip install awscli
aws s3 sync --no-sign-request s3://openneuro.org/ds002336 D:/eeg_fmri_fusion/data
```

---

## 3. CHUẨN BỊ FILE LICENSE FREESURFER

fMRIPrep bắt buộc phải có file `license.txt` của FreeSurfer để chạy.
1. Đăng ký lấy license miễn phí tại: [FreeSurfer Registration Form](https://surfer.nmr.mgh.harvard.edu/fswiki/Register)
2. Lưu file `license.txt` nhận được qua Email vào thư mục gốc dự án: `D:\eeg_fmri_fusion\license.txt`

---

## 4. CẤU HÌNH DOCKER DESKTOP

**BẮT BUỘC** cấp đủ tài nguyên cho Docker để tránh lỗi Out of Memory (OOM):
1. Mở **Docker Desktop** -> Settings ⚙️ -> **Resources** -> **Advanced**.
2. **CPUs:** Chọn tối đa (chừa lại 2 core cho hệ điều hành).
3. **Memory (RAM):** Tối thiểu **12 GB** (nếu máy có 16GB RAM) hoặc **24 GB** (nếu có 32GB).
4. **Swap:** 4 GB - 8 GB.
5. Nhấn **Apply & restart**.

---

## 5. CHẠY fMRIPREP BẰNG DOCKER

Mở **PowerShell** với quyền Admin và chuyển đến thư mục gốc:
```powershell
cd D:\eeg_fmri_fusion
```
Chạy lệnh Docker dưới đây (Ví dụ cho `xp101`). Chú ý cờ `--fs-no-reconall` giúp giảm thời gian chạy từ ~10 tiếng xuống còn ~30–45 phút mỗi đối tượng:

```powershell
docker run --rm -it `
  -v D:\eeg_fmri_fusion\data:/data:ro `
  -v D:\eeg_fmri_fusion\data\derivatives:/out `
  -v D:\eeg_fmri_fusion\license.txt:/opt/freesurfer/license.txt:ro `
  -v D:\eeg_fmri_fusion\tmp:/tmp `
  nipreps/fmriprep:25.2.7 `
  /data /out participant `
  --participant-label xp101 `
  --task-id motorloc `
  --fs-no-reconall `
  --output-spaces MNI152NLin2009cAsym:res-2 `
  --nprocs 8 `
  --mem-mb 16000 `
  --skip_bids_validation
```

*(Lặp lại câu lệnh trên cho các subject từ `xp103` đến `xp110`. Lưu ý: **Bỏ qua `xp102`** vì đối tượng này không có dữ liệu EEG `task-motorloc`)*.

---

## 6. KIỂM TRA KẾT QUẢ ĐẦU RA (OUTPUTS)

Sau khi fMRIPrep chạy xong, kiểm tra thư mục `D:\eeg_fmri_fusion\data\derivatives\sub-xp101\func\`. Bạn phải thấy 2 tệp bắt buộc sau cho từng đối tượng (`xp101`, `xp103`–`xp110`):
1. **Ảnh BOLD đã tiền xử lý:** `sub-xp101_task-motorloc_space-MNI152NLin2009cAsym_res-2_desc-preproc_bold.nii.gz`
2. **Bảng nhiễu Confounds:** `sub-xp101_task-motorloc_desc-confounds_timeseries.tsv`

Đồng thời kiểm tra dữ liệu EEG nằm trong:
- **Raw EEG (chứa xung đồng bộ `R128` trong `.vmrk`):** `data\raw\xp1\sub-xp101\eeg\sub-xp101_task-motorloc_eeg.vmrk` (và `.vhdr`)
- **Preprocessed EEG (đã khử gradient/BCG từ OpenNeuro):** `data\raw\xp1\derivatives\sub-xp101\eeg_pp\sub-xp101_task-motorloc_eeg_pp.vhdr`

---

## 7. CẤU TRÚC THƯ MỤC DỰ ÁN

```text
D:\eeg_fmri_fusion\
├── data\                       # Nơi chứa toàn bộ dữ liệu tải về và xuất ra (không push lên GitHub)
│   ├── raw\xp1\                # Dữ liệu EEG thô (.vmrk, .vhdr) và derivatives\ (eeg_pp)
│   └── derivatives\            # Dữ liệu fMRI tiền xử lý (kết quả từ Docker fMRIPrep)
├── results\
│   ├── features\               # Vector đặc trưng trích xuất (.npz gồm X và X_raw, .csv từng người)
│   ├── evaluation\             # Kết quả LOSO-CV, thống kê bắt cặp & hiệu Task − Rest
│   │   ├── loso_metrics_by_subject.csv   # Độ đo chi tiết 27 dòng (9 subjects × 3 modes)
│   │   ├── loso_predictions.csv          # Toàn bộ 144 khối kèm nhãn thật & xác suất dự đoán
│   │   ├── loso_summary.csv              # Tóm tắt hiệu năng Mean ± SD sơ bộ
│   │   ├── loso_summary_detailed.csv     # Tóm tắt chi tiết 5 chỉ số (kèm Brier Score)
│   │   ├── statistical_tests.csv         # Kiểm định Wilcoxon & Paired t-test trên 3 cặp
│   │   ├── fmri_task_minus_rest_raw.csv  # Hiệu Task − Rest của LSS Beta chưa Z-score (4 ROI)
│   │   ├── eeg_task_minus_rest_raw.csv   # Hiệu Task − Rest log-power EEG + bất đối xứng C3−C4
│   │   └── loso_weights.npz              # Mảng trọng số qua 9 folds LOSO-CV
│   └── figures\                # Các biểu đồ 300 DPI (fig1 – fig7 và biểu đồ chẩn đoán)
├── src\                        # Mã nguồn Python toàn bộ quy trình
│   ├── preprocess_eeg.py       # Lọc băng thông 1–45 Hz, kiểm tra trở kháng, nội suy & cắt khối 20s
│   ├── features_eeg.py         # Trích xuất 32 đặc trưng log-bandpower (Mu, Beta Mean & SD) + X_raw
│   ├── preprocess_fmri.py      # Đồng bộ mốc R128 từ raw .vmrk, lọc nhiễu cử động đầu (FD)
│   ├── features_fmri.py        # Trích xuất 4 ROI AAL theo mã số nguyên, chạy LSS GLM + X_raw
│   ├── dataloader.py           # Khớp cặp khối EEG–fMRI (Inner Join), quản lý cache & sanity check
│   ├── models.py               # 3 nhánh cốt lõi (EEG-Only, fMRI-Only, Late Fusion Soft-Vote)
│   ├── train_loso.py           # Vòng lặp 9-fold LOSO-CV, lưu dự đoán & tính 7 độ đo
│   ├── analyze_results.py      # Thống kê bắt cặp, tương phản Task − Rest & xuất 7 biểu đồ 300 DPI
│   └── audit_fmri_root_cause.py# Script kiểm toán chẩn đoán độc lập (Whole-brain GLM, Hand Knob, Confounds)
├── README.md                   # Tài liệu hướng dẫn sử dụng dự án
└── license.txt                 # File bản quyền FreeSurfer (tự chuẩn bị)
```

---

## 8. CÀI ĐẶT MÔI TRƯỜNG PYTHON & CẤU HÌNH ĐƯỜNG DẪN

### 8.1. Tạo môi trường ảo và cài thư viện
Mở PowerShell (hoặc Terminal) tại thư mục gốc dự án:

```powershell
# Tạo môi trường ảo
python -m venv .venv

# Kích hoạt môi trường (trên Windows PowerShell)
.venv\Scripts\Activate.ps1

# Nâng cấp pip và cài đặt toàn bộ thư viện cần thiết
python -m pip install --upgrade pip
pip install numpy pandas scikit-learn mne nibabel nilearn scipy matplotlib seaborn
```

*(Trên Linux/macOS, kích hoạt môi trường bằng lệnh: `source .venv/bin/activate`)*.

### 8.2. Lưu ý về đường dẫn nếu không đặt repo tại `D:\eeg_fmri_fusion`
Một số tệp trong `src/` (`preprocess_eeg.py`, `features_eeg.py`, `preprocess_fmri.py`, `features_fmri.py`, `dataloader.py`, `train_loso.py`) đang khai báo hằng số đường dẫn tuyệt đối mặc định trỏ tới `D:\eeg_fmri_fusion\...` (ví dụ `DATA_DIR`, `RAW_EEG_DIR`, `FUNC_FMRI_DIR`, `OUTPUT_DIR`, `FEATURES_DIR`, `EVAL_DIR`).
* Nếu bạn đặt dự án ở ổ đĩa hoặc đường dẫn khác (hoặc chạy trên Linux/macOS), hãy cập nhật các hằng số đường dẫn ở đầu những tệp trên cho khớp với thư mục của bạn trước khi chạy.

---

## 9. GIẢI THÍCH KIẾN TRÚC TIỀN XỬ LÝ & TRÍCH XUẤT ĐẶC TRƯNG

Pipeline được tách thành 5 module độc lập trong `src/`, **toàn bộ chỉ tập trung vào tác vụ vận động tay thật (`task-motorloc`) trên 9 đối tượng hợp lệ** (`sub-xp101`, `sub-xp103`–`sub-xp110`; tự động bỏ qua `sub-xp102` vì thiếu EEG `motorloc`):

### Nhánh 1: Xử lý Tín hiệu Điện não đồ (EEG)
1. **`preprocess_eeg.py` (Làm sạch & Cắt khối):**
   - Đọc file `.vhdr` đã khử gradient/BCG (`eeg_pp`), loại bỏ kênh `ECG`, lọc băng thông `1–45 Hz`.
   - Kiểm tra trở kháng từ file `.vhdr` gốc và phát hiện kênh phẳng; nội suy Spherical Spline có kiểm soát nếu có 1–2 kênh mục tiêu hỏng.
   - Giữ nguyên tham chiếu gốc (không bật CAR) trên 8 điện cực vận động (`FC1, FC2, C1, C2, C3, C4, CP1, CP2`).
   - Trích xuất mốc Rest (`S 99`) và Task (`S 1`/`S 2`), tự động phục hồi mốc Rest khối 0 (`Task0 - 20s`) nếu bị thiếu trong bản ghi, cắt thành 16 khối 20 giây (10 cửa sổ 2s/khối) và loại bỏ cửa sổ có biên độ đỉnh-đỉnh `> 300 µV`.
2. **`features_eeg.py` (Trích xuất Vector 32 đặc trưng):**
   - Áp dụng phương pháp Welch tính Mật độ phổ công suất (PSD) trên dải **Mu (8–13 Hz)** và **Beta (13–30 Hz)**, lấy $\log_{10}$.
   - Tính Mean và Độ lệch chuẩn (SD) qua các cửa sổ sạch trong mỗi khối 20s $\rightarrow$ **Vector 32 đặc trưng**.
   - Lưu đồng thời cả `X` (đã Z-score theo từng run) lẫn **`X_raw`** (chưa Z-score) vào `results/features/{subject_id}_eeg_features.npz`.

### Nhánh 2: Xử lý Hình ảnh Cộng hưởng từ (fMRI)
3. **`preprocess_fmri.py` (Đồng bộ thời gian & Lọc nhiễu):**
   - Đọc ảnh BOLD tiền xử lý (`.nii.gz`) và bảng confounds (`.tsv`) từ fMRIPrep.
   - Đồng bộ tuyệt đối thời điểm bắt đầu (`t_fmri = 0`) theo xung phần cứng `R128` đầu tiên trong file raw EEG `.vmrk` ở tần số `5000 Hz`.
   - Tạo cột spike regressor cho các volume có rung lắc đầu `FD > 0.5 mm`, và loại bỏ khối 20s nếu `> 20%` số volume vượt ngưỡng `0.5 mm`.
4. **`features_fmri.py` (Trích xuất 4 ROI AAL & Chạy LSS GLM):**
   - Dùng Atlas AAL (`SPM12`) và `NiftiLabelsMasker(standardize="psc")` ánh xạ **chính xác theo mã số nguyên ROI** (`2001: Precentral_L`, `2002: Precentral_R`, `2401: Supp_Motor_Area_L`, `2402: Supp_Motor_Area_R`) trên `masker.labels_` (sau khi bỏ nhãn nền `0`, kèm `assert` xác minh).
   - Chạy mô hình **LSS GLM (Least-Squares Separate)** chuẩn 2 trạng thái Rest/Task (`target_block` + `other_tasks` gồm toàn bộ các khối Task khác, giữ Rest làm đường nền ngầm) cùng 6 tham số motion, các cột `cosine` high-pass và `spike`.
   - Lưu đồng thời cả `X` (đã Z-score theo run) lẫn **`X_raw`** (chưa Z-score) vào `results/features/{subject_id}_fmri_features.npz`.

### Nhánh 3: Hợp nhất Dữ liệu (Fusion)
5. **`dataloader.py` (Quản lý Cache & Khớp cặp):**
   - Tự động quét 9 đối tượng hợp lệ; nếu thiếu file `.npz`, tự động gọi 4 module trên để sinh đặc trưng.
   - Thực hiện **Inner Join** theo `block_idx` (chỉ giữ những khối 20s sạch ở cả EEG và fMRI), trả về `X_eeg (144, 32)`, `X_fmri (144, 4)`, `y (144,)`, `groups (144,)` và `block_idx (144,)`.

---

## 10. MÔ HÌNH HỌC MÁY & GIẢI MÃ ĐA PHƯƠNG THỨC (`models.py`)

File `src/models.py` định nghĩa kiến trúc cho **3 chế độ giải mã cốt lõi**:
1. **`eeg_only` (32 chiều):** Bộ phân loại `Pipeline(StandardScaler(), LogisticRegression(penalty='l2', C=1.0))` trên không gian đặc trưng EEG.
2. **`fmri_only` (4 chiều):** Bộ phân loại `Pipeline(StandardScaler(), LogisticRegression(penalty='l2', C=1.0))` trên 4 hệ số LSS $\beta$ của fMRI.
3. **`late_fusion` (`LateFusionClassifier`):** Hợp nhất cấp quyết định qua **Soft-Voting** trên không gian xác suất:
   $$P_{\text{fused}}(\text{Task}) = 0.5 \times P_{\text{eeg}}(\text{Task}) + 0.5 \times P_{\text{fmri}}(\text{Task})$$
   - **Zero Data Leakage:** `StandardScaler()` được bọc bên trong từng nhánh con nên chỉ `fit` trên tập huấn luyện của fold hiện tại.
   - **Triệt tiêu bất đối xứng chiều ($32 : 4$):** Chuẩn hóa và huấn luyện độc lập từng phương thức trước khi hòa trộn xác suất trong $[0, 1]$.

---

## 11. HUẤN LUYỆN & ĐÁNH GIÁ LEAVE-ONE-SUBJECT-OUT (`train_loso.py`)

File `src/train_loso.py` chạy kiểm định chéo **9-fold LOSO-CV** (8 người train = 128 khối, 1 người test hoàn toàn độc lập = 16 khối) để đánh giá năng lực tổng quát hóa liên cá nhân (Cross-Subject Generalization).
- Bảo tồn `block_idx` thật của từng khối thực nghiệm.
- Tính 7 chỉ số: `accuracy`, `balanced_acc`, `precision`, `recall`, `specificity`, `f1_score`, `roc_auc`.
- Lưu kết quả vào `results/evaluation/`: `loso_metrics_by_subject.csv`, `loso_predictions.csv`, `loso_summary.csv`, `loso_weights.npz`.

---

## 12. PHÂN TÍCH THỐNG KÊ, TRỰC QUAN HÓA & TƯƠNG PHẢN `Task − Rest` (`analyze_results.py`)

File `src/analyze_results.py` **chỉ đọc** kết quả từ `results/evaluation/` và `results/features/` (tuyệt đối không huấn luyện lại mô hình):
- **Phần A (Thống kê tổng hợp & Kiểm định bắt cặp):**
  - Tính Mean ± SD (`ddof=1`), Median [IQR], Min–Max cho `balanced_acc`, `accuracy`, `f1_score`, `roc_auc` và **Brier Score** (`loso_summary_detailed.csv`).
  - Ghép cặp chính xác theo `subject_id` qua `pivot`, chạy **Wilcoxon signed-rank test** và **Paired t-test** (`statistical_tests.csv`).
- **Phần B (5 biểu đồ hiệu năng 300 DPI):** `fig1_subject_comparison.png`, `fig2_performance_distribution.png`, `fig3_roc_curves.png` (ghi rõ Pooled AUC & Mean Fold AUC), `fig4_confusion_matrices.png`, `fig5_probability_dynamics.png`.
- **Phần C (Phân tích tương phản `Task − Rest` chưa Z-score từ `X_raw`):**
  - **fMRI:** Xuất `fmri_task_minus_rest_raw.csv` và `fig6_fmri_task_minus_rest.png` (`Precentral_L` và `Supp_Motor_Area_L` đều dương ở **9/9 đối tượng**).
  - **EEG:** Xuất `eeg_task_minus_rest_raw.csv` (kèm Median, IQR và hiệu bất đối xứng bán cầu `C3 − C4`, `C1 − C2`) và `fig7_eeg_task_minus_rest.png`.

### Kết quả chuẩn hiện hành (9-Fold LOSO-CV, $N = 144$ khối):
| Chế độ | Balanced Accuracy | ROC-AUC | Brier Score |
| :--- | :---: | :---: | :---: |
| **`eeg_only`** | `77.1% ± 14.7%` | `0.806 ± 0.169` | `0.184 ± 0.120` |
| **`fmri_only`** | **`96.5% ± 4.5%`** | **`0.984 ± 0.031`** | **`0.032 ± 0.033`** |
| **`late_fusion`** | **`94.4% ± 9.6%`** | **`0.984 ± 0.037`** | **`0.066 ± 0.041`** |

---

## 13. HƯỚNG DẪN CHẠY TOÀN BỘ DỰ ÁN (END-TO-END EXECUTION GUIDE)

Sau khi đã tải dữ liệu OpenNeuro, chạy xong fMRIPrep (Mục 5) và kích hoạt môi trường ảo `.venv` (Mục 8), mở PowerShell tại thư mục gốc `D:\eeg_fmri_fusion\` và chạy lần lượt các lệnh sau:

```powershell
# 1. Kích hoạt môi trường ảo
.venv\Scripts\Activate.ps1

# 2. (Khuyến nghị) Thiết lập PYTHONPATH trỏ tới thư mục src
$env:PYTHONPATH = "D:\eeg_fmri_fusion\src"

# 3. Trích xuất đặc trưng EEG cho cả 9 đối tượng (hoặc để dataloader tự gọi)
#    Chạy riêng lẻ từng bước nếu muốn quan sát log chi tiết từng nhánh:
python src/features_fmri.py

# 4. Khớp cặp khối EEG-fMRI & tự động sinh các đặc trưng còn thiếu (nếu chưa có)
python src/dataloader.py

# 5. Kiểm thử đơn vị kiến trúc mô hình & LateFusionClassifier
python src/models.py

# 6. Huấn luyện & Đánh giá 9-fold LOSO-CV (xuất số liệu vào results/evaluation/)
python src/train_loso.py

# 7. Phân tích thống kê, tương phản Task - Rest & xuất 7 biểu đồ 300 DPI vào results/figures/
python src/analyze_results.py
```

*(Tùy chọn kiểm toán sâu nhánh fMRI)*:
```powershell
# Chạy kiểm toán Whole-Brain GLM, Hand Knob MNI [-38, -22, 56], tương quan Confounds & đối soát marker
python src/audit_fmri_root_cause.py
```

Sau khi chạy xong bước 7, bạn có thể kiểm tra kết quả tại:
- **`results/features/`**: Các tệp `.npz` (chứa `X`, `X_raw`, `y`, `block_idx`) và `.csv` đặc trưng của 9 đối tượng.
- **`results/evaluation/`**: Toàn bộ bảng tổng hợp hiệu năng, kiểm định thống kê và bảng `Task − Rest` chưa Z-score.
- **`results/figures/`**: 7 biểu đồ học thuật 300 DPI (`fig1`–`fig7`) sẵn sàng sử dụng cho báo cáo hoặc bài báo khoa học.
