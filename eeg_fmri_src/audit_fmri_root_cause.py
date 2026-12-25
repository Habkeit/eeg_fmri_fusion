import os
import sys
import glob
import inspect
import warnings
import numpy as np
import pandas as pd
import nibabel as nib
from scipy.stats import pearsonr
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from nilearn import datasets, plotting, image
from nilearn.maskers import NiftiLabelsMasker, NiftiSpheresMasker
from nilearn.glm.first_level import FirstLevelModel, make_first_level_design_matrix
from nilearn.reporting import get_clusters_table

if sys.platform.startswith('win'):
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:
        pass

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess_fmri import find_fmri_files, process_subject_fmri, FUNC_FMRI_DIR, RAW_EEG_DIR
from features_fmri import load_aal_roi_masker, extract_roi_timeseries, run_single_block_glm, TARGET_ROIS
from models import get_base_classifier

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIGURES_DIR = os.path.join(BASE_DIR, "results", "figures")
WHOLEBRAIN_FIG = os.path.join(FIGURES_DIR, "audit_wholebrain_task_gt_rest.png")
RAW_BIDS_DIR = os.path.join(BASE_DIR, "data", "raw", "xp1")


def run_lss_glm_1d(signal_1d, valid_blocks, confounds_df, confound_cols, tr):
    """Chay LSS GLM cho chuoi 1D (shape (n_vols,)) hoac 2D (shape (n_vols, k))."""
    sig = signal_1d[:, None] if signal_1d.ndim == 1 else signal_1d
    n_vols = sig.shape[0]
    frame_times = np.arange(n_vols) * tr
    conf_mat = confounds_df[confound_cols].values if confound_cols else None

    betas = []
    labels = []
    for i, block in enumerate(valid_blocks):
        events_list = [{
            'trial_type': 'target_block',
            'onset': block['start_sec'],
            'duration': block['duration_sec'],
        }]
        for j, ob in enumerate(valid_blocks):
            if j != i and ob['label'] == 1:
                events_list.append({
                    'trial_type': 'other_tasks',
                    'onset': ob['start_sec'],
                    'duration': ob['duration_sec'],
                })
        events = pd.DataFrame(events_list)
        dm = make_first_level_design_matrix(
            frame_times=frame_times,
            events=events,
            hrf_model='spm',
            add_regs=conf_mat,
            add_reg_names=confound_cols if confound_cols else None,
            drift_model=None if any(c.startswith('cosine') for c in confound_cols) else 'cosine',
            high_pass=0.01,
        )
        w, _, _, _ = np.linalg.lstsq(dm.values, sig, rcond=None)
        col_idx = list(dm.columns).index('target_block')
        betas.append(w[col_idx, :])
        labels.append(block['label'])
    return np.array(betas), np.array(labels)


def part1_whole_brain_glm(prep_by_sub):
    print("\n" + "=" * 90)
    print("PHAN 1: WHOLE-BRAIN GLM (Task > Rest) TREN sub-xp101, sub-xp104, sub-xp107, sub-xp108")
    print("=" * 90)

    target_subs = ['sub-xp101', 'sub-xp104', 'sub-xp107', 'sub-xp108']
    z_maps = {}

    fig, axes = plt.subplots(4, 1, figsize=(12, 13))
    for ax, sid in zip(axes, target_subs):
        res = prep_by_sub[sid]
        tr = res['tr']
        task_blocks = [b for b in res['valid_blocks'] if b['label'] == 1]
        events_df = pd.DataFrame({
            'trial_type': ['Task'] * len(task_blocks),
            'onset': [b['start_sec'] for b in task_blocks],
            'duration': [b['duration_sec'] for b in task_blocks],
        })

        model = FirstLevelModel(
            t_r=tr,
            hrf_model='spm',
            drift_model='cosine',
            high_pass=0.01,
            smoothing_fwhm=6.0,
            standardize=True,
            noise_model='ar1',
            verbose=0,
        )
        model = model.fit(res['bold_path'], events=events_df, confounds=res['confounds_df'][res['motion_cols']])
        z_map = model.compute_contrast('Task', output_type='z_score')
        z_maps[sid] = z_map

        data_z = z_map.get_fdata()
        print(f"\n[{sid}] TR = {tr:.2f}s | z-map range: [{np.min(data_z):.2f}, {np.max(data_z):.2f}]")

        # Top-5 duong
        try:
            tbl_pos = get_clusters_table(z_map, stat_threshold=2.0, cluster_threshold=5, two_sided=False)
            print(f"  -> Top-5 Peak MNI Duong (Task > Rest):")
            if len(tbl_pos) > 0:
                print(tbl_pos[['Cluster ID', 'X', 'Y', 'Z', 'Peak Stat', 'Cluster Size (mm3)']].head(5).to_string(index=False))
            else:
                print("     (Khong co cluster duong > 2.0)")
        except Exception as e:
            print(f"  -> Loi cluster pos: {e}")

        # Top-5 am (compute -Task)
        z_neg_map = image.math_img("-img", img=z_map)
        try:
            tbl_neg = get_clusters_table(z_neg_map, stat_threshold=2.0, cluster_threshold=5, two_sided=False)
            print(f"  -> Top-5 Peak MNI Am (Rest > Task, z_neg):")
            if len(tbl_neg) > 0:
                tbl_neg_disp = tbl_neg[['Cluster ID', 'X', 'Y', 'Z', 'Peak Stat', 'Cluster Size (mm3)']].head(5).copy()
                tbl_neg_disp['Peak Stat'] = -tbl_neg_disp['Peak Stat']
                print(tbl_neg_disp.to_string(index=False))
            else:
                print("     (Khong co cluster am < -2.0)")
        except Exception as e:
            print(f"  -> Loi cluster neg: {e}")

        plotting.plot_glass_brain(
            z_map,
            display_mode='lzr',
            threshold=3.0,
            colorbar=True,
            plot_abs=False,
            title=f"{sid}: Whole-Brain Task > Rest (z > 3.0)",
            axes=ax,
        )

    os.makedirs(FIGURES_DIR, exist_ok=True)
    plt.savefig(WHOLEBRAIN_FIG, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"\n-> Da luu hinh Glass Brain 4 nguoi tai: {WHOLEBRAIN_FIG}")
    return z_maps


def part2_aal_audit_and_hand_knob(prep_by_sub, z_maps):
    print("\n" + "=" * 90)
    print("PHAN 2: KIEM TRA LOI TRICH ROI AAL & THU NGHIEM CAU LEFT M1 HAND KNOB ([-38, -22, 56], r=8mm)")
    print("=" * 90)

    print("\n(a) Doan code dang map nhan Precentral_L trong src/features_fmri.py:")
    print(inspect.getsource(load_aal_roi_masker))
    print(inspect.getsource(extract_roi_timeseries))

    aal = datasets.fetch_atlas_aal(version='SPM12', verbose=0)
    labels = aal['labels']
    indices_raw = aal['indices']
    aal_img = nib.load(aal['maps'])
    aal_data = aal_img.get_fdata()
    unique_vals = np.unique(aal_data).astype(int)

    print(f"\n(b) Kiem tra ma voxel so nguyen thuc te trong atlas.maps (tong {len(unique_vals)} gia tri duy nhat, 0=background):")
    print(f"    10 gia tri dau tien trong atlas.maps: {unique_vals[:10]}")
    print(f"    10 gia tri dau tien trong aal['indices']: {indices_raw[:10]}")
    for roi in TARGET_ROIS:
        pos = labels.index(roi)
        code_idx = pos + 1
        actual_aal_code = indices_raw[pos]
        n_vox_native = int(np.sum(aal_data == int(actual_aal_code)))
        print(f"    - {roi:<20} | list_pos={pos} | code_dung_index+1={code_idx} | ma_AAL_thuc_te={actual_aal_code} | n_vox_native={n_vox_native}")

    # Kiem tra xem NiftiLabelsMasker map cot nhu the nao!
    ref_bold = prep_by_sub['sub-xp101']['bold_path']
    masker_test = NiftiLabelsMasker(labels_img=aal['maps'], resampling_target="data", verbose=0)
    _ = masker_test.fit_transform(ref_bold)
    print(f"    -> NiftiLabelsMasker.labels_ (10 gia tri dau): {masker_test.labels_[:10]}")
    # Kiem tra xem code hien tai chon selected_indices = [i - 1 for i in target_indices] dang lay dung ROI nao!
    for roi in TARGET_ROIS:
        pos = labels.index(roi)
        idx_code = pos + 1
        col_picked = idx_code - 1  # tức pos
        actual_label_at_col = masker_test.labels_[col_picked]
        # Tim ten ROI ung voi actual_label_at_col
        actual_name = labels[indices_raw.index(str(int(actual_label_at_col)))] if str(int(actual_label_at_col)) in indices_raw else "UNKNOWN"
        print(f"    - Code hien tai cho {roi:<20} -> chon cot {col_picked} -> NiftiLabelsMasker label={actual_label_at_col} (Ten thuc te: {actual_name})")

    # (c) So voxel sau resample ve khong gian anh BOLD & (d) mean z-map ben trong 4 mask AAL
    resampled_aal = image.resample_to_img(aal_img, nib.load(ref_bold), interpolation='nearest')
    res_data = resampled_aal.get_fdata()
    print("\n(c & d) So voxel sau resample ve BOLD (res-2) & Mean z-score (Task > Rest) trong 4 mask AAL:")
    for roi in TARGET_ROIS:
        pos = labels.index(roi)
        actual_code = int(indices_raw[pos])
        roi_mask = (res_data == actual_code)
        n_vox = int(np.sum(roi_mask))
        z_means = {}
        for sid, z_map in z_maps.items():
            zm = z_map.get_fdata()
            z_means[sid] = float(np.mean(zm[roi_mask]))
        z_str = " | ".join([f"{k}: {v:+.3f}" for k, v in z_means.items()])
        print(f"    - {roi:<20} (code={actual_code}, n_vox={n_vox:4d}): {z_str}")

    # Thu nghiem Left M1 Hand Knob Sphere [-38, -22, 56], r=8mm
    print("\n--- THU NGHIEM CAU LEFT M1 HAND KNOB MNI [-38, -22, 56], radius = 8 mm ---")
    sphere_masker = NiftiSpheresMasker(
        seeds=[(-38, -22, 56)],
        radius=8.0,
        standardize="psc",
        allow_overlap=True,
        verbose=0,
    )
    aal_maps, target_indices = load_aal_roi_masker()

    aal_feats, hk_feats, y_list, subs = [], [], [], []
    rows_diff = []

    for sid, res in sorted(prep_by_sub.items()):
        tr = res['tr']
        blocks = res['valid_blocks']
        conf_cols = res['motion_cols'] + res['cosine_cols'] + res.get('spike_cols', [])

        # AAL Precentral_L (1D)
        aal_sig = extract_roi_timeseries(res['bold_path'], aal_maps, target_indices)
        m1_aal_sig = aal_sig[:, 0]
        b_aal, labels_arr = run_lss_glm_1d(m1_aal_sig, blocks, res['confounds_df'], conf_cols, tr)

        # Hand Knob Sphere (1D)
        hk_sig = sphere_masker.fit_transform(res['bold_path']).ravel()
        b_hk, _ = run_lss_glm_1d(hk_sig, blocks, res['confounds_df'], conf_cols, tr)

        d_aal = float(b_aal[labels_arr == 1].mean() - b_aal[labels_arr == 0].mean())
        d_hk = float(b_hk[labels_arr == 1].mean() - b_hk[labels_arr == 0].mean())

        # Mean z-score inside Hand Knob for 4 target subs
        z_hk_val = np.nan
        if sid in z_maps:
            # Extract z inside sphere
            zm_masker = NiftiSpheresMasker(seeds=[(-38, -22, 56)], radius=8.0, standardize=False, allow_overlap=True, verbose=0)
            z_hk_val = float(np.asarray(zm_masker.fit_transform(z_maps[sid])).ravel()[0])

        rows_diff.append({
            'subject_id': sid,
            'AAL_Precentral_L': d_aal,
            'HandKnob_Sphere_8mm': d_hk,
            'Zmap_in_Sphere': z_hk_val,
        })

        aal_feats.append(StandardScaler().fit_transform(b_aal))
        hk_feats.append(StandardScaler().fit_transform(b_hk))
        y_list.append(labels_arr)
        subs.append(sid)

    df_cmp = pd.DataFrame(rows_diff)
    print(df_cmp.round(4).to_string(index=False))
    print(f"So nguoi duong: AAL Precentral_L = {(df_cmp['AAL_Precentral_L'] > 0).sum()}/9 | HandKnob Sphere = {(df_cmp['HandKnob_Sphere_8mm'] > 0).sum()}/9")
    print(f"Median:         AAL Precentral_L = {df_cmp['AAL_Precentral_L'].median():+.4f} | HandKnob Sphere = {df_cmp['HandKnob_Sphere_8mm'].median():+.4f}")

    # 9-fold LOSO-CV 1 feature (AAL Precentral_L vs Hand Knob Sphere)
    X_aal_all = np.vstack(aal_feats)
    X_hk_all = np.vstack(hk_feats)
    y_all = np.concatenate(y_list)
    groups = np.concatenate([np.full(len(y_list[i]), subs[i]) for i in range(len(subs))])

    loso_rows = []
    for sid in subs:
        tr_m, te_m = (groups != sid), (groups == sid)
        c1 = get_base_classifier(use_scaler=True).fit(X_aal_all[tr_m], y_all[tr_m])
        c2 = get_base_classifier(use_scaler=True).fit(X_hk_all[tr_m], y_all[tr_m])
        loso_rows.append({
            'subject_id': sid,
            'AAL_M1_Acc': balanced_accuracy_score(y_all[te_m], c1.predict(X_aal_all[te_m])),
            'AAL_M1_AUC': roc_auc_score(y_all[te_m], c1.predict_proba(X_aal_all[te_m])[:, 1]),
            'HK_M1_Acc': balanced_accuracy_score(y_all[te_m], c2.predict(X_hk_all[te_m])),
            'HK_M1_AUC': roc_auc_score(y_all[te_m], c2.predict_proba(X_hk_all[te_m])[:, 1]),
        })
    df_loso = pd.DataFrame(loso_rows)
    print("\n9-FOLD LOSO-CV (Chi dung 1 dac trung: AAL Precentral_L vs Hand Knob Sphere):")
    print(df_loso.round(4).to_string(index=False))
    print(f"Mean +/- SD: AAL_M1_Acc = {df_loso['AAL_M1_Acc'].mean():.4f} +/- {df_loso['AAL_M1_Acc'].std(ddof=1):.4f} | AUC = {df_loso['AAL_M1_AUC'].mean():.4f} +/- {df_loso['AAL_M1_AUC'].std(ddof=1):.4f}")
    print(f"Mean +/- SD: HK_M1_Acc  = {df_loso['HK_M1_Acc'].mean():.4f} +/- {df_loso['HK_M1_Acc'].std(ddof=1):.4f} | AUC = {df_loso['HK_M1_AUC'].mean():.4f} +/- {df_loso['HK_M1_AUC'].std(ddof=1):.4f}")


def part3_confounds_audit(prep_by_sub):
    print("\n" + "=" * 90)
    print("PHAN 3: KIEM TRA DANH SACH COT CONFOUNDS, TUONG QUAN VOI TASK & SO SANH 3 CAU HINH GLM")
    print("=" * 90)

    aal_maps, target_indices = load_aal_roi_masker()
    for sid in ['sub-xp101', 'sub-xp104', 'sub-xp107']:
        res = prep_by_sub[sid]
        tr = res['tr']
        blocks = res['valid_blocks']
        conf_df = res['confounds_df']
        motion = res['motion_cols']
        cosine = res['cosine_cols']
        spike = res.get('spike_cols', [])
        all_confs = motion + cosine + spike

        print(f"\n[{sid}] Danh sach confounds:")
        print(f"  - motion ({len(motion)}): {motion}")
        print(f"  - cosine ({len(cosine)}): {cosine}")
        print(f"  - spike  ({len(spike)}): {spike}")

        # Tao regressor Task (convolved HRF)
        n_vols = len(conf_df)
        frame_times = np.arange(n_vols) * tr
        task_blocks = [b for b in blocks if b['label'] == 1]
        events_task = pd.DataFrame({
            'trial_type': ['Task'] * len(task_blocks),
            'onset': [b['start_sec'] for b in task_blocks],
            'duration': [b['duration_sec'] for b in task_blocks],
        })
        dm_task = make_first_level_design_matrix(
            frame_times=frame_times, events=events_task, hrf_model='spm', drift_model=None
        )
        task_reg = dm_task['Task'].values

        corr_rows = []
        for col in all_confs:
            r_val, p_val = pearsonr(task_reg, conf_df[col].values)
            corr_rows.append({'confound': col, 'pearson_r': r_val, 'abs_r': abs(r_val), 'p_val': p_val})
        df_corr = pd.DataFrame(corr_rows).sort_values('abs_r', ascending=False)
        print(f"  -> Top confounds tuong quan cao nhat voi regressor Task:")
        print(df_corr[['confound', 'pearson_r', 'p_val']].head(6).round(4).to_string(index=False))

        # So sanh Precentral_L (Task - Rest) qua 3 cau hinh GLM
        roi_sig = extract_roi_timeseries(res['bold_path'], aal_maps, target_indices)[:, 0]
        b_i, lbl = run_lss_glm_1d(roi_sig, blocks, conf_df, cosine, tr)
        b_ii, _ = run_lss_glm_1d(roi_sig, blocks, conf_df, cosine + motion, tr)
        b_iii, _ = run_lss_glm_1d(roi_sig, blocks, conf_df, all_confs, tr)

        d_i = float(b_i[lbl == 1].mean() - b_i[lbl == 0].mean())
        d_ii = float(b_ii[lbl == 1].mean() - b_ii[lbl == 0].mean())
        d_iii = float(b_iii[lbl == 1].mean() - b_iii[lbl == 0].mean())
        print(f"  -> Precentral_L (Task - Rest) LSS:")
        print(f"     (i)   Chi cosine ({len(cosine)} cols)     : {d_i:+.4f}")
        print(f"     (ii)  Cosine + 6 motion          : {d_ii:+.4f}")
        print(f"     (iii) Day du (+ spike {len(spike)} cols) : {d_iii:+.4f}")


def part4_events_and_markers_audit():
    print("\n" + "=" * 90)
    print("PHAN 4: DOI SOAT CHI TIET NHAN KHOI S 1 / S 99 VA FILE events.tsv (sub-xp101, sub-xp107)")
    print("=" * 90)

    for sid in ['sub-xp101', 'sub-xp107']:
        print(f"\n--- [{sid}] ---")
        # 1. Tim file *_events.tsv trong data/raw/xp1
        ev_files = glob.glob(os.path.join(RAW_BIDS_DIR, sid, "**", "*motorloc*events.tsv"), recursive=True)
        if ev_files:
            for ef in ev_files:
                print(f"  -> Tim thay events.tsv: {ef}")
                print(pd.read_csv(ef, sep='\t').to_string(index=False))
        else:
            print(f"  -> Khong co file *motorloc*events.tsv nao trong {os.path.join(RAW_BIDS_DIR, sid)}")

        # 2. Doc toan bo S 1, S 99 va R128 dau tien tu raw .vmrk
        vmrk_path = os.path.join(RAW_EEG_DIR, sid, "eeg", f"{sid}_task-motorloc_eeg.vmrk")
        r128_first = None
        raw_markers = []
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
                if 'R128' in m_desc and r128_first is None:
                    r128_first = m_pos
                elif m_desc in ['S 99', 'S  1', 'S 1', 'S  2', 'S 2']:
                    raw_markers.append({'desc': m_desc, 'sample_5000Hz': m_pos})

        print(f"  -> Raw .vmrk: {vmrk_path}")
        print(f"  -> First R128 sample = {r128_first} ({r128_first/5000.0:.4f}s)")
        print(f"  -> Tong so marker goc doc duoc: {len(raw_markers)} (S 99: {sum(1 for m in raw_markers if '99' in m['desc'])}, S 1/2: {sum(1 for m in raw_markers if '99' not in m['desc'])})")

        # Reconstruct block 0 theo logic code hien tai
        blocks_display = []
        if raw_markers and '99' not in raw_markers[0]['desc']:
            inferred_sample = raw_markers[0]['sample_5000Hz'] - int(round(20 * 5000.0))
            blocks_display.append({
                'block_idx': 0,
                'source': 'S 99 (INFERRED = Task0 - 20s)',
                'label': 'Rest (0)',
                'sample_5000Hz': inferred_sample,
                't_fmri_sec': (inferred_sample - r128_first) / 5000.0,
            })
            offset = 1
        else:
            offset = 0

        for i, m in enumerate(raw_markers):
            lbl = 'Rest (0)' if '99' in m['desc'] else 'Task (1)'
            blocks_display.append({
                'block_idx': i + offset,
                'source': f"{m['desc']} (RAW)",
                'label': lbl,
                'sample_5000Hz': m['sample_5000Hz'],
                't_fmri_sec': (m['sample_5000Hz'] - r128_first) / 5000.0,
            })

        print(pd.DataFrame(blocks_display).to_string(index=False))


def main():
    print("=== BAT DAU KIEM TOAN GOC RE NHANH fMRI (READ-ONLY) ===")
    files = sorted(find_fmri_files(FUNC_FMRI_DIR))
    prep_by_sub = {}
    for f in files:
        sid = os.path.basename(f).split('_')[0]
        if sid == 'sub-xp102':
            continue
        res = process_subject_fmri(f)
        if res:
            prep_by_sub[sid] = res

    z_maps = part1_whole_brain_glm(prep_by_sub)
    part2_aal_audit_and_hand_knob(prep_by_sub, z_maps)
    part3_confounds_audit(prep_by_sub)
    part4_events_and_markers_audit()
    print("\n=== HOAN TAT KIEM TOAN GOC RE NHANH fMRI ===")


if __name__ == "__main__":
    main()
