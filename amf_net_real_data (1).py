# AMF-Net: real-data experiments (BreakHis, HAM10000, BraTS-MGMT, LIDC-IDRI)
#
# Pipeline: one bag per patient / lesion -> frozen ImageNet CNN features -> feature selection on
# training patients only -> AMF-Net, MIL and classical baselines, ablations and ensemble.
# Splits are by patient or lesion, never by image.
#
# Notes:
# * This is a PyTorch implementation written from the paper's equations and algorithms.
# * The selector "hfs_lite" is an approximation of the non-private UDP-HFS, not the UDP-HFS code.
#   Private runs (epsilon = 10, 5, 2) are not included.
#
# Use (Kaggle, GPU): add one dataset as Input, run this file in one cell, then call main_run(...)
# with DATASET = 'breakhis', 'ham10000', 'brats_mgmt' or 'lidc'. See README.md.

# %% imports and configuration
import os, re, sys, json, time, math, random, warnings
from collections import Counter
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import f_classif, mutual_info_classif
from sklearn.metrics import (f1_score, accuracy_score, balanced_accuracy_score,
                             roc_auc_score, average_precision_score)
from scipy.stats import wilcoxon

warnings.filterwarnings('ignore')

CFG = dict(
    DATASET='breakhis',          # 'breakhis' | 'ham10000' | 'brats_mgmt' | 'lidc' | 'generic' (e.g. LIDC-IDRI) | 'inspect'
    LIDC_CROP=96,                # lidc: crop size (pixels) around each marked nodule
    BRATS_SLICES=8,              # brats_mgmt: slices per MRI sequence (evenly spaced in the central 60% of the series)
    GENERIC=dict(                # DATASET='generic': any folder of images whose path (or a csv) gives patient and label
        glob_ext=('.png', '.jpg', '.jpeg'),
        patient_regex=None,      # regex applied to the RELATIVE path; group 1 = patient id, e.g. r'(LIDC-IDRI-\d{4})'
        label_regex=None,        # regex on the relative path; group 1 = class, e.g. r'/(benign|malignant)/'
        modality_regex=None,     # optional; group 1 = modality name (otherwise single modality)
        label_csv=None, csv_patient_col=None, csv_label_col=None,   # alternative: label per patient from a csv
        subdir='',               # optional sub-folder of INPUT_ROOT
        min_bag=2,
    ),
    BREAKHIS_TASK='binary',      # 'binary' (benign/malignant) or 'subtype8'
    INPUT_ROOT='/kaggle/input',
    WORK_DIR='/kaggle/working',
    SELFTEST=False,              # True = smoke test on random data (no images needed). Never report these numbers.
    WEIGHTS_PATH=None,           # optional path to resnet18-f37072fd.pth; otherwise searched under INPUT_ROOT
    K=5,                         # CV folds
    REPEATS=None,                # None -> 1 for ham10000, 3 otherwise
    N_SELECT=32,                 # selected features per image
    MAIN_SELECTOR='hfs_lite',    # 'hfs_lite' | 'anova' | 'all512' | 'random'
    COMPARE_SELECTORS=('anova', 'hfs_lite', 'all512', 'random'),
    MAX_IMG=24,                  # images per bag (random subset if a patient has more)
    EVAL_REPS=5,                 # random image subsets averaged at test time
    EPOCHS=30, MIN_STEPS=1000, MAX_EPOCHS=500,   # epochs = max(EPOCHS, MIN_STEPS / steps-per-epoch), capped
    BATCH=32, LR=2e-3, LR_END=2e-4, WD=1e-4,
    SMOOTH=0.1, DROPOUT=0.2, H=64, A=32,
    ENSEMBLE=5,
    RUN_ABLATIONS=None,          # None -> True for breakhis, False for ham10000
    RUN_BASELINES=True,
    SEED=0,
    BACKBONE='resnet18',         # frozen ImageNet CNN: resnet18 (512-d, paper default) | resnet50 (2048) | convnext_tiny (768) |
                                 # efficientnet_b0 (1280) | densenet121 (1024) | swin_t (768) | vit_b_16 (768)
    FAIR_BASELINES=True,         # also train the MIL baselines with the SAME loss as AMF-Net (class-balanced + label smoothing)
    EXTRACT_ONLY=False,          # True = only extract and cache the image features, then stop
    MAX_NEW_SPLITS=None,         # e.g. 1 = run only the next unfinished split, then stop (run the cell again to continue)
    FAST_HAM=True,               # lighter HAM10000 profile (3-model ensemble, 2 selectors, <=40 epochs)
    RUN_NAME='v3',               # suffix of the output files, so that a new run never overwrites an old one
)

DEV = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MAGS = [40, 100, 200, 400]
BRATS_SEQS = ['FLAIR', 'T1w', 'T1wCE', 'T2w']   # modality code of BraTS-MGMT (RSNA-MICCAI layout)
print('device:', DEV, '| torch', torch.__version__)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# %% dataset loaders: each returns items (path, patient, label, modality), classes, M
BH_PAT = re.compile(r'SOB_([BM])_([A-Z]+)-(\d+)-(\d+)([A-Za-z]*)-(\d+)-(\d+)\.png$', re.I)


def load_breakhis(root, task):
    rows = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            m = BH_PAT.match(f)
            if not m:
                continue
            tum, sub, yr, num, suf, mag, seq = m.groups()
            mag = int(mag)
            if mag not in MAGS:
                continue
            rows.append(dict(path=os.path.join(dp, f), year=yr, num=num, suf=suf, tum=tum.upper(),
                             sub=sub.upper(), modality=MAGS.index(mag)))
    if not rows:
        raise RuntimeError('No BreakHis images with original file names (SOB_B_TA-14-4659-40-001.png) found under '
                           + root + '. Patient ids are needed for a patient-level split; pick a Kaggle version '
                           'that keeps the original names.')
    df = pd.DataFrame(rows)
    df['label'] = df['tum'] if task == 'binary' else df['sub']
    df['patient'] = df['year'] + '-' + df['num']
    # if grouping by biopsy number merges patients with different labels, fall back to the full slide id
    if (df.groupby('patient')['label'].nunique() > 1).any():
        print('WARNING: biopsy number merges different labels, using full slide id as patient id')
        df['patient'] = df['year'] + '-' + df['num'] + df['suf']
    n_pat = df['patient'].nunique()
    print(f'BreakHis: {len(df)} images, {n_pat} patient groups (the dataset page states 82 patients; fewer groups is '
          f'expected because slides are grouped by biopsy number, which is conservative and cannot leak)')
    classes = sorted(df['label'].unique())
    return df[['path', 'patient', 'label', 'modality']].reset_index(drop=True), classes, len(MAGS)


def _read_table(path):
    """Read csv / tab-separated / semicolon files, with or without extension; clean quoted column names."""
    import io
    raw = open(path, 'rb').read()
    if raw[:4] == b'PK\x03\x04' or path.lower().endswith(('.xlsx', '.xls')):
        return pd.read_excel(path)
    txt = raw.decode('utf-8-sig', errors='replace')
    best = None
    for sep in (',', '\t', ';', '|'):
        try:
            df = pd.read_csv(io.StringIO(txt), sep=sep, engine='python')
        except Exception:
            continue
        df.columns = [str(c).strip().strip('"\'').strip().lower() for c in df.columns]
        if best is None or df.shape[1] > best.shape[1]:
            best = df
    return best


def load_ham10000(root):
    """Metadata may be HAM10000_metadata.csv, or a file without extension (tab-separated Dataverse export)."""
    meta, md, tried = None, None, []
    for dp, _, fs in os.walk(root):
        for f in sorted(fs):
            fl = f.lower()
            if fl.startswith('isic2018_task3') or fl.endswith(('.jpg', '.jpeg', '.png', '.dcm', '.pth')):
                continue
            p = os.path.join(dp, f)
            if os.path.getsize(p) > 50e6:
                continue
            try:
                df = _read_table(p)
            except Exception:
                continue
            if df is not None and {'lesion_id', 'image_id', 'dx'}.issubset(df.columns):
                meta, md = p, df
                break
            tried.append(p)
        if meta:
            break
    if meta is None:
        msg = ['HAM10000 metadata (columns lesion_id, image_id, dx) not found under ' + root]
        for p in tried[:6]:
            try:
                msg.append('--- first 250 characters of ' + p + ':\n' + open(p, 'rb').read(250).decode('utf-8', 'replace'))
            except Exception:
                pass
        if not tried:
            msg.append('No candidate files at all: is the dataset still added under Input? (the session may have restarted)')
        raise RuntimeError('\n'.join(msg))
    print('HAM10000 metadata:', meta)
    paths = {}
    for dp, _, fs in sorted(os.walk(root)):
        for f in sorted(fs):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')) and 'segmentation' not in f.lower():
                paths.setdefault(os.path.splitext(f)[0], os.path.join(dp, f))
    md['path'] = md['image_id'].astype(str).str.strip().map(paths)
    miss = int(md['path'].isna().sum())
    md = md.dropna(subset=['path'])
    print(f'HAM10000: {len(md)} images ({miss} listed in metadata but not found), {md["lesion_id"].nunique()} lesions')
    items = pd.DataFrame(dict(path=md['path'], patient=md['lesion_id'].astype(str).str.strip(),
                              label=md['dx'].astype(str).str.strip(), modality=0))
    return items.reset_index(drop=True), sorted(items['label'].unique()), 1


def read_image(path):
    """Any image as 8-bit RGB PIL image. DICOM (.dcm) and .npy are windowed to the 1st-99th percentile."""
    from PIL import Image
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.dcm', '.npy'):
        if ext == '.dcm':
            import pydicom
            ds = pydicom.dcmread(path)
            a = ds.pixel_array.astype(np.float32)
            a = a * float(getattr(ds, 'RescaleSlope', 1) or 1) + float(getattr(ds, 'RescaleIntercept', 0) or 0)
        else:
            a = np.load(path).astype(np.float32)
        a = np.squeeze(a)
        lo, hi = np.percentile(a, 1), np.percentile(a, 99)
        a = np.clip((a - lo) / (hi - lo + 1e-6), 0, 1) if hi > lo else np.zeros_like(a)
        if a.ndim == 2:
            a = np.stack([a] * 3, -1)
        return Image.fromarray((a[..., :3] * 255).astype(np.uint8))
    return Image.open(path).convert('RGB')


def _num(f):
    m = re.findall(r'\d+', f)
    return int(m[-1]) if m else 0


def _num_first(f):
    m = re.findall(r'\d+', f)
    return int(m[0]) if m else 0


def load_brats_mgmt(root, n_slices=8):
    """BraTS-MGMT, RSNA-MICCAI Kaggle layout: train/<case id>/<FLAIR|T1w|T1wCE|T2w>/Image-*.dcm and train_labels.csv
    (BraTS21ID, MGMT_value). Bag = case; modality = MRI sequence; n_slices images per sequence, evenly spaced
    in the central 60% of the slice range (not tumour-guided)."""
    lab, id_col = None, None
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith('.csv') and 'test' not in os.path.relpath(dp, root).lower() and 'test' not in f.lower():
                try:
                    t = pd.read_csv(os.path.join(dp, f))
                except Exception:
                    continue
                cols = {c.lower(): c for c in t.columns}
                ic = cols.get('brats21id') or cols.get('patientid') or cols.get('patient_id')
                if 'mgmt_value' in cols and ic:
                    lab, id_col, mcol = t, ic, cols['mgmt_value']
    if lab is None:
        raise RuntimeError('No labels csv with columns (BraTS21ID or PatientId, MGMT_value) found under ' + root +
                           ". Run DATASET='inspect' and send me the printed tree.")
    lab_map = {int(r[0]): int(r[1]) for r in zip(lab[id_col], lab[mcol])}
    series = {}
    for dp, _, fs in os.walk(root):
        seq = os.path.basename(dp)
        case = os.path.basename(os.path.dirname(dp))
        if seq not in BRATS_SEQS or not case.isdigit() or '/test/' in dp.replace(os.sep, '/'):
            continue
        imgs = sorted([f for f in fs if f.lower().endswith(('.dcm', '.png', '.jpg', '.jpeg'))], key=_num_first)
        if imgs and int(case) in lab_map:
            series[(int(case), seq)] = [os.path.join(dp, f) for f in imgs]
    if not series:
        raise RuntimeError('No <case>/<FLAIR|T1w|T1wCE|T2w>/*.dcm folders with a label found under ' + root)
    rows = []
    for (case, seq), files in series.items():
        n = len(files)
        a, b = int(0.2 * n), max(int(0.2 * n) + 1, int(0.8 * n))
        idx = np.unique(np.linspace(a, b - 1, min(n_slices, b - a)).round().astype(int))
        for i in idx:
            rows.append(dict(path=files[i], patient='%05d' % case, label='MGMT%d' % lab_map[case],
                             modality=BRATS_SEQS.index(seq)))
    df = pd.DataFrame(rows)
    npat = df['patient'].nunique()
    print(f'BraTS-MGMT: {npat} labelled cases, {len(df)} images ({n_slices} slices x up to 4 sequences); '
          f'cases per class: {df.groupby("label")["patient"].nunique().to_dict()}')
    return df, sorted(df['label'].unique()), len(BRATS_SEQS)


def _ln(tag):
    return tag.split('}')[-1]


def _parse_lidc_xml(path):
    """Nodules (with a malignancy rating) of one LIDC-IDRI annotation xml:
    list of dict(reader, mal, rois=[(sop_uid, x, y, z)])."""
    import xml.etree.ElementTree as ET
    out = []
    root = ET.parse(path).getroot()
    rid = 0
    for sess in root.iter():
        if _ln(sess.tag) != 'readingSession':
            continue
        rid += 1
        for nod in sess:
            if _ln(nod.tag) != 'unblindedReadNodule':
                continue
            mal, rois = None, []
            for el in nod:
                t = _ln(el.tag)
                if t == 'characteristics':
                    for c in el:
                        if _ln(c.tag) == 'malignancy' and (c.text or '').strip().isdigit():
                            mal = int(c.text.strip())
                elif t == 'roi':
                    sop, z, xs, ys = None, None, [], []
                    for c in el:
                        ct = _ln(c.tag)
                        if ct == 'imageSOP_UID':
                            sop = (c.text or '').strip()
                        elif ct == 'imageZposition':
                            try:
                                z = float(c.text)
                            except Exception:
                                z = None
                        elif ct == 'edgeMap':
                            for p in c:
                                if _ln(p.tag) == 'xCoord':
                                    xs.append(float(p.text))
                                elif _ln(p.tag) == 'yCoord':
                                    ys.append(float(p.text))
                    if sop and xs and z is not None:
                        rois.append((sop, float(np.mean(xs)), float(np.mean(ys)), z))
            if mal is not None and rois:
                out.append(dict(reader=rid, mal=mal, rois=rois))
    return out


def load_lidc(root, work_dir, crop=96, max_clusters=4, slices_per_nodule=8, hi=3.5, lo=2.5):
    """LIDC-IDRI (raw DICOM CT + the original annotation xml files, e.g. Kaggle 'washingtongold/lidcidri30').
    Label (radiologist-rated, NOT pathology): every nodule that at least one radiologist rated gets the mean malignancy
    rating (1-5) of the readers whose marks lie within ~10 px / 5 mm of each other; a patient is 'malignant' if its
    highest-rated nodule has mean >= hi (3.5), 'benign' if <= lo (2.5); patients in between are excluded.
    Bag = patient; instances = 96x96 crops around the marked nodules (<= max_clusters nodules, <= slices_per_nodule
    slices each); lung window [-1000, 400] HU; modality code: none (CT only)."""
    import pydicom
    from PIL import Image
    xmls = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith('.xml') and 'LIDC-IDRI-' in dp:
                xmls.append(os.path.join(dp, f))
    if not xmls:
        raise RuntimeError('no LIDC-IDRI annotation xml files found under ' + root)
    per_pat = {}
    for xp in sorted(xmls):
        ms = re.findall(r'LIDC-IDRI-(\d{4})(?![\d-])', xp)     # the range folder 'LIDC-IDRI-0001-0200' is skipped
        m = ms[-1] if ms else None
        try:
            nods = _parse_lidc_xml(xp)
        except Exception:
            continue
        if m and nods:
            per_pat.setdefault(m, []).append((xp, nods))
    print(f'LIDC-IDRI: {len(xmls)} xml files, {len(per_pat)} patients with at least one rated nodule')
    rows, kept, excl = [], Counter(), 0
    outdir = os.path.join(work_dir, 'lidc_crops')
    for pid, lst in sorted(per_pat.items()):
        # cluster the readers' nodules (union-find on x/y/z proximity)
        allnods = []
        for xp, nods in lst:
            for n in nods:
                c = np.mean([[r[1], r[2], r[3]] for r in n['rois']], 0)
                allnods.append(dict(n, xp=xp, c=c))
        par = list(range(len(allnods)))

        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]; i = par[i]
            return i
        for i in range(len(allnods)):
            for j in range(i + 1, len(allnods)):
                a, b = allnods[i], allnods[j]
                if a['xp'] == b['xp'] and a['reader'] != b['reader'] \
                        and np.hypot(*(a['c'][:2] - b['c'][:2])) <= 10 and abs(a['c'][2] - b['c'][2]) <= 5:
                    par[find(i)] = find(j)
        groups = {}
        for i, n in enumerate(allnods):
            groups.setdefault(find(i), []).append(n)
        scored = [(float(np.mean([n['mal'] for n in g])), g) for g in groups.values()]
        score = max(s for s, _ in scored)
        if score >= hi:
            lab = 'malignant'
        elif score <= lo:
            lab = 'benign'
        else:
            excl += 1
            continue
        # instances: slices of the (up to max_clusters) nodules marked on most slices
        def nslices(g):
            return len({r[0] for n in g for r in n['rois']})
        sel = sorted(scored, key=lambda t: -nslices(t[1]))[:max_clusters]
        sop_cache = {}
        n_img = 0
        for ci, (_, g) in enumerate(sel):
            bysop = {}
            for n in g:
                for sop, x, y, z in n['rois']:
                    bysop.setdefault(sop, []).append((x, y, z, n['xp']))
            items_ = sorted(bysop.items(), key=lambda kv: np.mean([v[2] for v in kv[1]]))
            if len(items_) > slices_per_nodule:
                idx = np.unique(np.linspace(0, len(items_) - 1, slices_per_nodule).round().astype(int))
                items_ = [items_[i] for i in idx]
            for sop, v in items_:
                xp = v[0][3]
                d = os.path.dirname(xp)
                if d not in sop_cache:
                    mp = {}
                    for f in os.listdir(d):
                        if f.lower().endswith('.dcm'):
                            try:
                                h = pydicom.dcmread(os.path.join(d, f), stop_before_pixels=True,
                                                    specific_tags=['SOPInstanceUID'])
                                mp[str(h.SOPInstanceUID)] = os.path.join(d, f)
                            except Exception:
                                pass
                    sop_cache[d] = mp
                f = sop_cache[d].get(sop)
                if not f:
                    continue
                outp = os.path.join(outdir, pid, f'n{ci}_{sop[-12:]}.png')
                if not os.path.exists(outp):
                    ds_ = pydicom.dcmread(f)
                    a = ds_.pixel_array.astype(np.float32)
                    a = a * float(getattr(ds_, 'RescaleSlope', 1) or 1) + float(getattr(ds_, 'RescaleIntercept', 0) or 0)
                    a = np.clip((a - (-1000.0)) / 1400.0, 0, 1)
                    cx, cy = int(round(np.mean([t[0] for t in v]))), int(round(np.mean([t[1] for t in v])))
                    h = crop // 2
                    a = np.pad(a, h, mode='constant')
                    cc = a[cy:cy + crop, cx:cx + crop]      # padded by h, so this is centred on (cx, cy)
                    os.makedirs(os.path.dirname(outp), exist_ok=True)
                    Image.fromarray((cc * 255).astype(np.uint8)).save(outp)
                rows.append(dict(path=outp, patient=pid, label=lab, modality=0))
                n_img += 1
        if n_img:
            kept[lab] += 1
    df = pd.DataFrame(rows)
    pc = df.groupby('patient')['label'].first()
    print(f'LIDC-IDRI: {len(pc)} patients used, {len(df)} nodule crops; patients per class: {dict(pc.value_counts())}; '
          f'excluded as indeterminate (highest nodule mean in ({lo}, {hi})): {excl}')
    return df, sorted(df['label'].unique()), 1


def inspect_input(root, n_show=8):
    """Print what is under root, so that a new Kaggle dataset can be mapped to (patient, label, modality)."""
    ext_count, ex = Counter(), {}
    for dp, ds_, fs in os.walk(root):
        for f in fs:
            e = os.path.splitext(f)[1].lower()
            ext_count[e] += 1
            ex.setdefault(e, [])
            if len(ex[e]) < n_show:
                ex[e].append(os.path.relpath(os.path.join(dp, f), root))
    print('file types:', dict(ext_count))
    for e, lst in ex.items():
        print(f'  examples of {e or "(no ext)"}:')
        for p in lst:
            print('     ', p)
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith('.csv'):
                try:
                    h = pd.read_csv(os.path.join(dp, f), nrows=3)
                    print('csv', os.path.relpath(os.path.join(dp, f), root), 'columns:', list(h.columns))
                    print(h.to_string(index=False))
                except Exception:
                    pass
    print('top-level entries:', sorted(os.listdir(root))[:30])


def load_generic(root, g):
    root = os.path.join(root, g.get('subdir') or '')
    rows = []
    for dp, _, fs in os.walk(root):
        for f in fs:
            if f.lower().endswith(tuple(g['glob_ext'])):
                rows.append(os.path.join(dp, f))
    if not rows:
        raise RuntimeError('no images with extensions %s under %s' % (g['glob_ext'], root))
    df = pd.DataFrame(dict(path=rows))
    rel = df['path'].map(lambda p: '/' + os.path.relpath(p, root).replace(os.sep, '/'))

    def grab(rx):
        r = re.compile(rx)
        return rel.map(lambda s: (r.search(s).group(1) if r.search(s) else None))

    if not g.get('patient_regex'):
        raise RuntimeError("GENERIC['patient_regex'] is needed (group 1 = patient id); run DATASET='inspect' first")
    df['patient'] = grab(g['patient_regex'])
    if g.get('label_regex'):
        df['label'] = grab(g['label_regex'])
    elif g.get('label_csv'):
        lab = pd.read_csv(g['label_csv'])
        mp = dict(zip(lab[g['csv_patient_col']].astype(str), lab[g['csv_label_col']].astype(str)))
        df['label'] = df['patient'].map(mp)
    else:
        raise RuntimeError("GENERIC needs label_regex or label_csv")
    if g.get('modality_regex'):
        mods = grab(g['modality_regex'])
        names = sorted(set(mods.dropna()))
        df['modality'] = mods.map({n: i for i, n in enumerate(names)})
        M = len(names)
    else:
        df['modality'] = 0
        M = 1
    n0 = len(df)
    df = df.dropna().copy()
    df['modality'] = df['modality'].astype(int)
    bad = df.groupby('patient')['label'].nunique()
    bad = bad[bad > 1].index
    if len(bad):
        print(f'WARNING: {len(bad)} patients have several labels; their images are dropped')
        df = df[~df['patient'].isin(bad)]
    cnt = df.groupby('patient').size()
    df = df[df['patient'].isin(cnt[cnt >= g.get('min_bag', 2)].index)]
    print(f'generic: {len(df)} of {n0} images kept, {df["patient"].nunique()} patients; patients per class: '
          f'{df.groupby("label")["patient"].nunique().to_dict()}')
    return df[['path', 'patient', 'label', 'modality']].reset_index(drop=True), sorted(df['label'].unique()), M


def make_selftest_items():
    rng = np.random.RandomState(0)
    rows = []
    for p in range(60):
        lab = 'B' if p % 3 else 'M'
        for _ in range(rng.randint(6, 40)):
            rows.append(dict(path=f'fake_{p}_{len(rows)}.png', patient=f'p{p}', label=lab, modality=rng.randint(4)))
    return pd.DataFrame(rows), ['B', 'M'], 4


# %% ResNet-18 feature extraction (cached)
def load_resnet18(models, search_roots, weights_path=None):
    """ResNet-18 (ImageNet) without needing internet: use a local .pth file if there is one, else try to download.
    Local file: upload resnet18-f37072fd.pth as a Kaggle Dataset / add a Kaggle Model, or set CFG['WEIGHTS_PATH']."""
    cands = [weights_path] if weights_path else []
    if not cands:
        for root in search_roots:
            for dp, _, fs in os.walk(root):
                for f in fs:
                    if f.lower().startswith('resnet18') and f.lower().endswith(('.pth', '.pt')):
                        cands.append(os.path.join(dp, f))
    for p in cands:
        net = models.resnet18(weights=None)
        sd = torch.load(p, map_location='cpu')
        if isinstance(sd, dict) and 'state_dict' in sd:
            sd = sd['state_dict']
        sd = {k.replace('module.', '', 1): v for k, v in sd.items()}
        missing, unexpected = net.load_state_dict(sd, strict=False)
        if [k for k in missing if not k.startswith('fc.')]:
            print('  skipped (not a torchvision ResNet-18 file):', p)
            continue
        print('ResNet-18 weights loaded from', p)
        return net
    try:
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        print('ResNet-18 weights downloaded')
        return net
    except Exception as e:
        raise RuntimeError(
            'Could not get ResNet-18 ImageNet weights (no internet and no local file found). Fix: download '
            'https://download.pytorch.org/models/resnet18-f37072fd.pth on your own computer, upload it to Kaggle as a '
            'Dataset (or add a Kaggle Model "resnet18"), add it as Input to this notebook and run again. '
            'Original error: ' + str(e))


def make_backbone(models, name, search_roots, weights_path=None):
    """Frozen ImageNet backbone returning a pooled feature vector (head removed)."""
    if name == 'resnet18':
        net = load_resnet18(models, search_roots, weights_path)
        net.fc = nn.Identity()
        return net
    if not hasattr(models, name):
        raise ValueError('unknown BACKBONE ' + name)
    net = getattr(models, name)(weights='DEFAULT')       # torchvision downloads the ImageNet weights
    print('backbone', name, 'ImageNet weights downloaded')
    if name.startswith('resnet') or name.startswith('resnext') or name.startswith('regnet'):
        net.fc = nn.Identity()
    elif name.startswith('convnext'):
        net.classifier[2] = nn.Identity()
    elif name.startswith(('efficientnet', 'densenet', 'mobilenet')):
        net.classifier = nn.Identity()
    elif name.startswith('swin'):
        net.head = nn.Identity()
    elif name.startswith('vit'):
        net.heads = nn.Identity()
    else:
        raise ValueError('do not know how to remove the head of ' + name)
    return net


def extract_features(paths, cache_file, search_roots=('/kaggle/input',), weights_path=None, backbone='resnet18'):
    paths = list(paths)
    if os.path.exists(cache_file):
        z = np.load(cache_file, allow_pickle=True)
        if list(z['paths']) == paths:
            print('loaded cached features', cache_file)
            return z['X']
    import torchvision
    from torchvision import transforms, models
    from PIL import Image
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    net = make_backbone(models, backbone, search_roots, weights_path)
    net.eval().to(DEV)
    tf = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(),
                             transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    class DS(torch.utils.data.Dataset):
        def __len__(self): return len(paths)
        def __getitem__(self, i): return tf(read_image(paths[i]))

    dl = torch.utils.data.DataLoader(DS(), batch_size=64, num_workers=2)
    out = []
    t0 = time.time()
    with torch.no_grad():
        for i, xb in enumerate(dl):
            xb = xb.to(DEV)
            with torch.autocast(device_type=DEV.type, enabled=(DEV.type == 'cuda')):
                fb = net(xb)
            out.append(fb.float().cpu().numpy())
            if i % 20 == 0:
                print(f'  features {min((i + 1) * 64, len(paths))}/{len(paths)}  {time.time() - t0:.0f}s')
    X = np.concatenate(out).astype(np.float32)
    np.savez(cache_file, X=X, paths=np.array(paths, dtype=object))
    return X


# %% feature selection (training images only; each image inherits the patient label)
def mrmr_shortlist(Z, y, k, rng):
    n = len(y)
    sub = rng.choice(n, min(n, 3000), replace=False)
    mi = mutual_info_classif(Z[sub], y[sub], random_state=0)
    mi = mi / (mi.max() + 1e-12)
    corr = np.nan_to_num(np.abs(np.corrcoef(Z[sub].T)))
    sel = [int(np.argmax(mi))]
    redsum = corr[sel[0]].copy()
    for _ in range(k - 1):
        score = mi - redsum / len(sel)
        score[sel] = -np.inf
        j = int(np.argmax(score))
        sel.append(j)
        redsum += corr[j]
    return np.array(sel)


def fit_enet(Zs, ys):
    try:
        clf = LogisticRegression(penalty='elasticnet', solver='saga', l1_ratio=0.5, C=0.05, max_iter=200)
        clf.fit(Zs, ys)
    except (TypeError, ValueError):
        clf = LogisticRegression(solver='saga', l1_ratio=0.5, C=0.05, max_iter=200)
        clf.fit(Zs, ys)
    return clf


def select_features(method, Z, y_img, g_img, n_sel, rng, B=20):
    d = Z.shape[1]
    if method == 'all512':
        return np.arange(d)
    if method == 'random':
        return np.sort(rng.choice(d, n_sel, replace=False))
    if method == 'anova':
        f, _ = f_classif(Z, y_img)
        f = np.nan_to_num(f)
        return np.sort(np.argsort(-f)[:n_sel])
    if method == 'hfs_lite':
        short = mrmr_shortlist(Z, y_img, 128, rng)
        pats = np.unique(g_img)
        by_pat = {p: np.where(g_img == p)[0] for p in pats}
        freq = np.zeros(len(short)); mag = np.zeros(len(short))
        for _ in range(B):
            bp = rng.choice(pats, len(pats), replace=True)
            idx = np.concatenate([by_pat[p] for p in bp])
            if len(idx) > 4000:
                idx = rng.choice(idx, 4000, replace=False)
            if len(np.unique(y_img[idx])) < 2:
                continue
            clf = fit_enet(Z[idx][:, short], y_img[idx])
            c = np.abs(clf.coef_).sum(0)
            freq += (c > 1e-8); mag += c
        order = np.lexsort((-mag, -freq))
        return np.sort(short[order[:n_sel]])
    raise ValueError(method)


# %% model (Eq. 1-8 of the paper)
class MILNet(nn.Module):
    def __init__(s, din, C, pools=('att', 'mean', 'max', 'skip'), gated=True, head='mlp', drop=0.2, H=64, A=32):
        super().__init__()
        s.pools, s.gated = pools, gated
        s.enc = nn.Linear(din, H)                                   # Eq. 2
        if 'att' in pools:
            s.V = nn.Linear(H, A)
            s.U = nn.Linear(H, A) if gated else None
            s.w = nn.Linear(A, 1, bias=False)                       # Eq. 3
        fd = H * sum(p in pools for p in ('att', 'mean', 'max')) + (din if 'skip' in pools else 0)   # Eq. 6
        s.drop = nn.Dropout(drop)
        s.head = nn.Sequential(nn.Linear(fd, 64), nn.ReLU(), nn.Linear(64, C)) if head == 'mlp' else nn.Linear(fd, C)

    def forward(s, X, M):
        m3 = M[..., None]
        n = M.sum(1, keepdim=True)
        Hh = F.relu(s.enc(X)) * m3
        parts, a = [], None
        if 'att' in s.pools:
            t = torch.tanh(s.V(Hh))
            sc = t * torch.sigmoid(s.U(Hh)) if s.gated else t
            e = s.w(sc).squeeze(-1).masked_fill(M == 0, -1e9)
            a = torch.softmax(e, 1)                                  # Eq. 4
            parts.append((a[..., None] * Hh).sum(1))                 # Eq. 5
        if 'mean' in s.pools:
            parts.append(Hh.sum(1) / n)
        if 'max' in s.pools:
            parts.append(Hh.masked_fill(m3 == 0, -1e9).max(1).values)
        if 'skip' in s.pools:
            parts.append((X * m3).sum(1) / n)
        f = s.drop(torch.cat(parts, 1))
        return s.head(f), a                                          # Eq. 7


FULL = dict(pools=('att', 'mean', 'max', 'skip'), gated=True, head='mlp', drop=0.2, balanced=True, smooth=0.1,
            zero_mod=False)
MODELS = {
    'AMF-Net': FULL,
    'Gated-Attn-MIL': dict(pools=('att',), gated=True, head='linear', drop=0.0, balanced=False, smooth=0.0, zero_mod=False),
    'Attention-MIL': dict(pools=('att',), gated=False, head='linear', drop=0.0, balanced=False, smooth=0.0, zero_mod=False),
    'MIL-Mean': dict(pools=('mean',), gated=False, head='linear', drop=0.0, balanced=False, smooth=0.0, zero_mod=False),
    'MIL-Max': dict(pools=('max',), gated=False, head='linear', drop=0.0, balanced=False, smooth=0.0, zero_mod=False),
}
ABLATIONS = {
    'AMF w/o fusion': dict(FULL, pools=('att',)),
    'AMF w/o gating': dict(FULL, gated=False),
    'AMF w/o skip': dict(FULL, pools=('att', 'mean', 'max')),
    'AMF w/o MLP head': dict(FULL, head='linear'),
    'AMF w/o balanced loss': dict(FULL, balanced=False),
    'AMF w/o dropout': dict(FULL, drop=0.0),
    'AMF w/o modality code': dict(FULL, zero_mod=True),
}


def loss_fn(logits, y, w, smooth, C):                                # Eq. 8
    logp = F.log_softmax(logits, 1)
    t = torch.full_like(logp, smooth / C)
    t.scatter_(1, y[:, None], 1 - smooth + smooth / C)
    per = -(t * logp).sum(1)
    if w is not None:
        per = per * w[y]
    return per.mean()


# %% bag construction (Algorithm 2)
class Data:
    """Holds per-split standardised selected features and bag indices."""

    def __init__(s, Zs, mod, bag_idx, M_dim, max_img):
        s.Zs, s.mod, s.bag_idx, s.M_dim, s.max_img = Zs, mod, bag_idx, M_dim, max_img
        s.nf = Zs.shape[1]

    def build(s, pats, rng, drop_mod=None, zero_mod=False):
        B, D = len(pats), s.nf + s.M_dim
        X = np.zeros((B, s.max_img, D), np.float32)
        M = np.zeros((B, s.max_img), np.float32)
        idxs = []
        for b, p in enumerate(pats):
            ii = s.bag_idx[p]
            if drop_mod is not None:
                ii = ii[s.mod[ii] != drop_mod]
            if len(ii) > s.max_img:
                ii = rng.choice(ii, s.max_img, replace=False)
            n = len(ii)
            X[b, :n, :s.nf] = s.Zs[ii]
            if s.M_dim and not zero_mod:
                X[b, np.arange(n), s.nf + s.mod[ii]] = 1.0
            M[b, :n] = 1.0
            idxs.append(ii)
        return X, M, idxs


def tt(a, dtype=torch.float32):
    return torch.tensor(a, dtype=dtype, device=DEV)


# %% training and prediction (Algorithm 6, 7)
def train_model(spec, data, tr_p, tr_y, va_p, va_y, C, seed, cfg):
    seed_all(seed)
    rng = np.random.RandomState(seed)
    din = data.nf + data.M_dim
    net = MILNet(din, C, spec['pools'], spec['gated'], spec['head'], spec['drop'], cfg['H'], cfg['A']).to(DEV)
    opt = torch.optim.Adam(net.parameters(), lr=cfg['LR'], weight_decay=cfg['WD'])
    w = None
    if spec['balanced']:
        cnt = np.bincount(tr_y, minlength=C).astype(np.float64)
        w = 1.0 / np.sqrt(np.maximum(cnt, 1))
        w = tt(w / w.mean())
    Xv, Mv, _ = data.build(va_p, np.random.RandomState(123), zero_mod=spec['zero_mod'])
    Xv, Mv = tt(Xv), tt(Mv)
    best_key, best_state = (-1.0, -1e9), None
    ytr = tt(tr_y, torch.long)
    yva = tt(va_y, torch.long)
    # step-based schedule: small cohorts get more epochs so that every model sees >= MIN_STEPS updates
    spe = max(1, math.ceil(len(tr_p) / cfg['BATCH']))
    E = int(min(cfg['MAX_EPOCHS'], max(cfg['EPOCHS'], math.ceil(cfg['MIN_STEPS'] / spe))))
    for ep in range(E):
        lr = cfg['LR_END'] + 0.5 * (cfg['LR'] - cfg['LR_END']) * (1 + math.cos(math.pi * ep / max(E - 1, 1)))
        for g in opt.param_groups:
            g['lr'] = lr
        X, M, _ = data.build(tr_p, rng, zero_mod=spec['zero_mod'])
        X, M = tt(X), tt(M)
        net.train()
        perm = rng.permutation(len(tr_p))
        for i in range(0, len(perm), cfg['BATCH']):
            b = perm[i:i + cfg['BATCH']]
            if len(b) < 2:
                continue
            bt = torch.tensor(b, device=DEV)
            logits, _ = net(X[bt], M[bt])
            loss = loss_fn(logits, ytr[bt], w, spec['smooth'], C)
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            lv = net(Xv, Mv)[0]
            vloss = float(F.cross_entropy(lv, yva))
            pv = lv.argmax(1).cpu().numpy()
        f1 = f1_score(va_y, pv, average='macro')
        key = (round(f1, 6), -vloss)          # best validation macro-F1, ties broken by lower validation loss
        if key > best_key:
            best_key = key
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
    net.load_state_dict(best_state)
    net.eval()
    return net


def predict(net, spec, data, pats, seed, reps, drop_mod=None, want_attention=False):
    rng = np.random.RandomState(1000 + seed)
    probs, att, idx0 = 0, None, None
    for r in range(reps):
        X, M, idxs = data.build(pats, rng, drop_mod=drop_mod, zero_mod=spec['zero_mod'])
        with torch.no_grad():
            lg, a = net(tt(X), tt(M))
        probs = probs + torch.softmax(lg, 1).cpu().numpy()
        if r == 0 and want_attention and a is not None:
            att, idx0 = a.cpu().numpy(), idxs
    probs = probs / reps
    return (probs, att, idx0) if want_attention else probs


# %% metrics
def ece_score(y, P, bins=15):
    conf, pred = P.max(1), P.argmax(1)
    acc = (pred == y).astype(float)
    e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(acc[m].mean() - conf[m].mean())
    return float(e)


def all_metrics(y, P, C):
    yh = P.argmax(1)
    out = dict(macro_f1=f1_score(y, yh, average='macro', labels=list(range(C))),
               acc=accuracy_score(y, yh), bal_acc=balanced_accuracy_score(y, yh), ece=ece_score(y, P))
    try:
        out['auc'] = roc_auc_score(y, P[:, 1]) if C == 2 else roc_auc_score(y, P, multi_class='ovr', average='macro',
                                                                          labels=list(range(C)))
    except Exception:
        out['auc'] = float('nan')
    try:
        oh = np.eye(C)[y]
        out['ap'] = average_precision_score(oh, P, average='macro')
    except Exception:
        out['ap'] = float('nan')
    return {k: float(v) for k, v in out.items()}


def align(proba, classes, C):
    full = np.zeros((proba.shape[0], C))
    for j, c in enumerate(classes):
        full[:, int(c)] = proba[:, j]
    return full


def bag_feats(X, M, nf, kind):
    Fz = X[:, :, :nf]
    m = M[..., None]
    n = M.sum(1)[:, None]
    mean = (Fz * m).sum(1) / n
    if kind == 'mean':
        return mean
    mx = np.where(m > 0, Fz, -1e9).max(1)
    sd = np.sqrt((((Fz - mean[:, None, :]) ** 2) * m).sum(1) / n)
    return np.concatenate([mean, mx, sd], 1)


# %% one cross-validation split
def run_split(split_id, tr_p, va_p, te_p, pat_label, img_pat, img_lab, X512, mod, bag_idx_all, C, M_dim, cfg, log):
    rng = np.random.RandomState(cfg['SEED'] * 1000 + split_id)
    tr_set = set(tr_p)
    tr_img = np.array([i for i, p in enumerate(img_pat) if p in tr_set])
    mu = X512[tr_img].mean(0)
    sd = X512[tr_img].std(0) + 1e-6
    Z = ((X512 - mu) / sd).astype(np.float32)
    tr_y = np.array([pat_label[p] for p in tr_p]); va_y = np.array([pat_label[p] for p in va_p])
    te_y = np.array([pat_label[p] for p in te_p])
    res, sel_log = {}, {}

    def selected(method):
        t0 = time.time()
        idx = select_features(method, Z[tr_img], img_lab[tr_img], img_pat[tr_img], cfg['N_SELECT'],
                              np.random.RandomState(rng.randint(1 << 30)))
        log(f'    selector {method}: {len(idx)} features ({time.time() - t0:.0f}s)')
        return idx

    sel_cache = {}
    for m in set([cfg['MAIN_SELECTOR']] + list(cfg['COMPARE_SELECTORS'])):
        sel_cache[m] = selected(m)
        sel_log[m] = sel_cache[m].tolist() if m != 'all512' else 'all'

    def mkdata(sel):
        return Data(Z[:, sel], mod, bag_idx_all, M_dim, cfg['MAX_IMG'])

    main = mkdata(sel_cache[cfg['MAIN_SELECTOR']])

    def run_nn(name, spec, data, seed=0):
        t0 = time.time()
        net = train_model(spec, data, tr_p, tr_y, va_p, va_y, C, seed, cfg)
        P = predict(net, spec, data, te_p, seed, cfg['EVAL_REPS'])
        res[name] = all_metrics(te_y, P, C)
        log(f'    {name:28s} F1={res[name]["macro_f1"]:.3f} acc={res[name]["acc"]:.3f} ({time.time() - t0:.0f}s)')
        return net, P

    # neural models on the main selector
    nets, amf_probs = {}, []
    for name, spec in MODELS.items():
        if name == 'AMF-Net':
            for s in range(cfg['ENSEMBLE']):
                net, P = run_nn('AMF-Net' if s == 0 else f'_amf_seed{s}', spec, main, seed=s)
                amf_probs.append(P)
                if s == 0:
                    nets['AMF-Net'] = net
            if len(amf_probs) > 1:
                ens_name = 'AMF-Net ensemble (%d)' % cfg['ENSEMBLE']
                res[ens_name] = all_metrics(te_y, np.mean(amf_probs, 0), C)
                log('    ensemble F1=%.3f' % res[ens_name]['macro_f1'])
            for k in [k for k in res if k.startswith('_amf_seed')]:
                res.pop(k)
        elif cfg['RUN_BASELINES']:
            run_nn(name, spec, main)
            if cfg['FAIR_BASELINES']:
                run_nn(name + ' + AMF loss', dict(spec, balanced=True, smooth=0.1), main)
    # majority-class reference (always predicts the most frequent training class)
    maj = np.zeros((len(te_p), C)); maj[:, int(np.bincount(tr_y, minlength=C).argmax())] = 1.0
    res['Majority class'] = all_metrics(te_y, maj, C)
    # classical baselines
    if cfg['RUN_BASELINES']:
        Xtr, Mtr, _ = main.build(tr_p, np.random.RandomState(7))
        Xte, Mte, idx_te = main.build(te_p, np.random.RandomState(8))
        nf = main.nf
        for nm, kind, cw in (('LR on bag-mean', 'mean', None), ('LR on bag-stats', 'stats', None),
                             ('LR on bag-mean (balanced)', 'mean', 'balanced')):
            sc = StandardScaler().fit(bag_feats(Xtr, Mtr, nf, kind))
            clf = LogisticRegression(max_iter=3000, class_weight=cw).fit(sc.transform(bag_feats(Xtr, Mtr, nf, kind)), tr_y)
            P = align(clf.predict_proba(sc.transform(bag_feats(Xte, Mte, nf, kind))), clf.classes_, C)
            res[nm] = all_metrics(te_y, P, C)
        for nm, cw in (('Instance-average LR', None), ('Instance-average LR (balanced)', 'balanced')):
            ii_tr = np.concatenate([bag_idx_all[p] for p in tr_p])
            yy = np.concatenate([[pat_label[p]] * len(bag_idx_all[p]) for p in tr_p])
            clf = LogisticRegression(max_iter=1000, class_weight=cw).fit(main.Zs[ii_tr], yy)
            P = np.stack([align(clf.predict_proba(main.Zs[ii]), clf.classes_, C).mean(0) for ii in idx_te])
            res[nm] = all_metrics(te_y, P, C)
        log('    classical baselines done')
    # ablations
    if cfg['RUN_ABLATIONS']:
        for name, spec in ABLATIONS.items():
            if name == 'AMF w/o modality code' and M_dim == 0:
                continue
            run_nn(name, spec, main)
    # selector comparison (AMF-Net only)
    for m in cfg['COMPARE_SELECTORS']:
        if m == cfg['MAIN_SELECTOR']:
            res[f'AMF-Net | feats={m}'] = res['AMF-Net']
        else:
            run_nn(f'AMF-Net | feats={m}', FULL, mkdata(sel_cache[m]))
    # missing modality (AMF-Net, main selector)
    miss = None
    if M_dim > 0:
        drops = []
        for m in range(M_dim):
            keep = [p for p in te_p if (mod[bag_idx_all[p]] == m).any() and (mod[bag_idx_all[p]] != m).any()]
            if len(keep) < 3:
                continue
            ky = np.array([pat_label[p] for p in keep])
            f_full = f1_score(ky, predict(nets['AMF-Net'], FULL, main, keep, 0, cfg['EVAL_REPS']).argmax(1), average='macro')
            f_drop = f1_score(ky, predict(nets['AMF-Net'], FULL, main, keep, 0, cfg['EVAL_REPS'], drop_mod=m).argmax(1), average='macro')
            drops.append(f_full - f_drop)
        miss = float(np.mean(drops)) if drops else None
    # attention examples (first split only)
    att_rows = []
    if split_id == 0:
        P, att, idxs = predict(nets['AMF-Net'], FULL, main, te_p, 0, 1, want_attention=True)
        for b in range(min(12, len(te_p))):
            n = len(idxs[b])
            top = np.argsort(-att[b, :n])[:3]
            att_rows.append(dict(patient=te_p[b], true=int(te_y[b]), pred=int(P[b].argmax()),
                                 top3_images=';'.join(str(idxs[b][t]) for t in top),
                                 top3_weights=';'.join(f'{att[b, t]:.3f}' for t in top), n_images=n))
    return res, sel_log, miss, att_rows


def write_outputs(cfg, tag, ds, classes, pats, items, all_res, sel_all, miss_all, att_all, verbose=True):
    methods = list(all_res[0].keys())
    ref = np.array([r['AMF-Net']['macro_f1'] for r in all_res])
    rows = []
    for m in methods:
        vals = {k: np.array([r[m][k] for r in all_res]) for k in ('macro_f1', 'acc', 'bal_acc', 'auc', 'ap', 'ece')}
        d = np.array([r[m]['macro_f1'] for r in all_res]) - ref
        p = float(wilcoxon(d).pvalue) if m != 'AMF-Net' and np.any(d != 0) else float('nan')
        row = dict(method=m, n_splits=len(all_res))
        for k, v in vals.items():
            row[k + '_mean'] = float(np.nanmean(v)); row[k + '_std'] = float(np.nanstd(v))
        row['wilcoxon_p_vs_AMF-Net_macroF1'] = p
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(cfg['WORK_DIR'], f'summary_{tag}.csv'), index=False)
    t10 = ['LR on bag-stats', 'MIL-Mean', 'Gated-Attn-MIL', 'AMF-Net', 'AMF-Net ensemble (%d)' % cfg['ENSEMBLE']]
    t10df = summ[summ['method'].isin(t10)][['method', 'macro_f1_mean', 'macro_f1_std']]
    t10df.to_csv(os.path.join(cfg['WORK_DIR'], f'table10_{tag}.csv'), index=False)
    if att_all:
        pd.DataFrame(att_all).to_csv(os.path.join(cfg['WORK_DIR'], f'attention_examples_{tag}.csv'), index=False)
    miss_vals = [m for m in miss_all if m is not None]
    out = dict(config={k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()},
               dataset=ds, classes=classes, n_patients=int(len(pats)), n_images=int(len(items)),
               missing_modality_f1_drop_mean=(float(np.mean(miss_vals)) if miss_vals else None),
               per_split=all_res, selected_features=sel_all, torch=torch.__version__)
    with open(os.path.join(cfg['WORK_DIR'], f'results_{tag}.json'), 'w') as fh:
        json.dump(out, fh)
    if not verbose:
        return summ
    pd.set_option('display.width', 200)
    print('\n=== SUMMARY (mean over splits) ===')
    print(summ[['method', 'macro_f1_mean', 'macro_f1_std', 'acc_mean', 'bal_acc_mean', 'auc_mean', 'ap_mean',
                'ece_mean', 'wilcoxon_p_vs_AMF-Net_macroF1']].round(3).to_string(index=False))
    if miss_vals:
        print('missing-modality macro-F1 drop (AMF-Net):', round(float(np.mean(miss_vals)), 3))
    print('\nFiles written to', cfg['WORK_DIR'], ': results / summary / table10 / attention_examples / log (tag=' + tag + ')')
    return summ


# %% main
def main_run(user_cfg=None):
    cfg = dict(CFG)
    if user_cfg:
        cfg.update(user_cfg)
    ds = cfg['DATASET']
    if cfg['REPEATS'] is None:
        cfg['REPEATS'] = 1 if ds == 'ham10000' else 3
    if cfg['RUN_ABLATIONS'] is None:
        cfg['RUN_ABLATIONS'] = (ds != 'ham10000')
    if ds == 'ham10000' and cfg.get('FAST_HAM', True):
        # HAM10000 has ~6,000 training lesions per split -> keep the run short (about 20-30 min per split on GPU)
        cfg['ENSEMBLE'] = min(cfg['ENSEMBLE'], 3)
        cfg['COMPARE_SELECTORS'] = tuple(m for m in cfg['COMPARE_SELECTORS'] if m in ('anova', 'hfs_lite'))
        cfg['MAX_EPOCHS'] = min(cfg['MAX_EPOCHS'], 40)
        cfg['EPOCHS'] = min(cfg['EPOCHS'], 20)
    tag = ('SELFTEST_' if cfg['SELFTEST'] else '') + ds + ('' if cfg['BACKBONE'] == 'resnet18' else '_' + cfg['BACKBONE']) + (('_' + cfg['RUN_NAME']) if cfg['RUN_NAME'] else '')
    os.makedirs(cfg['WORK_DIR'], exist_ok=True)
    logf = open(os.path.join(cfg['WORK_DIR'], f'log_{tag}.txt'), 'a')

    def log(msg):
        print(msg); logf.write(msg + '\n'); logf.flush()

    seed_all(cfg['SEED'])
    if cfg['SELFTEST']:
        items, classes, M = make_selftest_items()
        rng0 = np.random.RandomState(0)
        lab_idx = items['label'].map({c: i for i, c in enumerate(classes)}).values
        X512 = np.abs(rng0.randn(len(items), 512)).astype(np.float32)
        X512[:, :20] += 0.6 * lab_idx[:, None] * (rng0.rand(len(items), 1) < 0.3)   # weak signal in few images
    else:
        root = cfg['INPUT_ROOT']
        if ds == 'inspect':
            inspect_input(root); return None
        if ds == 'breakhis':
            items, classes, M = load_breakhis(root, cfg['BREAKHIS_TASK'])
        elif ds == 'ham10000':
            items, classes, M = load_ham10000(root)
        elif ds == 'brats_mgmt':
            items, classes, M = load_brats_mgmt(root, cfg['BRATS_SLICES'])
        elif ds == 'lidc':
            items, classes, M = load_lidc(root, cfg['WORK_DIR'], cfg['LIDC_CROP'])
        elif ds == 'generic':
            items, classes, M = load_generic(root, cfg['GENERIC'])
        else:
            raise ValueError('unknown DATASET ' + ds)
        X512 = extract_features(items['path'].values, os.path.join(cfg['WORK_DIR'], f'features_{ds}' + ('' if cfg['BACKBONE'] == 'resnet18' else '_' + cfg['BACKBONE']) + '.npz'),
                                (cfg['INPUT_ROOT'], cfg['WORK_DIR']), cfg['WEIGHTS_PATH'], cfg['BACKBONE'])
    if cfg['EXTRACT_ONLY']:
        print('features are ready and cached; now run the next cell with EXTRACT_ONLY False'); return None
    cls_idx = {c: i for i, c in enumerate(classes)}
    C = len(classes)
    img_pat = items['patient'].values
    img_lab = items['label'].map(cls_idx).values
    mod = items['modality'].values.astype(int)
    M_dim = M if M > 1 else 0
    pats = np.array(sorted(set(img_pat)))
    pat_label = {p: int(img_lab[img_pat == p][0]) for p in pats}
    bag_idx_all = {p: np.where(img_pat == p)[0] for p in pats}
    sizes = np.array([len(bag_idx_all[p]) for p in pats])
    log(f'classes={classes}  patients={len(pats)}  images={len(items)}  bag size min/median/max='
        f'{sizes.min()}/{int(np.median(sizes))}/{sizes.max()}')
    log('patients per class: ' + str(dict(Counter(classes[pat_label[p]] for p in pats))))
    log(f'backbone={cfg["BACKBONE"]}  feature dimension per image={X512.shape[1]}  (selecting {cfg["N_SELECT"]})')
    plab = np.array([pat_label[p] for p in pats])

    K = cfg['K']
    mincnt = np.bincount(plab).min()
    if mincnt < K:
        K = max(2, int(mincnt))
        log(f'WARNING: rarest class has {mincnt} patients, using K={K} folds')
    all_res, sel_all, miss_all, att_all = [], [], [], []
    part_path = os.path.join(cfg['WORK_DIR'], f'partial_{tag}.json')
    done = {}
    if os.path.exists(part_path):
        try:
            done = {int(k): v for k, v in json.load(open(part_path)).items()}
            log(f'RESUME: found {len(done)} finished splits in {part_path} -> they are skipped')
        except Exception as e:
            log('could not read partial file (%s), starting fresh' % e)
    sid, t_start, new_done = 0, time.time(), 0
    for r in range(cfg['REPEATS']):
        skf = StratifiedKFold(K, shuffle=True, random_state=cfg['SEED'] + r)
        for f, (tr_i, te_i) in enumerate(skf.split(pats, plab)):
            if cfg['MAX_NEW_SPLITS'] is not None and new_done >= cfg['MAX_NEW_SPLITS'] and sid not in done:
                break
            if sid in done:
                d = done[sid]
                all_res.append(d['res']); sel_all.append(d['sel']); miss_all.append(d['miss']); att_all += d['att']
                sid += 1
                continue
            tr_all, te_p = pats[tr_i], list(pats[te_i])
            try:
                tr_p, va_p = train_test_split(tr_all, test_size=0.15, stratify=plab[tr_i], random_state=sid)
            except ValueError:
                tr_p, va_p = train_test_split(tr_all, test_size=0.15, random_state=sid)
            tr_p, va_p = list(tr_p), list(va_p)
            log(f'== split {sid + 1}/{cfg["REPEATS"] * K} (repeat {r}, fold {f}): train {len(tr_p)}, val {len(va_p)}, '
                f'test {len(te_p)} patients   [{(time.time() - t_start) / 60:.1f} min since start]')
            ts0 = time.time()
            res, sel_log, miss, att_rows = run_split(sid, tr_p, va_p, te_p, pat_label, img_pat, img_lab, X512, mod,
                                                     bag_idx_all, C, M_dim, cfg, log)
            all_res.append(res); sel_all.append(sel_log); miss_all.append(miss); att_all += att_rows
            done[sid] = dict(res=res, sel=sel_log, miss=miss, att=att_rows)
            with open(part_path, 'w') as fh:
                json.dump({str(k): v for k, v in done.items()}, fh, default=float)
            log(f'   split {sid + 1} finished in {(time.time() - ts0) / 60:.1f} min; partial results saved. '
                f'AMF-Net F1 so far: {np.mean([x["AMF-Net"]["macro_f1"] for x in all_res]):.3f}')
            write_outputs(cfg, tag, ds, classes, pats, items, all_res, sel_all, miss_all, att_all, verbose=False)
            sid += 1
            new_done += 1
        else:
            continue
        break
    log(f'finished splits: {len(all_res)} of {cfg["REPEATS"] * K}')
    summ = write_outputs(cfg, tag, ds, classes, pats, items, all_res, sel_all, miss_all, att_all, verbose=True)
    return summ


