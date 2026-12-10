import numpy as np
import pandas as pd

_COORDS_54 = np.array([
    (-9, 21), (-3, 21), (3, 21), (9, 21),
    (-15, 15), (-9, 15), (-3, 15), (3, 15), (9, 15), (15, 15),
    (-21, 9), (-15, 9), (-9, 9), (-3, 9), (3, 9), (9, 9), (15, 9), (21, 9),
    (-27, 3), (-21, 3), (-15, 3), (-9, 3), (-3, 3), (3, 3), (9, 3), (15, 3), (21, 3),
    (-27, -3), (-21, -3), (-15, -3), (-9, -3), (-3, -3), (3, -3), (9, -3), (15, -3), (21, -3),
    (-21, -9), (-15, -9), (-9, -9), (-3, -9), (3, -9), (9, -9), (15, -9), (21, -9),
    (-15, -15), (-9, -15), (-3, -15), (3, -15), (9, -15), (15, -15),
    (-9, -21), (-3, -21), (3, -21), (9, -21)])
BLIND_SPOT_LOCIDS = (26, 35)
KEEP_LOCIDS = [i for i in range(1, 55) if i not in BLIND_SPOT_LOCIDS]
COORDS = _COORDS_54[[i - 1 for i in KEEP_LOCIDS]]
N_POINTS = 52
SENS_MAX = 40.0
SAME_DAY = 1.0 / 365.25


def neighbor_matrix(coords=COORDS):
    n = len(coords)
    A = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            dx, dy = abs(coords[i, 0] - coords[j, 0]), abs(coords[i, 1] - coords[j, 1])
            same_hemi = np.sign(coords[i, 1]) == np.sign(coords[j, 1])
            if dx <= 6 and dy <= 6 and same_hemi:
                A[i, j] = 1.0
    return A / A.sum(1, keepdims=True)


def _merge_same_day(ages, X, md):
    keep_a, keep_x, keep_m = [ages[0]], [[X[0]]], [[md[0]]]
    for a, x, m in zip(ages[1:], X[1:], md[1:]):
        if a - keep_a[-1] < SAME_DAY:
            keep_x[-1].append(x); keep_m[-1].append(m)
        else:
            keep_a.append(a); keep_x.append([x]); keep_m.append([m])
    return (np.array(keep_a), np.array([np.mean(v, 0) for v in keep_x]),
            np.array([np.nanmean(v) for v in keep_m]))


def _build_eyes(df, pid_col, eye_col, age_col, sens_cols, md_col, group_map=None):
    eyes, log = [], {}
    df = df.sort_values([pid_col, eye_col, age_col])
    for (pid, e), g in df.groupby([pid_col, eye_col], sort=False):
        ages = g[age_col].to_numpy(float)
        X = np.clip(g[sens_cols].to_numpy(float), 0, SENS_MAX)
        md = g[md_col].to_numpy(float)
        ages, X, md = _merge_same_day(ages, X, md)
        eyes.append(dict(pid=pid, eye=e, ages=ages, X=X, md=md,
                         group=(group_map.get(pid, 'NA') if group_map is not None else 'UW')))
    return eyes


def load_uwhvf(csv_path):
    d = pd.read_csv(csv_path)
    n0 = len(d)
    bad = d.loc[d.Age < 10, ['PatID', 'Eye']].drop_duplicates()
    d = d.merge(bad.assign(_bad=1), on=['PatID', 'Eye'], how='left')
    d = d[d._bad.isna()].drop(columns='_bad')
    sens_cols = [f'Sens_{i}' for i in KEEP_LOCIDS]
    n_clip = int((d[sens_cols].to_numpy() > SENS_MAX).sum())
    eyes = _build_eyes(d, 'PatID', 'Eye', 'Age', sens_cols, 'MTD')
    info = dict(tests_raw=n0, tests_after_age_filter=len(d), series_dropped_age=len(bad),
                values_clipped_above_40=n_clip, tests_after_merge=sum(len(e['ages']) for e in eyes))
    return eyes, info


def load_indiana(vf_xlsx, master_xlsx):
    d = pd.read_excel(vf_xlsx, sheet_name='HFA 24-2')
    n0 = len(d)
    d = d.rename(columns={'Glaucoma Database::ID number': 'pid', 'Glaucoma Database::AgeSSdate': 'age0'})
    sens_cols = [f'L{i}' for i in KEEP_LOCIDS]
    d = d.dropna(subset=['pid', 'age0', 'StudyStartDAYS'] + sens_cols).copy()
    d['age'] = d.age0 + d.StudyStartDAYS / 365.25
    m = pd.read_excel(master_xlsx)
    m = m[pd.to_numeric(m['ID number'], errors='coerce').notna()]
    group_map = dict(zip(m['ID number'].astype(float), m['Client Type']))
    d['pid'] = d.pid.astype(float)
    n_clip = int((d[sens_cols].to_numpy() > SENS_MAX).sum())
    eyes = _build_eyes(d, 'pid', 'Eye', 'age', sens_cols, 'MD', group_map)
    info = dict(tests_raw=n0, tests_complete=len(d), values_clipped_above_40=n_clip,
                tests_after_merge=sum(len(e['ages']) for e in eyes))
    return eyes, info


def eye_slope(e, min_tests=4, min_span=2.0):
    if len(e['ages']) < min_tests or e['ages'][-1] - e['ages'][0] < min_span:
        return np.nan
    return np.polyfit(e['ages'], e['X'].mean(1), 1)[0]


def progression_label(e, thresh=-0.5):
    s = eye_slope(e)
    if np.isnan(s):
        return 'unclassified'
    return 'worsening' if s <= thresh else 'stable'


def eyes_to_frame(eyes):
    rows = []
    for e in eyes:
        for a, x, m in zip(e['ages'], e['X'], e['md']):
            rows.append([e['pid'], e['eye'], e['group'], round(float(a), 4), round(float(m), 2)] +
                        [round(float(v), 2) for v in x])
    return pd.DataFrame(rows, columns=['pid', 'eye', 'group', 'age', 'md'] + [f's{i}' for i in range(1, 53)])


def load_compact(csv_path):
    d = pd.read_csv(csv_path)
    cols = [f's{i}' for i in range(1, 53)]
    eyes = []
    for (pid, e), g in d.groupby(['pid', 'eye'], sort=False):
        g = g.sort_values('age')
        eyes.append(dict(pid=pid, eye=e, group=g.group.iloc[0], ages=g.age.to_numpy(float),
                         X=g[cols].to_numpy(float), md=g.md.to_numpy(float)))
    return eyes
