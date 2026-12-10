import numpy as np

from data import progression_label


def build_pairs(eyes):
    rows = []
    for ei, e in enumerate(eyes):
        lab = progression_label(e)
        for k in range(1, len(e['ages'])):
            rows.append((ei, k, e['ages'][k] - e['ages'][k - 1], e['md'][k - 1], lab, e['pid'], e['group']))
    eye_idx, k, horizon, md_last, prog, pid, group = map(np.array, zip(*rows))
    Y = np.stack([eyes[i]['X'][j] for i, j in zip(eye_idx, k)])
    return dict(eye=eye_idx.astype(int), k=k.astype(int), horizon=horizon.astype(float),
                md_last=md_last.astype(float), prog=prog, pid=pid, group=group, Y=Y)


def patient_folds(eyes, n_folds=5, seed=0):
    pids = np.array([e['pid'] for e in eyes])
    uniq = np.unique(pids)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(uniq))
    fold_of_pid = {p: f for p, f in zip(uniq[perm], np.arange(len(uniq)) % n_folds)}
    return np.array([fold_of_pid[p] for p in pids])


def split_val(eyes, frac=0.1, seed=1):
    pids = np.unique([e['pid'] for e in eyes])
    vp = set(np.random.default_rng(seed).choice(pids, int(len(pids) * frac), replace=False))
    return [e for e in eyes if e['pid'] not in vp], [e for e in eyes if e['pid'] in vp]
