import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import cnn_model as cm
import lr_models as lrm
import rnn_models as rm
from data import SENS_MAX, load_indiana, load_uwhvf
from pairs import build_pairs, patient_folds, split_val

torch.set_num_threads(int(os.environ.get('THREADS', 2)))
learning_rate = 0.001
batch_size = 100
max_epochs = 80
patience = 10

GRIDS = {
    'GRU': [dict(rnn_hidden=h, hidden_size=h, residual=r) for h in (64, 128, 256) for r in (True, False)],
    'LSTM': [dict(rnn_hidden=h, hidden_size=h, residual=r) for h in (64, 128, 256) for r in (True, False)],
    'CNN': [dict(num_filters=32, kernel_size=k, n_pools=p, standardize=z)
            for z in (False, True) for p in (2, 1, 0) for k in (3, 5)],
}
BASE = {'GRU': 'GRU', 'GRU_MAE': 'GRU', 'LSTM': 'LSTM', 'CNN': 'CNN', 'CNN_3': 'CNN'}


def make(name, s):
    if BASE[name] == 'CNN':
        return cm.CNNModel(**s, n_fields=3 if name == 'CNN_3' else 1)
    return (rm.GRUModel if BASE[name] == 'GRU' else rm.LSTMModel)(**s)


def loader(name, eyes, shuffle):
    if BASE[name] == 'CNN':
        ds = cm.VF_GridDataset(eyes, n_fields=3 if name == 'CNN_3' else 1)
        return ds, torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle)
    ds = rm.VF_Dataset(eyes)
    return ds, torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, collate_fn=rm.collate)


def forward(name, model, batch):
    if BASE[name] == 'CNN':
        X, y, a, last = batch
        return model(X, a, last), y
    X, lengths, y, a, last = batch
    return model(X, lengths, a, last), y


def predict(name, model, test_loader):
    model.eval()
    out = []
    with torch.no_grad():
        for batch in test_loader:
            output, _ = forward(name, model, batch)
            out.append(output.clamp(0, SENS_MAX).numpy())
    return np.concatenate(out)


def train(name, s, trn, val):
    criterion = nn.L1Loss() if name == 'GRU_MAE' else nn.MSELoss()
    _, train_loader = loader(name, trn, True)
    val_ds, val_loader = loader(name, val, False)
    torch.manual_seed(0)
    model = make(name, s)
    if s.get('standardize'):
        Y = torch.tensor(np.concatenate([e['X'][1:] for e in trn]), dtype=torch.float32)
        model.y_mean.copy_(Y.mean(0)); model.y_std.copy_(Y.std(0))
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    best_mae, best_state, bad, hist = np.inf, None, 0, []
    for epoch in range(max_epochs):
        model.train()
        for batch in train_loader:
            output, y = forward(name, model, batch)
            loss = criterion(output, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        val_mae = float(np.abs(predict(name, model, val_loader) - val_ds.y.numpy()).mean())
        hist.append(val_mae)
        if val_mae < best_mae:
            best_mae, best_state, bad = val_mae, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state)
    return model, hist


def main(out, uw_csv, iu_vf, iu_master, *names):
    res, mdir = f'{out}/results/final', f'{out}/models/final'
    os.makedirs(res, exist_ok=True); os.makedirs(mdir, exist_ok=True)
    uw, _ = load_uwhvf(uw_csv)
    iu, _ = load_indiana(iu_vf, iu_master)
    folds = patient_folds(uw)
    P = build_pairs(uw)
    pf = folds[P['eye']]
    for name in names:
        t0 = time.time()
        if name == 'LR':
            np.savez_compressed(f'{res}/pred_LR.npz', cv=lrm.predict_lr(uw), indiana=lrm.predict_lr(iu))
            np.savez_compressed(f'{res}/pred_NN_smoothed_LR.npz', cv=lrm.predict_smoothed_lr(uw),
                                indiana=lrm.predict_smoothed_lr(iu))
            np.savez_compressed(f'{res}/pred_No-change.npz', cv=lrm.predict_no_change(uw),
                                indiana=lrm.predict_no_change(iu))
            continue
        log = {}
        trn0, val0 = split_val([e for e, f in zip(uw, folds) if f != 0], seed=1)
        if name in GRIDS:
            grid = []
            for s in GRIDS[name]:
                m, hist = train(name, s, trn0, val0)
                grid.append(dict(model=name, **s, val_MAE=min(hist), best_epoch=int(np.argmin(hist)) + 1,
                                 epochs_run=len(hist)))
                print(name, s, f'val MAE {min(hist):.3f} at epoch {np.argmin(hist) + 1}', flush=True)
            json.dump(grid, open(f'{res}/tuning_{name}.json', 'w'), indent=1)
            best = min(grid, key=lambda r: r['val_MAE'])
            s = {k: best[k] for k in GRIDS[name][0]}
        else:
            g = json.load(open(f'{res}/tuning_{BASE[name]}.json'))
            best = min(g, key=lambda r: r['val_MAE'])
            s = {k: best[k] for k in GRIDS[BASE[name]][0]}
        json.dump(s, open(f'{res}/setting_{name}.json', 'w'))
        oof = np.zeros_like(P['Y'])
        for fold in range(5):
            tr = [e for e, f in zip(uw, folds) if f != fold]
            te = [e for e, f in zip(uw, folds) if f == fold]
            trn, val = split_val(tr, seed=fold + 1)
            m, hist = train(name, s, trn, val)
            oof[pf == fold] = predict(name, m, loader(name, te, False)[1])
            log[fold] = dict(epochs_run=len(hist), best_epoch=int(np.argmin(hist)) + 1, val_MAE=min(hist))
            if fold == 0:
                torch.save(m.state_dict(), f'{mdir}/{name.lower()}_fold0.pt')
            print(f'{name} fold {fold}: MAE {np.abs(oof[pf == fold] - P["Y"][pf == fold]).mean():.3f}', flush=True)
        trn, val = split_val(uw, seed=43)
        m, hist = train(name, s, trn, val)
        log['final'] = dict(epochs_run=len(hist), best_epoch=int(np.argmin(hist)) + 1, val_MAE=min(hist))
        torch.save(m.state_dict(), f'{mdir}/{name.lower()}.pt')
        ind = predict(name, m, loader(name, iu, False)[1])
        np.savez_compressed(f'{res}/pred_{name}.npz', cv=oof.astype(np.float32), indiana=ind.astype(np.float32))
        json.dump(log, open(f'{res}/training_log_{name}.json', 'w'), indent=1)
        print(f'{name} done in {time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
