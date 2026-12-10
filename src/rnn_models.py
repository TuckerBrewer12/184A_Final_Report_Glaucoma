import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_sequence
from torch.utils.data import Dataset

from data import SENS_MAX


class VF_Dataset(Dataset):
    def __init__(self, eyes):
        super(VF_Dataset, self).__init__()
        self.X, self.a, self.y, self.last = [], [], [], []
        for e in eyes:
            X, ages = e['X'], e['ages']
            gaps = np.diff(ages, prepend=ages[0])
            feats = np.concatenate([X / SENS_MAX, ((ages - 65) / 15)[:, None], np.clip(gaps, 0, 10)[:, None]], 1)
            feats = torch.tensor(feats, dtype=torch.float32)
            for k in range(1, len(ages)):
                self.X.append(feats[:k])
                self.a.append(min(ages[k] - ages[k - 1], 10.0))
                self.y.append(X[k]); self.last.append(X[k - 1])
        self.a = torch.tensor(self.a, dtype=torch.float32).reshape(-1, 1)
        self.y = torch.tensor(np.array(self.y), dtype=torch.float32)
        self.last = torch.tensor(np.array(self.last), dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.a[idx], self.last[idx]


def collate(batch):
    X, y, a, last = zip(*batch)
    lengths = torch.tensor([len(x) for x in X])
    return pad_sequence(X, batch_first=True), lengths, torch.stack(y), torch.stack(a), torch.stack(last)


class RNNModel(nn.Module):
    def __init__(self, cell='lstm', input_size=54, rnn_hidden=64, hidden_size=64, dropout=0.25, residual=True):
        super(RNNModel, self).__init__()
        self.residual = residual
        self._a_norm = nn.BatchNorm1d(1)
        rnn = nn.LSTM if cell == 'lstm' else nn.GRU
        self.rnn = rnn(input_size=input_size, hidden_size=rnn_hidden, batch_first=True)
        self.layer1 = nn.Sequential(
            nn.Linear(rnn_hidden, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout))
        self.fc = nn.Linear(hidden_size + 1, 52)

    def forward(self, X, lengths, a, last):
        a = self._a_norm(a.reshape(a.size(0), -1).float())
        packed = pack_padded_sequence(X, lengths, batch_first=True, enforce_sorted=False)
        if isinstance(self.rnn, nn.LSTM):
            out, (h_n, c_n) = self.rnn(packed)
        else:
            out, h_n = self.rnn(packed)
        out = h_n[-1]
        out = self.layer1(out)
        out = torch.cat((out, a), 1)
        out = self.fc(out)
        return last + out if self.residual else out


class GRUModel(RNNModel):
    def __init__(self, **kw):
        super(GRUModel, self).__init__(cell='gru', **kw)


class LSTMModel(RNNModel):
    def __init__(self, **kw):
        super(LSTMModel, self).__init__(cell='lstm', **kw)
