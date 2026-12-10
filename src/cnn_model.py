import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset

from data import COORDS, SENS_MAX

ROW = ((21 - COORDS[:, 1]) // 6).astype(int)
COL = ((COORDS[:, 0] + 27) // 6).astype(int)


def to_grid(F):
    G = np.zeros((F.shape[0], 8, 9), np.float32)
    G[:, ROW, COL] = F
    return G


MASK = to_grid(np.ones((1, 52)))[0]


class VF_GridDataset(Dataset):
    def __init__(self, eyes, n_fields=1):
        super(VF_GridDataset, self).__init__()
        last, a, y, chans = [], [], [], []
        for e in eyes:
            X, ages = e['X'], e['ages']
            for k in range(1, len(ages)):
                last.append(X[k - 1]); y.append(X[k])
                s = [(ages[k - 1] - 65) / 15, min(ages[k] - ages[k - 1], 10.0)]
                c = []
                for j in range(n_fields):
                    i = k - 1 - j
                    c.append(to_grid(X[i:i + 1] / SENS_MAX)[0] if i >= 0 else np.zeros((8, 9), np.float32))
                    if j > 0:
                        s.append(min(ages[i + 1] - ages[i], 10.0) if i >= 0 else 0.0)
                chans.append(np.stack(c + [MASK]))
                a.append(s)
        last = np.array(last)
        img = np.array(chans)
        self.X = torch.tensor(img, dtype=torch.float32)
        self.a = torch.tensor(np.array(a), dtype=torch.float32)
        self.y = torch.tensor(np.array(y), dtype=torch.float32)
        self.last = torch.tensor(last, dtype=torch.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx], self.a[idx], self.last[idx]


class CNNModel(nn.Module):
    def __init__(self, num_filters=32, kernel_size=3, hidden_size=64, dropout=0.25, residual=False, n_fields=1,
                 n_pools=2, standardize=False):
        super(CNNModel, self).__init__()
        self.residual = residual
        n_scalars = 2 + (n_fields - 1)
        self._a_norm = nn.BatchNorm1d(n_scalars)
        self.register_buffer('y_mean', torch.zeros(52))
        self.register_buffer('y_std', torch.ones(52))
        pad = kernel_size // 2
        layers = []
        for i in range(2):
            layers += [nn.Conv2d(n_fields + 1 if i == 0 else num_filters, num_filters, kernel_size, padding=pad),
                       nn.ReLU(),
                       nn.Dropout(dropout)]
            if i < n_pools:
                layers.append(nn.MaxPool2d(2))
        self.conv = nn.Sequential(*layers)
        conv_out = self.conv(torch.zeros(1, n_fields + 1, 8, 9)).numel()
        self.mlp = nn.Sequential(
            nn.Linear(conv_out, hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout))
        self.fc = nn.Linear(hidden_size + n_scalars, 52)

    def forward(self, X, a, last):
        a = self._a_norm(a.float())
        out = self.conv(X)
        out = out.reshape(out.size(0), -1)
        out = self.mlp(out)
        out = torch.cat((out, a), 1)
        out = self.y_mean + self.y_std * self.fc(out)
        return last + out if self.residual else out
