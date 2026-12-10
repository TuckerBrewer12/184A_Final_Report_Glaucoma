import numpy as np
from sklearn.linear_model import LinearRegression

from data import SENS_MAX, neighbor_matrix

A = neighbor_matrix()


def smooth(X):
    return X @ A.T


def lr_one_eye(ages, X):
    t = np.atleast_2d(ages - ages[0]).T
    preds = []
    for k in range(1, len(ages)):
        if k == 1 or np.ptp(t[:k]) == 0:
            preds.append(X[k - 1])
            continue
        lr = LinearRegression()
        lr.fit(t[:k], X[:k])
        preds.append(lr.predict(t[k:k + 1])[0])
    return np.clip(np.array(preds).reshape(-1, 52), 0, SENS_MAX)


def predict_no_change(eyes):
    return np.concatenate([e['X'][:-1] for e in eyes])


def predict_lr(eyes):
    return np.concatenate([lr_one_eye(e['ages'], e['X']) for e in eyes])


def predict_smoothed_lr(eyes):
    return np.concatenate([lr_one_eye(e['ages'], smooth(e['X'])) for e in eyes])
