import numpy as np


def rse(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))


RSE = rse  # Backward-compatible name


def corr(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)


CORR = corr  # Backward-compatible name


def mae(pred, true):
    return np.mean(np.abs(true - pred))


MAE = mae  # Backward-compatible name


def mse(pred, true):
    return np.mean((true - pred) ** 2)


MSE = mse  # Backward-compatible name


def rmse(pred, true):
    return np.sqrt(MSE(pred, true))


RMSE = rmse  # Backward-compatible name


def mape(pred, true):
    return np.mean(np.abs((true - pred) / true))


MAPE = mape  # Backward-compatible name


def mspe(pred, true):
    return np.mean(np.square((true - pred) / true))


MSPE = mspe  # Backward-compatible name


def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)

    return mae, mse, rmse, mape, mspe
