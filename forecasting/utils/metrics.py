import numpy as np
import torch.nn as nn
import torch 

class multitask_loss(nn.Module):

    def __init__(self) -> None:
        super(multitask_loss, self).__init__()
        self.loss1 = nn.L1Loss()
        self.loss2 = CustomLoss()
        # self.loss2 = nn.BCELoss()
        self.weight1 = 1.0
        self.weight2 = 1.0

    def forward(self, res_pred, res_gt, res_pred_2, res_gt_2, thresholds):
        loss1 = self.loss1(res_pred, res_gt)
        # loss2 = self.loss2(res_pred_inverse, mhw_label, thresholds)
        loss2 = self.loss2(res_pred_2, res_gt_2, thresholds)
        loss = self.weight1 * loss1 + self.weight2 * loss2
        return loss

class CustomLoss(nn.Module):   

    def __init__(self):
        super(CustomLoss, self).__init__()
        self.pos_weights = 10

    def forward(self, y_pred, y_true, thresholds):
        labels = torch.where(y_true > thresholds, 1.0, 0.0)
        penalty_positive = torch.clamp(thresholds - y_pred, min=0) * labels * self.pos_weights
        penalty_negative = torch.clamp(y_pred - thresholds, min=0) * (1 - labels)
        # Combine the penalties
        loss = penalty_positive + penalty_negative
        return loss.mean()

def RSE(pred, true):
    return np.sqrt(np.sum((true - pred) ** 2)) / np.sqrt(np.sum((true - true.mean()) ** 2))

def CORR(pred, true):
    u = ((true - true.mean(0)) * (pred - pred.mean(0))).sum(0)
    d = np.sqrt(((true - true.mean(0)) ** 2 * (pred - pred.mean(0)) ** 2).sum(0))
    return (u / d).mean(-1)

def MAE(pred, true):
    return np.mean(np.abs(pred - true))

def MSE(pred, true):
    return np.mean((pred - true) ** 2)

def RMSE(pred, true):
    return np.sqrt(MSE(pred, true))

def MAPE(pred, true):
    return np.mean(np.abs((pred - true) / true))

def MSPE(pred, true):
    return np.mean(np.square((pred - true) / true))

def metric(pred, true):
    mae = MAE(pred, true)
    mse = MSE(pred, true)
    rmse = RMSE(pred, true)
    mape = MAPE(pred, true)
    mspe = MSPE(pred, true)
    return mae, mse, rmse, mape, mspe
