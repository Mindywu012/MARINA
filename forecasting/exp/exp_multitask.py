from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual, visual_test, jaccard_similarity, restore_datetime
from utils.metrics import metric, multitask_loss, MAE
from utils.sedi import sedi_metrics
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
import pandas
from sklearn.metrics import classification_report
import random

warnings.filterwarnings('ignore')

from thop import profile, clever_format
import time as time_count


class Exp_Multitask(Exp_Basic):

    def __init__(self, args):
        super(Exp_Multitask, self).__init__(args)

        self.mhws_parameters = {
            "h": 5 * 24,
            "d": 5,
            "w": 1,
        }

    def _build_model(self):
        frequency_params = {
            "h": 4,
            "d": 3,
            "w": 2,
        }

        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)

        print(model)

        if self.args.use_factors:
            last_dim = self.args.enc_in + self.args.factor_num

        return model

    def _get_data(self, flag):
        data_set, data_loader = data_provider(self.args, flag)
        return data_set, data_loader

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        if self.args.loss == "MSE":
            criterion = nn.MSELoss()
        elif self.args.loss == "MAE":
            criterion = nn.L1Loss()
        else:
            criterion = multitask_loss()

        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, thresh, label) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float()

                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                reg_res = self.model(batch_x, batch_y.to(self.device), batch_x_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                reg_res = reg_res[:, -self.args.pred_len:, f_dim:]

                batch_y = batch_y[:, :, :self.args.enc_in]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                reg_pred = reg_res.detach()
                reg_true = batch_y.detach()

                thresh = thresh.to(self.device)
                if len(thresh.shape) == 2:
                    thresh = thresh.unsqueeze(-1)

                if self.args.loss == "MAE" or self.args.loss == "MSE":
                    loss = criterion(reg_pred, reg_true)
                else:
                    reg_pred_2 = vali_data.inverse_transform(reg_pred)
                    reg_true_2 = vali_data.inverse_transform(reg_true)
                    loss = criterion(reg_pred, reg_true, reg_pred_2, reg_true_2, thresh)

                total_loss.append(loss.item())

        total_loss = np.average(total_loss)
        self.model.train()

        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()
        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        start_time = time.time()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            self.model.train()
            epoch_time = time.time()

            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, thresh, label) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()

                thresh = thresh.to(self.device)
                if len(thresh.shape) == 2:
                    thresh = thresh.unsqueeze(-1)

                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                reg_res = self.model(batch_x, batch_y.to(self.device), batch_x_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                reg_res = reg_res[:, -self.args.pred_len:, f_dim:]

                batch_y = batch_y[:, :, :self.args.enc_in]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:].to(self.device)

                reg_pred = reg_res
                reg_true = batch_y

                if self.args.loss == "MAE" or self.args.loss == "MSE":
                    loss = criterion(reg_pred, reg_true)
                else:
                    reg_pred_2 = train_data.inverse_transform(reg_pred)
                    reg_true_2 = train_data.inverse_transform(reg_true)
                    loss = criterion(reg_pred, reg_true, reg_pred_2, reg_true_2, thresh)

                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))

                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))

                    iter_count = 0
                    time_now = time.time()

                loss.backward()
                model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))

            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print(
                "Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                    epoch + 1, train_steps, train_loss, vali_loss, test_loss
                )
            )

            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break

            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        end_time = time.time()
        total_time = end_time - start_time
        print(f"Total training time: {total_time} seconds")

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')

        if self.args.is_training == 0:
            inputs = []
            mae_test = []
            gt_test = []
            pd_test = []
            sst_anom_gts = []
            sst_anom_preds = []
            sim = []
            ori_time = []

            folder_path = os.path.join('./test_results/', self.args.station, setting, self.args.freq)
            if not os.path.exists(folder_path):
                os.makedirs(folder_path)

        reg_preds = []
        reg_trues = []
        mhws_thres = []
        mhw_preds = []
        mhw_trues = []

        self.model.eval()
        inference_times = []

        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark, threshold, time) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_y = batch_y.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)
                batch_y_mark = batch_y_mark.float().to(self.device)

                reg_res = self.model(batch_x, batch_y, batch_x_mark)

                f_dim = -1 if self.args.features == 'MS' else 0
                reg_res = reg_res[:, -self.args.pred_len:, f_dim:]

                batch_y = batch_y[:, :, :self.args.enc_in]
                batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                batch_x = batch_x[:, :, f_dim:]

                outputs = reg_res.detach().cpu().numpy()
                batch_y = batch_y.detach().cpu().numpy()
                batch_x = batch_x.detach().cpu().numpy()

                if len(threshold.shape) == 2:
                    threshold = threshold.unsqueeze(-1)

                threshold = threshold.detach().cpu().numpy()
                time = time.detach().cpu().numpy()

                if test_data.scale and self.args.inverse:
                    inputs = test_data.inverse_transform(batch_x)
                    outputs = test_data.inverse_transform(outputs)
                    batch_y = test_data.inverse_transform(batch_y)

                reg_pred = outputs
                reg_true = batch_y

                reg_preds.append(reg_pred)
                reg_trues.append(reg_true)
                mhws_thres.append(threshold)

                if self.args.is_training == 0:
                    cur_mae = MAE(reg_pred, reg_true)

                    gt = np.concatenate((inputs[:, :, -1], reg_true[:, :, -1]), axis=1)
                    pd = np.concatenate((inputs[:, :, -1], reg_pred[:, :, -1]), axis=1)

                    mae_test.append(cur_mae)
                    gt_test.append(gt)
                    pd_test.append(pd)
                    ori_time.append(time)

                    assert reg_true.shape == reg_pred.shape == threshold.shape

                    temp1 = reg_true > threshold
                    sst_anom_gt = np.where(temp1, 1, 0)
                    sst_anom_gts.append(sst_anom_gt)

                    temp2 = reg_pred > threshold
                    sst_anom_pred = np.where(temp2, 1, 0)
                    sst_anom_preds.append(sst_anom_pred)

                    sim_temp = jaccard_similarity(sst_anom_gt, sst_anom_pred)
                    sim.append(sim_temp)

        if self.args.is_training == 0:
            mae_normalized = (mae_test - np.min(mae_test)) / (np.max(mae_test) - np.min(mae_test))
            sim_normalized = (sim - np.min(sim)) / (np.max(sim) - np.min(sim))
            scores = sim_normalized - mae_normalized
            top_indices = np.argsort(scores)[-20:][::-1]

            for i, index in enumerate(top_indices):
                time = restore_datetime(ori_time[index][0, self.args.label_len:])

            save_file = {
                "time": restore_datetime(np.array(ori_time)[:, :, 1:]),
                "ground_truth": np.array(gt_test)[:, :, self.args.seq_len:],
                "prediction": np.array(pd_test)[:, :, self.args.seq_len:],
                "sst_anom_gts": np.squeeze(np.array(sst_anom_gts), axis=3),
                "sst_anom_preds": np.squeeze(np.array(sst_anom_preds), axis=3),
            }

            print("shape of time", save_file["time"].shape)
            print("shape of ground_truth", save_file["ground_truth"].shape)
            print("shape of prediction", save_file["prediction"].shape)
            print("shape of sst_anom_gts", save_file["sst_anom_gts"].shape)
            print("shape of sst_anom_preds", save_file["sst_anom_preds"].shape)
            print(folder_path)

            csv_file = {
                "time": list(restore_datetime(np.array(ori_time)[:, :, 1:]).flatten()),
                "ground_truth": list(np.array(gt_test)[:, :, self.args.seq_len:].flatten()),
                "prediction": list(np.array(pd_test)[:, :, self.args.seq_len:].flatten()),
            }

            csv_file = pandas.DataFrame(csv_file)
            csv_file.to_csv('{}/results.csv'.format(folder_path))
            np.save('{}/results.npy'.format(folder_path), save_file)

        for pred, true, thresh in zip(reg_preds, reg_trues, mhws_thres):
            assert pred.shape == thresh[:, -self.args.pred_len:, ].shape
            temp1 = pred > thresh[:, -self.args.pred_len:, ]
            array_1 = np.where(temp1, 1, 0)
            mhw_preds.append(array_1)

            assert true.shape == thresh[:, -self.args.pred_len:, ].shape
            temp2 = true > thresh[:, -self.args.pred_len:, ]
            array_2 = np.where(temp2, 1, 0)
            mhw_trues.append(array_2)

        reg_preds = np.concatenate(reg_preds, axis=0)
        reg_trues = np.concatenate(reg_trues, axis=0)
        mhw_preds = np.concatenate(mhw_preds, axis=0)
        mhw_trues = np.concatenate(mhw_trues, axis=0)

        print('regression test shape:', reg_preds.shape, reg_trues.shape)
        mae, mse, rmse, mape, mspe = metric(reg_preds, reg_trues)

        print('classification test shape:', mhw_preds.shape, mhw_trues.shape)
        mhw_preds = mhw_preds.flatten()
        mhw_trues = mhw_trues.flatten()

        report = classification_report(mhw_trues, mhw_preds, digits=4)

        print('mse:{}, mae:{}'.format(mse, mae))

        logs_summary_path = 'logs_summary/{}'.format(self.args.station)
        if not os.path.exists(logs_summary_path):
            os.makedirs(logs_summary_path)

        f = open("{}/{}_{}_{}_result.txt".format(logs_summary_path, self.args.freq, self.args.model, self.args.use_factors), 'a')
        f.write(setting + "  \n")
        f.write('\n')
        f.write('mse:{}, mae:{}'.format(mse, mae))
        f.write('\n')
        f.write('classification:\n{}'.format(report))
        f.write('\n')
        f.close()

        return mse, mae
