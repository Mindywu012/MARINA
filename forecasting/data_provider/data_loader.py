import os
import warnings

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from utils.timefeatures import time_features

warnings.filterwarnings('ignore')


class Dataset_Multitask_weekly(Dataset):

    def __init__(
        self,
        root_path,
        flag='train',
        size=None,
        features='S',
        data_path='ETTh1.csv',
        target='Water Temperature@1.0',
        scale=True,
        timeenc=0,
        freq='h',
        use_factors=True,
        n_components=10,
    ):
        if size is None:
            self.seq_len = 24 * 2
            self.label_len = 24 * 1
            self.pred_len = 24 * 1
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.use_factor = use_factors
        self.__read_data__()

    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path, self.data_path))

        cols = list(df_raw.columns)
        if self.features == 'S':
            cols.remove(self.target)
        cols.remove('time')

        thres_data = df_raw['MHWs_Thresh']
        cols.remove('MHWs_Thresh')

        labels_data = df_raw['MHWs_label']
        cols.remove('MHWs_label')

        if 'MJO_label' in cols:
            cols.remove('MJO_label')
        if 'ENSO_label' in cols:
            cols.remove('ENSO_label')

        num_train = int(len(df_raw) * 0.7)
        num_test = int(len(df_raw) * 0.2)
        num_vali = len(df_raw) - num_train - num_test
        border1s = [0, num_train - self.seq_len, len(df_raw) - num_test - self.seq_len]
        border2s = [num_train, num_train + num_vali, len(df_raw)]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]

        if self.features in ['M', 'MS']:
            df_raw_1 = df_raw[['time'] + cols]
            cols_data = df_raw_1.columns[1:]
            df_data = df_raw_1[cols_data]
        else:
            df_raw_1 = df_raw[['time'] + cols + [self.target]]
            df_data = df_raw_1[[self.target]]

        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values

        df_stamp = df_raw_1[['time']][border1:border2]
        df_stamp['time'] = pd.to_datetime(df_stamp.time)

        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
            data_stamp = df_stamp.drop(['time'], 1).values
        else:
            data_stamp = time_features(pd.to_datetime(df_stamp['time'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)

        if 'MJO_label' in df_raw.columns:
            mjo_label = df_raw['MJO_label'].values.reshape(-1, 1)
            oni_label = df_raw['ENSO_label'].values.reshape(-1, 1)
            data = np.concatenate((data, mjo_label, oni_label), axis=1)

        self.data_mhws_thres = thres_data[border1:border2]
        self.data_mhws_label = labels_data[border1:border2]

        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp
        self.data_origin_time = df_stamp['time'].values.astype('datetime64[s]').astype('int')

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
        thres = self.data_mhws_thres[s_end:r_end].values
        time = self.data_origin_time[r_begin - 1:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark, thres, time

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        if self.features == 'MS':
            mean = self.scaler.mean_[4]
            std = self.scaler.scale_[4]
            return data * std + mean
        if self.features == 'S':
            mean = self.scaler.mean_[0]
            std = self.scaler.scale_[0]
            return data * std + mean
        return self.scaler.inverse_transform(data)


class Dataset_Multitask_hourly(Dataset):

    def __init__(
        self,
        root_path,
        flag='train',
        size=None,
        features='S',
        data_path='ETTh1.csv',
        target='WaterTemperature',
        scale=True,
        timeenc=0,
        freq='h',
        use_factors=True,
    ):
        if size is None:
            self.seq_len = 24 * 2
            self.label_len = 24 * 1
            self.pred_len = 24 * 1
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path

        self.data_x = []
        self.data_y = []
        self.data_mhws_label = []
        self.data_mhws_thresh = []
        self.data_origin_time = []
        self.data_stamp = []

        self.__read_data__()
        self.valid_indices = self._compute_valid_indices()

    def __read_data__(self):
        df_raw = []
        for root, _, files in os.walk(self.root_path):
            for file in files:
                if file.endswith('.csv'):
                    df_raw.append(pd.read_csv(os.path.join(root, file)))

        for df in df_raw:
            df['time'] = pd.to_datetime(df['time'])

        train_condition = lambda df: (df['time'].dt.year >= 2000) & (df['time'].dt.year < 2020)
        valid_condition = lambda df: (df['time'].dt.year >= 2020) & (df['time'].dt.year <= 2021)
        test_condition = lambda df: df['time'].dt.year >= 2022

        train_sets, valid_sets, test_sets = [], [], []
        for df in df_raw:
            train_df = df[train_condition(df)]
            valid_df = df[valid_condition(df)]
            test_df = df[test_condition(df)]
            if not train_df.empty:
                train_sets.append(train_df)
            if not valid_df.empty:
                valid_sets.append(valid_df)
            if not test_df.empty:
                test_sets.append(test_df)

        cols = list(df_raw[0].columns)
        cols.remove('time')
        cols.remove('MHWs_label')
        cols.remove('MHWs_Thresh')
        if 'MHWs_seas' in cols:
            cols.remove('MHWs_seas')

        if self.features == 'S':
            factors_index = cols.index(self.target)
            cols.remove(self.target)
            cols = [self.target] + cols[factors_index:]

        if 'MJO_label' in cols:
            cols.remove('MJO_label')
        if 'ENSO_label' in cols:
            cols.remove('ENSO_label')

        if self.scale:
            self.scaler = StandardScaler()
            train_data = pd.DataFrame()
            for df in train_sets:
                df_data = df[cols]
                train_data = pd.concat([train_data, df_data])
            self.scaler.fit(train_data.values)

        if self.set_type == 0:
            current_sets = train_sets
        elif self.set_type == 1:
            current_sets = valid_sets
        else:
            current_sets = test_sets

        for df in current_sets:
            df_data = df[cols]
            data = self.scaler.transform(df_data.values) if self.scale else df_data.values

            df_stamp = df[['time']]
            labels_data = df[['MHWs_label']]
            thresh_data = df[['MHWs_Thresh']]

            if self.timeenc == 0:
                df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
                df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
                df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
                df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
                data_stamp = df_stamp.drop(['time'], 1).values
            else:
                data_stamp = time_features(pd.to_datetime(df_stamp['time'].values), freq=self.freq)
                data_stamp = data_stamp.transpose(1, 0)

            if 'MJO_label' in df.columns:
                mjo_label = df['MJO_label'].values.reshape(-1, 1)
                oni_label = df['ENSO_label'].values.reshape(-1, 1)
                data = np.concatenate((data, mjo_label, oni_label), axis=1)

            self.data_x.append(data)
            self.data_y.append(data)
            self.data_mhws_label.append(labels_data)
            self.data_mhws_thresh.append(thresh_data)
            self.data_stamp.append(data_stamp)
            self.data_origin_time.append(df_stamp['time'].values.astype('datetime64[s]').astype('int'))

        self.cumulative_sizes = self.cumsum(self.data_x)

    def _compute_valid_indices(self):
        valid_indices = []
        for list_idx, l in enumerate(self.data_x):
            list_length = len(l)
            for i in range(list_length - self.seq_len - self.pred_len + 1):
                valid_indices.append((list_idx, i))
        return valid_indices

    def cumsum(self, arrays):
        r, s = [], 0
        for l in arrays:
            s += len(l)
            r.append(s)
        return r

    def __getitem__(self, index):
        list_idx, start_idx = self.valid_indices[index]
        sequence = self.data_x[list_idx]

        s_begin = start_idx
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = sequence[s_begin:s_end]
        seq_y = sequence[r_begin:r_end]
        seq_x_mark = self.data_stamp[list_idx][s_begin:s_end]
        seq_y_mark = self.data_stamp[list_idx][r_begin:r_end]
        thresh = self.data_mhws_thresh[list_idx][s_end:r_end].values
        time = self.data_origin_time[list_idx][r_begin - 1:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark, thresh, time

    def __len__(self):
        return len(self.valid_indices)

    def inverse_transform(self, data):
        if self.features == 'MS':
            mean = self.scaler.mean_[4]
            std = self.scaler.scale_[4]
            return data * std + mean
        if self.features == 'S':
            mean = self.scaler.mean_[0]
            std = self.scaler.scale_[0]
            return data * std + mean
        return self.scaler.inverse_transform(data)


class Dataset_Multitask_daily(Dataset):

    def __init__(
        self,
        root_path,
        flag='train',
        size=None,
        features='S',
        data_path='ETTh1.csv',
        target='WaterTemperature',
        scale=True,
        timeenc=0,
        freq='h',
        use_factors=True,
    ):
        if size is None:
            self.seq_len = 24 * 2
            self.label_len = 24 * 1
            self.pred_len = 24 * 1
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path

        self.data_x = []
        self.data_y = []
        self.data_mhws_label = []
        self.data_mhws_thresh = []
        self.data_origin_time = []
        self.data_stamp = []

        self.__read_data__()
        self.valid_indices = self._compute_valid_indices()

    def __read_data__(self):
        df_raw = []
        for root, _, files in os.walk(self.root_path):
            for file in files:
                if file.endswith('.csv'):
                    df_raw.append(pd.read_csv(os.path.join(root, file)))

        for df in df_raw:
            df['time'] = pd.to_datetime(df['time'])

        train_condition = lambda df: df['time'].dt.year < 2018
        valid_condition = lambda df: (df['time'].dt.year >= 2018) & (df['time'].dt.year <= 2019)
        test_condition = lambda df: df['time'].dt.year >= 2020

        train_sets, valid_sets, test_sets = [], [], []
        for df in df_raw:
            train_df = df[train_condition(df)]
            valid_df = df[valid_condition(df)]
            test_df = df[test_condition(df)]
            if not train_df.empty:
                train_sets.append(train_df)
            if not valid_df.empty:
                valid_sets.append(valid_df)
            if not test_df.empty:
                test_sets.append(test_df)

        cols = list(df_raw[0].columns)
        cols.remove('time')
        cols.remove('MHWs_label')
        cols.remove('MHWs_Thresh')
        if 'MHWs_seas' in cols:
            cols.remove('MHWs_seas')

        if self.features == 'S':
            factors_index = cols.index(self.target)
            cols.remove(self.target)
            cols = [self.target] + cols[factors_index:]

        if 'MJO_label' in cols:
            cols.remove('MJO_label')
        if 'ONI_label' in cols:
            cols.remove('ONI_label')

        if self.scale:
            self.scaler = StandardScaler()
            train_data = pd.DataFrame()
            for df in train_sets:
                df_data = df[cols]
                train_data = pd.concat([train_data, df_data])
            self.scaler.fit(train_data.values)

        if self.set_type == 0:
            current_sets = train_sets
        elif self.set_type == 1:
            current_sets = valid_sets
        else:
            current_sets = test_sets

        for df in current_sets:
            df_data = df[cols]
            data = self.scaler.transform(df_data.values) if self.scale else df_data.values

            df_stamp = df[['time']]
            labels_data = df[['MHWs_label']]
            thresh_data = df[['MHWs_Thresh']]

            if self.timeenc == 0:
                df_stamp['month'] = df_stamp.date.apply(lambda row: row.month, 1)
                df_stamp['day'] = df_stamp.date.apply(lambda row: row.day, 1)
                df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday(), 1)
                df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour, 1)
                data_stamp = df_stamp.drop(['time'], 1).values
            else:
                data_stamp = time_features(pd.to_datetime(df_stamp['time'].values), freq=self.freq)
                data_stamp = data_stamp.transpose(1, 0)

            if 'MJO_label' in df.columns:
                mjo_label = df['MJO_label'].values.reshape(-1, 1)
                oni_label = df['ONI_label'].values.reshape(-1, 1)
                data = np.concatenate((data, mjo_label, oni_label), axis=1)

            self.data_x.append(data)
            self.data_y.append(data)
            self.data_mhws_label.append(labels_data)
            self.data_mhws_thresh.append(thresh_data)
            self.data_stamp.append(data_stamp)
            self.data_origin_time.append(df_stamp['time'].values.astype('datetime64[s]').astype('int'))

        self.cumulative_sizes = self.cumsum(self.data_x)

    def _compute_valid_indices(self):
        valid_indices = []
        for list_idx, l in enumerate(self.data_x):
            list_length = len(l)
            for i in range(list_length - self.seq_len - self.pred_len + 1):
                valid_indices.append((list_idx, i))
        return valid_indices

    def cumsum(self, arrays):
        r, s = [], 0
        for l in arrays:
            s += len(l)
            r.append(s)
        return r

    def __getitem__(self, index):
        list_idx, start_idx = self.valid_indices[index]
        sequence = self.data_x[list_idx]

        s_begin = start_idx
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = sequence[s_begin:s_end]
        seq_y = sequence[r_begin:r_end]
        seq_x_mark = self.data_stamp[list_idx][s_begin:s_end]
        seq_y_mark = self.data_stamp[list_idx][r_begin:r_end]
        thresh = self.data_mhws_thresh[list_idx][s_end:r_end].values
        time = self.data_origin_time[list_idx][r_begin - 1:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark, thresh, time

    def __len__(self):
        return len(self.valid_indices)

    def inverse_transform(self, data):
        if self.features == 'MS':
            mean = self.scaler.mean_[4]
            std = self.scaler.scale_[4]
            return data * std + mean
        if self.features == 'S':
            mean = self.scaler.mean_[0]
            std = self.scaler.scale_[0]
            return data * std + mean
        return self.scaler.inverse_transform(data)
