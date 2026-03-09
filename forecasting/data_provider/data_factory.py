from data_provider.data_loader import (
    Dataset_Multitask_weekly,
    Dataset_Multitask_daily,
    Dataset_Multitask_hourly,
)
from torch.utils.data import DataLoader

data_dict = {
    "SST_Multitask_weekly": Dataset_Multitask_weekly,
    "SST_Multitask_hourly": Dataset_Multitask_hourly,
    "SST_Multitask_daily": Dataset_Multitask_daily,
}


def data_provider(args, flag):
    Data = data_dict[args.data]
    timeenc = 0 if args.embed != 'timeF' else 1
    if flag == 'test':
        shuffle_flag = False
        drop_last = False
        batch_size = args.batch_size
        freq = args.freq
    else:
        shuffle_flag = True
        drop_last = True
        batch_size = args.batch_size
        freq = args.freq

    data_set = Data(
        root_path=args.root_path,
        data_path=args.data_path,
        flag=flag,
        size=[args.seq_len, args.label_len, args.pred_len],
        features=args.features,
        target=args.target,
        timeenc=timeenc,
        freq=freq,
        use_factors=args.use_factors,
    )

    print(flag, len(data_set))
    data_loader = DataLoader(
        data_set,
        batch_size=batch_size,
        shuffle=shuffle_flag,
        num_workers=args.num_workers,
        drop_last=drop_last)
    return data_set, data_loader
