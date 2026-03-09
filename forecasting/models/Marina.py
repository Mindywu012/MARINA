import torch.nn as nn
import torch
from layers.Embed import TemporalEmbedding, TokenEmbedding
from torch.nn import functional as F

class moving_avg(nn.Module):
    """
    Moving average block to highlight the trend of time series
    """

    def __init__(self, kernel_size, stride):
        super(moving_avg, self).__init__()
        self.kernel_size = kernel_size
        self.avg = nn.AvgPool1d(kernel_size=kernel_size, stride=stride, padding=0)

    def forward(self, x):
        # padding on the both ends of time series
        front = x[:, 0:1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        end = x[:, -1:, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        x = torch.cat([front, x, end], dim=1) # torch.Size([32, 744, 7])
        x = self.avg(x.permute(0, 2, 1)) # torch.Size([32, 7, 744]) torch.Size([32, 7, 720])
        x = x.permute(0, 2, 1) # torch.Size([32, 720, 7])
        return x

class series_decomp(nn.Module):
    """
    Series decomposition block
    """

    def __init__(self, kernel_size):
        super(series_decomp, self).__init__()
        self.moving_avg = moving_avg(kernel_size, stride=1)

    def forward(self, x):
        moving_mean = self.moving_avg(x)
        res = x - moving_mean
        return res, moving_mean # [32, 720, 7]

class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.configs = configs
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.class_num = configs.class_num
        self.d_model1 = configs.d_model
        self.d_model2 = configs.d_model2
        self.d_model3 = configs.d_model3
        self.enc_in = configs.enc_in
        self.c_out = configs.c_out
        self.dropout = configs.dropout
        self.embed = configs.embed
        self.head_dim = configs.head_dim
        self.factor_num = configs.factor_num
        # 2-layer MLP with time_feature
        self.use_factors = configs.use_factors
        # self.time_feature = TemporalEmbedding(self.d_model1, self.embed)
        self.kernel_size_1 = configs.kernel_size_1
        self.kernel_size_2 = configs.kernel_size_2
        self.layer_num_block1 = configs.layer_num_1
        self.layer_num_block2 = configs.layer_num_2

        # Decompsition Kernel Size
        kernel_size = 25
        self.decompsition = series_decomp(kernel_size)

        # Dropout layer
        self.dropout_layer = nn.Dropout(self.dropout) 
        self.predict_linear_1 = nn.Linear(self.seq_len, self.pred_len + self.seq_len)
        self.block1 = Block(self.enc_in, self.d_model1, self.d_model2, self.d_model3, self.kernel_size_1, self.layer_num_block1)
        
        if self.use_factors:
            self.predict_linear_2 = nn.Linear(self.pred_len, self.pred_len +  self.seq_len)    
            self.block2 = Block(self.factor_num, self.d_model1, self.d_model2, self.d_model3, self.kernel_size_2, self.layer_num_block2)        
        
        self.reg_head = nn.Linear(self.head_dim, self.c_out)

    def forward(self, x_enc_all, batch_y, x_mark_enc):
        x_enc = x_enc_all[:,:,:self.enc_in]
        seq_last = x_enc[:,-1:,:].detach()
        x_enc = x_enc - seq_last
        x_enc = self.predict_linear_1(x_enc.permute(0,2,1)).permute(0,2,1)
        x_enc = self.block1(x_enc)

        if self.use_factors:
            x_factor = batch_y[:,:,self.enc_in:self.enc_in+self.factor_num]
            fators_seq_last = x_factor[:,-1:,:]
            x_factor = x_factor-fators_seq_last
            x_factor = self.predict_linear_2(x_factor.permute(0,2,1)).permute(0,2,1)
            _, trend_init = self.decompsition(x_factor) # res, moving_mean
            trend_init = self.block2(trend_init)
            combined_embedding = torch.cat((x_enc, trend_init), dim=-1)  # [8, 96, 256]            
        else:
            combined_embedding = x_enc

        reg_out = self.reg_head(self.dropout_layer(combined_embedding))
        reg_out = reg_out[:,-self.pred_len:,]
        reg_out = reg_out+ seq_last

        return reg_out

class Block(nn.Module):

    def __init__(self, in_channels, out_channels_1, out_channels_2, out_channels_3, kernel_size, layer_num):
        super(Block, self).__init__()
        self.layers = nn.ModuleList()
        self.in_channels = in_channels
        self.out_channels = out_channels_1
        padding = 1 if torch.__version__ >= '1.5.0' else 2
        # embedding layer
        # self.layers.append(nn.Conv1d(in_channels, out_channels_1, kernel_size, padding=padding, padding_mode='circular', bias=False))
        self.layers.append(nn.Conv1d(in_channels, out_channels_1, kernel_size, stride=1, padding=(kernel_size-1)//2, padding_mode='circular', bias=False))
        # Initialize subsequent layers
        for i in range(0, layer_num):
            if i == 0:
                self.layers.append(nn.Linear(out_channels_1, out_channels_2))
            elif i == 1:
                self.layers.append(nn.Linear(out_channels_2, out_channels_3))
                
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(
                    m.weight, mode='fan_in', nonlinearity='leaky_relu')

    def forward(self, x):
        x = self.layers[0](x.permute(0, 2, 1)).transpose(1, 2) # embedding layer
        for layer in self.layers[1:]:
            x = layer(x)
            x = F.relu(x)  # Adding a ReLU activation after each Conv1d layer
        return x
