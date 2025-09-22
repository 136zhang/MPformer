import torch
import torch.nn as nn
import math

#定义（位置嵌入类）实现
class LearnedPositionalEncoding(nn.Embedding):
    def __init__(self,d_model, dropout = 0.1,max_len = 500):#d_model ：嵌入维度（用多少维度表示一个符号）  dropout：正则化损失率
        super().__init__(max_len, d_model)
        self.dropout = nn.Dropout(p = dropout)

    def forward(self, x):#forward函数可以直接通过类名调用，不用实例化
        weight = self.weight.data.unsqueeze(1) #在第二个维度（即维度序号为1）前增加一个维度
        x = x + weight[:x.size(0),:]
        return self.dropout(x)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=500):#max_len：每个句子的最大长度
        super(PositionalEncoding, self).__init__()
        #实例化nn中预定义的dropout层，并将dropout传入其中获取对象
        self.dropout = nn.Dropout(p=dropout)
        # 初始化一个位置编码矩阵，是一个零矩阵，大小为max_len x d_model
        pe = torch.zeros(max_len, d_model)
        #初始化一个绝对位置矩阵，词汇的绝对位置就是用它的索引去表示，所以首先使用arange方法获得一个连续自然数向量，然后在使用unsqueeze的方法
        #扩展向量维度，又因为参数是1，代表矩阵拓展的位置，会使向量变成一个max_lenx1的矩阵
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        #绝对位置矩阵初始化之后，接下来考虑就是如何将这些位置信息加入到位置编码矩阵中
        #思路就是先将max_lenx1的绝对位置矩阵变换成max_lenxd_model形状，然后覆盖原来的初始位置编码矩阵即可
        #要想做这种变换就需要一个1xd_model形状的变换矩阵div_term，我们对这个变换矩阵的要求除了形状之外
        #还希望它能够将自然数的绝对位置编码缩放成足够小的数字，有助于在之后的梯度下降过程中更快的收敛
        #首先使用arange获得一个自然数矩阵，这里添加了一个跳跃，只初始化了一半即1xd_model/2的矩阵。
        #其实并不是一半，而是初始化了两次，每次初始化的变换矩阵会做不同的处理，把这两个矩阵分别填充在位置编码矩阵的偶数和奇数位置上
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))#缩小数字，更快收敛
        #pe[:,0::2]：所有行从0开始在标记为偶数列用sin赋值
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        #得到最终的pe位置编码矩阵，pe此时是二维矩阵，要想和embedding输出相加还需要扩展维度
        pe = pe.unsqueeze(0).transpose(0, 1)
        #最后把pe位置编码矩阵注册成模型的buffer
        #buffer的含义：认为是对模型效果有帮助的，但是却不是模型结构中超参数或者参数，不需要随着优化更新
        self.register_buffer('pe', pe)
    def forward(self, x):#x代表文本序列的词嵌入表示,输入x是embedding层的输出的张量，形状是2x4x512  三维
        #在相加之前对pe做一些是适配工作，将这个三维张量的第一维也就是句子最大长度的那一维将切片到与输入的x的第二维相同
        #因为我们默认的max_len的长度可能过大，所以进行张量适配
        x = x + self.pe[:x.size(0), :]
        return self.dropout(x)


class TemproalEmbedding(nn.Module):#时间嵌入
    def __init__(self, in_dim, layers=1, dropout = .1):
        super(TemproalEmbedding, self).__init__()
        self.rnn = nn.LSTM(input_size=in_dim,hidden_size=in_dim,num_layers=layers,dropout=dropout)

    def forward(self, input):
        ori_shape = input.shape
        x = input.permute(3, 0, 2, 1)
        x = x.reshape(ori_shape[3], ori_shape[0] * ori_shape[2], ori_shape[1])
        x,_ = self.rnn(x)
        x = x.reshape(ori_shape[3], ori_shape[0], ori_shape[2], ori_shape[1])
        x = x.permute(1, 3, 2, 0)
        return x



class TrafficTransformer(nn.Module):#模型
    def __init__(self,in_dim,layers=1,dropout=.1,heads=8):
        super().__init__()
        self.heads = heads
        self.pos = PositionalEncoding(in_dim,dropout=dropout)
        self.lpos = LearnedPositionalEncoding(in_dim, dropout=dropout)
        self.trans = nn.Transformer(in_dim, heads, layers, layers, in_dim*4, dropout=dropout)

    def forward(self,input, mask):
        x = input.permute(1,0,2) #(207,4,64)
        x = self.pos(x)
        #print(x.size())=(207,4,64)
        x = self.lpos(x)
        x = self.trans(x,x,tgt_mask=mask)
        return x.permute(1,0,2)

    
    def _gen_mask(self,input):
        l = input.shape[1]
        mask = torch.eye(l)
        mask = mask.bool()#(207,207)
        return mask

class ttnet(nn.Module): #traffic transformer net
    def __init__(self, dropout=0.1, supports=None, in_dim=2, out_dim=12, hid_dim=32, layers=6):
        super(ttnet, self).__init__()
        self.start_conv = nn.Conv2d(in_channels=in_dim,
                                    out_channels=hid_dim,
                                    kernel_size=(1, 1))
        self.start_embedding = TemproalEmbedding(hid_dim, layers=3, dropout=dropout)
        self.end_conv = nn.Linear(hid_dim, out_dim)
        self.network = TrafficTransformer(in_dim=hid_dim, layers=layers, dropout=dropout)

        mask0 = supports[0].detach()
        mask1 = supports[1].detach()
        mask = mask0 + mask1
        out = 0
        for i in range(1, 7):
            out += mask ** i
        self.mask = out == 0


    def forward(self, input):
        x = self.start_conv(input)
        x = self.start_embedding(x)[..., -1]
        x = x.transpose(1, 2)
        x = self.network(x, self.mask)
        x = self.end_conv(x)
        return x.transpose(1,2).unsqueeze(-1)
