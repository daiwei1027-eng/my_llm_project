import torch
import torch.nn as nn

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        var = x.pow(2).mean(-1, keepdim=True)
        norm_x = x * torch.rsqrt(var + self.eps)
        return norm_x * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_hidden):
        super().__init__()
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.layer1 = nn.Sequential(nn.Linear(d_model, d_hidden), nn.SiLU())
        self.layer2 = nn.Sequential(nn.Linear(d_model, d_hidden))
        self.layer3 = nn.Sequential(nn.Linear(d_hidden, d_model))

    def forward(self, x):
        output_layer1 = self.layer1(x)
        output_layer2 = self.layer2(x)
        return self.layer3(output_layer1 * output_layer2)