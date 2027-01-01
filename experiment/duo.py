"""One network, two answers: the raw radar later and the IMS composite later (6 classes each). Input: the 13 channels of net.Small,
the newest composite already out (carried with the rain), and whether there was one."""
import torch; from torch import nn; import numpy as np
from net import TE
TE2 = [(10 * np.log10(c) + 15) / 40 for c in (.1, .15, .35, .8, 2, 5)]
class Duo(nn.Module):
    def __init__(s, w=32, cin=15):
        super().__init__(); s.c = nn.ModuleList([nn.Conv2d(cin if k == 0 else w, w, 3, padding=d, dilation=d) for k, d in enumerate([1, 2, 4, 8])]); s.o = nn.Conv2d(w, 12, 1); s.sc = nn.Parameter(torch.full((2,), 20.))
    def forward(s, x):
        h = x
        for c in s.c: h = torch.relu(c(h))
        k = lambda T: torch.tensor(T, dtype=x.dtype)[None, :, None, None]
        return torch.cat([s.sc[0] * (x[:, :1] - k(TE)), s.sc[1] * (x[:, :1] - k(TE2))], 1) + s.o(h)
