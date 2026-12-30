"""The larger network: looks at the map at three scales, starts from the carried rain like the small one."""
import torch;from torch import nn;import numpy as np
CL=[.1,.5,1.2,2,6,13];TE=[(10*np.log10(c)+15)/40 for c in CL]
def ready(x,lead):
    """bytes -> network input; lead: minutes, one per sample"""
    x=x.float();s=torch.tensor([1/160]*5+[1/50]*3+[1/255]*4)[None,:,None,None];x=x*s;x[:,5:8]-=2.5
    return torch.cat([x,(lead.float()/60)[:,None,None,None].expand(-1,1,*x.shape[2:])],1)
class B(nn.Module):
    def __init__(s,i,o,d=1):
        super().__init__();s.a=nn.Conv2d(i,o,3,padding=d,dilation=d);s.b=nn.Conv2d(o,o,3,padding=1);s.r=nn.Conv2d(i,o,1) if i!=o else nn.Identity()
    def forward(s,x): return torch.relu(s.b(torch.relu(s.a(x)))+s.r(x))
class Big(nn.Module):
    def __init__(s,w=32,cin=13):
        super().__init__();s.i=nn.Conv2d(cin*4,w,3,padding=1);s.e1=B(w,w);s.e2=B(w,2*w);s.e3=B(2*w,3*w);s.m=B(3*w,3*w,2);s.d2=B(5*w,2*w);s.d1=B(3*w,w);s.o=nn.Conv2d(w,len(CL)*4,1)
        s.p=nn.AvgPool2d(2);s.u=nn.Upsample(scale_factor=2);s.sc=nn.Parameter(torch.tensor(20.));nn.init.zeros_(s.o.weight);nn.init.zeros_(s.o.bias)
    def forward(s,x):
        h,w=x.shape[2:];ph,pw=-h%8,-w%8;z=nn.functional.pad(x,(0,pw,0,ph));a=s.e1(torch.relu(s.i(nn.functional.pixel_unshuffle(z,2))));b=s.e2(s.p(a));c=s.m(s.e3(s.p(b)))
        b=s.d2(torch.cat([s.u(c),b],1));a=s.d1(torch.cat([s.u(b),a],1));o=nn.functional.pixel_shuffle(s.o(a),2)[:,:,:h,:w]
        return s.sc*(x[:,:1]-torch.tensor(TE,dtype=x.dtype)[None,:,None,None])+o
class Small(nn.Module):
    def __init__(s,w=32,cin=13):
        super().__init__();D=[1,2,4,8];s.c=nn.ModuleList([nn.Conv2d(cin if k==0 else w,w,3,padding=d,dilation=d) for k,d in enumerate(D)]);s.o=nn.Conv2d(w,len(CL),1);s.sc=nn.Parameter(torch.tensor(20.));nn.init.zeros_(s.o.weight);nn.init.zeros_(s.o.bias)
    def forward(s,x):
        h=x
        for c in s.c: h=torch.relu(c(h))
        return s.sc*(x[:,:1]-torch.tensor(TE,dtype=x.dtype)[None,:,None,None])+s.o(h)
