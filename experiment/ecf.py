"""ECMWF fields for a moment (Israel time) on the 235 grid, normalised; None when that day is missing. Shared by training and by the check."""
import glob,os,sys,numpy as np;from datetime import datetime,timedelta
import nowcast as n0
LA,LO=np.array([29.5,30.5,31.5,32.5,33.5,34.5]),np.array([32.5,33.5,34.5,35.5,36.5])
NAMES='t2 rh2 cape tcwv t850 t700 t500 rh850 rh700 rh500 u850 v850 u700 v700 w700 rain'.split();H={}
q=np.linspace(n0.S,n0.N,4001);my=np.array([n0.merc_y(v) for v in q]);c=(np.arange(235)+.5)/235
lat=np.interp(n0.merc_y(n0.N)-c*(n0.merc_y(n0.N)-n0.merc_y(n0.S)),my,q);lon=n0.W+c*(n0.E-n0.W)
def W(x,g):
    i=np.clip(np.searchsorted(g,x)-1,0,len(g)-2);f=np.clip((x-g[i])/(g[i+1]-g[i]),0,1);w=np.zeros((len(x),len(g)),np.float32);w[np.arange(len(x)),i]=1-f;w[np.arange(len(x)),i+1]=f;return w
WY,WX=W(lat,LA),W(lon,LO)
def load(d):
    for p in sorted(glob.glob(d+'/*.npz')):
        z=np.load(p);v=dict(zip('t2 rh2 td cape tcwv ts t850 t700 t500 rh850 rh700 rh500 s850 d850 s700 d700 w700 rain'.split(),z['v'].transpose(1,0,2)))
        for l in('850','700'): a=np.radians(v['d'+l]);v['u'+l],v['v'+l]=-v['s'+l]*np.sin(a),-v['s'+l]*np.cos(a)
        v['cape']=np.sqrt(np.maximum(v['cape'],0));v['rain']=np.sqrt(np.maximum(v['rain'],0))
        a=np.stack([v[k] for k in NAMES],1).reshape(6,5,len(NAMES),-1)
        for j,t in enumerate(z['t']): H[datetime.fromisoformat(str(t))]=a[...,j]
    z=np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),'ec_norm.npz'));return z['m'],z['s']
def field(t,ms,y=slice(None),x=slice(None)):
    a=t.replace(minute=0);b=a+timedelta(hours=1)
    if a not in H or b not in H: return None
    f=(t-a).total_seconds()/3600;g=H[a]*(1-f)+H[b]*f
    if np.isnan(g).any(): return None
    return np.einsum('yi,ijk,xj->kyx',WY[y],((g-ms[0])/ms[1]).astype(np.float32),WX[x],optimize=True)
