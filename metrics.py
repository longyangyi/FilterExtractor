"""sRGB D65 to CIELAB and CIEDE2000 (unit parametric weights)."""
import numpy as np

def lab(rgb):
    v = np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
    xyz = v @ np.array([[.4124564,.2126729,.0193339],
                        [.3575761,.7151522,.1191920],
                        [.1804375,.0721750,.9503041]])
    t = xyz/[.95047,1,1.08883]
    d = 6/29
    x,y,z = np.moveaxis(np.where(t>d**3,np.cbrt(t),t/(3*d*d)+4/29),-1,0)
    return np.stack((116*y-16,500*(x-y),200*(y-z)),axis=-1)

def delta_e(a,b):
    L,A,B = np.moveaxis(a,-1,0)
    l,u,v = np.moveaxis(b,-1,0)
    def factor(c):
        return np.sqrt(c**7/(c**7+25**7))
    scale = 1+.5*(1-factor((np.hypot(A,B)+np.hypot(u,v))/2))
    A,u = A*scale,u*scale
    C,c = np.hypot(A,B),np.hypot(u,v)
    H,h = np.arctan2(B,A)%(2*np.pi),np.arctan2(v,u)%(2*np.pi)
    zero = C*c==0
    diff = h-H
    dh = np.where(zero,0,np.where(abs(diff)<=np.pi,diff,diff-np.sign(diff)*2*np.pi))
    angle = np.where(zero,H+h,np.where(abs(diff)<=np.pi,(H+h)/2,((H+h)/2+np.pi)%(2*np.pi)))
    t = (1-.17*np.cos(angle-np.pi/6)+.24*np.cos(2*angle)
         +.32*np.cos(3*angle+np.deg2rad(6))-.20*np.cos(4*angle-np.deg2rad(63)))
    m = ((L+l)/2-50)**2
    k = (C+c)/2
    dl = (l-L)/(1+.015*m/np.sqrt(20+m))
    dc = (c-C)/(1+.045*k)
    dH = 2*np.sqrt(c*C)*np.sin(dh/2)/(1+.015*k*t)
    rt = -2*factor(k)*np.sin(np.pi/3*np.exp(-((np.rad2deg(angle)-275)/25)**2))
    return np.sqrt(dl**2+dc**2+dH**2+rt*dc*dH)

def summary(pred,goal):
    de = delta_e(lab(pred),lab(goal))
    return f"ΔE00 均值 {de.mean():.2f} · P95 {np.percentile(de,95):.2f}"

def replica_percent(original, target, rendered):
    """Fraction of mean chart CIEDE2000 error removed, in percent."""
    goal = lab(target)
    before = delta_e(lab(original),goal).mean()
    after = delta_e(lab(rendered),goal).mean()
    if before < 1e-8:
        return "100%" if after < 1e-8 else "—"
    if after < 1e-8:
        return "100%"
    score = np.clip(100*(1-after/before),0,99.9)
    return f"{score:.1f}%"
