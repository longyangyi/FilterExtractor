"""PF2 joint optimization in the app's RGB preview model."""
import numpy as np
from scipy.optimize import minimize
import engine as E

K = E._curve_knots()/255
I = np.eye(3)
LINE = np.tile(K, (3,1))
CHANNEL = np.arange(3)

def target(y, strength):
    # Shared first curve from the supplied Clear Magic Landscape PF2.
    # Avoid its red-only second curve and unknown higher order coefficients.
    ref = np.interp(y*255, [0,53,109,138,196,255], [0,14,64,119,206,255])/255
    return y + strength*(ref-y)

def stage(x,m,c):
    raw = x@m.T
    z = raw.clip(0,1)
    j = np.searchsorted(K,z).clip(1,11)
    width = K[j]-K[j-1]
    t = (z-K[j-1])/width
    lo = c[CHANNEL,j-1]
    d = c[CHANNEL,j]-lo
    def backward(g):
        h = g*(d/width)*((raw>=0)&(raw<=1))
        idx = j+12*CHANNEL
        def count(i,v):
            return np.bincount(i.ravel(),v.ravel(),minlength=36).reshape(3,12)
        return h@m, h.T@x, count(idx-1,g*(1-t))+count(idx,g*t)
    return lo+t*d, backward

def predict(x,p):
    m,c,n,d = p
    return stage(stage(x,m,c)[0],n,d)[0]

def quantize(p):
    return tuple(np.rint(a*s)/s for a,s in zip(p,[65536,255,65536,255]))

def optimize(x,y,p,dual,steps,penalty=.2):
    def pack(*arrays):
        return np.concatenate([a.ravel() for a in arrays])
    def unpack(v):
        return v[:9].reshape(3,3),v[9:45].reshape(3,12),v[45:54].reshape(3,3),v[54:].reshape(3,12)
    ramp = np.repeat(np.linspace(0,1,256 if penalty>1 else 129)[:,None],3,axis=1)
    inputs = np.vstack((x,ramp))
    def loss(v):
        m,c,n,d = unpack(v)
        z,b1 = stage(inputs,m,c)
        out,b2 = stage(z,n,d)
        err = out[:len(x)]-y
        cost = np.sum(err**2)/len(x)
        fall = np.minimum(np.diff(out[len(x):],axis=0),0)
        cost += penalty*np.sum(fall**2)
        ramp_grad = -2*penalty*np.diff(fall,axis=0,prepend=0.,append=0.)
        g,gn,gd = b2(np.vstack((2*err/len(x),ramp_grad)))
        _,gm,gc = b1(g)
        for a,grad in [(c,gc),(d,gd)]:
            # Penalize rough curves and reversals before hard projection.
            for order,w in [(2,.00025),(1,.25)]:
                diff = np.diff(a,n=order)
                if order==1: diff = np.minimum(diff,0)
                cost += w*np.sum(diff**2)
                grad += 2*w*diff @ np.diff(np.eye(12),n=order,axis=0)
        for a,grad in [(m,gm),(n,gn)]:
            cost += .00001*np.sum((a-I)**2)
            grad += .00002*(a-I)
        return cost,pack(gm,gc,gn,gd)
    limits = [(-2,2)]*9+[(0,1)]*36
    bounds = limits+(limits if dual else [(a,a) for a in pack(I,LINE)])
    r = minimize(loss,pack(*p),jac=True,bounds=bounds,method='L-BFGS-B',
                 options=dict(maxiter=steps,ftol=1e-11,gtol=1e-7,maxcor=5))
    m,c,n,d = unpack(r.x)
    return quantize((m,np.maximum.accumulate(c,1),n,np.maximum.accumulate(d,1)))

def fit(x,y,strength=.05,dual=True):
    goal = target(y,strength)
    idx = np.random.default_rng(42).choice(len(x),min(len(x),6500),replace=False)
    neutral = np.flatnonzero(np.ptp(x,axis=1)<.012)
    idx = np.r_[idx,np.tile(neutral,10)]
    a,b = x[idx],goal[idx]
    m = E.fit_matrix_only(x,goal).clip(-2,2)
    initial = quantize((m,LINE,I,LINE))
    single = optimize(a,b,initial,False,65)
    candidates = [initial,single]
    if dual:
        candidates.append(optimize(a,b,single,True,105))
    ramp = np.repeat(np.linspace(0,1,256)[:,None],3,axis=1)
    def reversal(p):
        return max(0.,-np.min(np.diff(predict(ramp,p) @ [.2126,.7152,.0722])))
    if dual and reversal(candidates[-1])>0:
        candidates.append(optimize(a,b,single,True,105,3.0))
        candidates.append(optimize(a,b,single,True,180,10.0))
    # Check the quantized result, since rounding may undo the ramp penalty.
    for m,c,n,d in candidates[2:]:
        if reversal((m,c,n,d)) > 1e-10:
            for alpha in (.01,.025,.05,.1,.2,.4):
                adjusted = quantize((m,c,n*(1-alpha)+I*alpha,d*(1-alpha)+LINE*alpha))
                if reversal(adjusted) <= 1e-10:
                    candidates.append(adjusted)
                    break
    return min(candidates,key=lambda p: (reversal(p)>1e-10,E._rmse255(predict(x,p),goal)))

def export(p,title):
    m,c,n,d = p
    return E.build_pf2(m,title,sharpness=4,curves=np.rint(c.T*255),
                       matrix2=n,curves2=np.rint(d.T*255))

def direct_lut(x,y):
    # Transport the residual to the ideal grid, then correct interpolation error.
    def grid(v):
        return v.reshape(33,33,33,3).transpose(1,2,0,3)
    lut = grid(E.CHART_INPUTS+y-x).clip(0,1)
    for _ in range(3):
        residual = y-E.apply_lut(x,lut)
        candidate = (lut+grid(residual)).clip(0,1)
        if E._rmse255(E.apply_lut(x,candidate),y)>=E._rmse255(E.apply_lut(x,lut),y):
            break
        lut = candidate
    return lut

def chart_jpeg():
    from io import BytesIO
    buffer = BytesIO()
    E.generate_chart().save(buffer,format="JPEG",quality=95,subsampling=0)
    return buffer.getvalue()


def original_chart():
    # Reproduce the JPEG used by the 1.0 export, including codec rounding.
    from io import BytesIO
    from PIL import Image
    with Image.open(BytesIO(chart_jpeg())) as original:
        return np.asarray(original,dtype=np.float64)/255


def chart_pair(graded):
    _,x = E.sample_chart(original_chart())
    _,y = E.sample_chart(graded)
    return x,y
