import numpy as np,engine as e,replica as r,tempfile
x=np.rint(e.CHART_INPUTS*255)/255
u=np.random.default_rng(71).random((30000,3))
gray=np.repeat(np.linspace(0,1,256)[:,None],3,axis=1)
def mono(v):
    return (v@np.array([.2126,.7152,.0722]))[:,None]*np.ones(3)
cases={'identity':lambda v:v,'mono':mono,'lift':lambda v:.12+.84*v**1.3,
       'tint':lambda v:v*[.95,.9,.8]+[.03,.05,.12],
       'sat':lambda v:np.clip(1.5*v-.5*mono(v),0,1),
       'gamma':lambda v:v**.7,'split':lambda v:v**[1.2,1,.85]}
for name,fn in cases.items():
    y=fn(x)
    p=r.fit(x,y,0)
    with tempfile.NamedTemporaryFile() as f:
        raw=r.export(p,name)
        assert e.verify_profile(raw)
        f.write(raw);f.flush()
        h=e.load_profile_transform(f.name)
        assert np.max(abs(h(u)-r.predict(u,p)))<1e-6
        err=e._rmse255(h(u),fn(u))
        assert err < 1, (name,err)
        print(name,round(err,3),round(e._rmse255(h(gray),fn(gray)),3),np.min(np.diff(h(gray),axis=0)))
