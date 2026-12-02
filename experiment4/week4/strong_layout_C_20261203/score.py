"""Score common intervals by subtracting disjoint excluded intervals from epoch prefix counts."""
import numpy as np

PAIRS = {"C-A": (2,0), "D-B": (3,1), "B-A": (1,0), "D-C": (3,2)}


def matrices(prefix, blocks, indices, arms, margin):
    n = prefix.shape[1]-1
    spans = np.concatenate([blocks[indices[a]] for a in arms],axis=1)
    order = spans[...,0].argsort(axis=1)
    lo = np.maximum(0,np.take_along_axis(spans[...,0],order,axis=1)-margin)
    hi = np.minimum(n,np.take_along_axis(spans[...,1],order,axis=1)+margin)
    end = np.maximum.accumulate(hi,axis=1)
    lo[:,1:] = np.maximum(lo[:,1:],end[:,:-1])
    hi = np.maximum(lo,hi)
    cm = []
    for a in arms:
        ids = indices[a]
        removed = (prefix[ids[:,None],hi] - prefix[ids[:,None],lo]).sum(1)
        cm.append(prefix[ids,-1] - removed)
    return np.stack(cm,axis=1).reshape(-1,len(arms),5,5)


def scores(cm):
    support = cm[:,0].sum(2)
    assert (cm >= 0).all() and np.array_equal(cm.sum(3),np.broadcast_to(support[:,None],cm.shape[:3]))
    tp = np.diagonal(cm,axis1=2,axis2=3)
    denominator = cm.sum(2)+cm.sum(3)
    f = 200*tp/np.maximum(denominator,1)
    valid = support.sum(1)>0
    present = support>0
    macro = f.mean(2)[valid]
    count = present.sum(0)
    class_f1 = np.divide((f*present[:,None]).sum(0),count,where=count>0,
                        out=np.full(f.shape[1:],np.nan))
    epochs = support.sum(1)
    stats = dict(total=len(cm),empty=int((~valid).sum()),missing=int((valid & ~present.all(1)).sum()),
                 median=float(np.median(epochs)),minimum=int(epochs.min()),valid_class=count.tolist(),
                 retained_hist=np.bincount(epochs).tolist(),truth_support=support.sum(0).tolist())
    only_present = ((f*present[:,None]).sum(2)[valid]/present.sum(1)[valid,None]).mean(0)
    return {"macro":macro.mean(0).tolist(),"present":only_present.tolist(),"class_f1":class_f1.tolist(),
            "mask":stats}, f


def evaluate(y, pred, intervals, b, fine, single_count, pilot):
    prefix = np.zeros((len(pred),len(y)+1,25),np.int16)
    codes = y[None]*5+pred
    np.cumsum(codes[...,None]==np.arange(25),axis=1,dtype=np.int16,out=prefix[:,1:])
    blocks = np.asarray([spans + [spans[-1]]*(3-len(spans)) for spans in intervals])
    a = np.arange(single_count)
    c = np.arange(single_count,single_count+40)
    d = single_count+40
    aa,cc = np.repeat(a,40),np.tile(c,single_count)
    indices = [aa,np.full_like(aa,b),cc,np.full_like(aa,d),np.full_like(aa,fine)]
    out = {}
    for margin in (0,30):
        cm = matrices(prefix,blocks,indices,range(4),margin)
        if pilot:
            rng = np.random.default_rng(20261202)
            for i in np.r_[0,len(aa)-1,rng.integers(len(aa),size=25)]:
                chosen = [j[i] for j in indices[:4]]
                if i==0:
                    chosen[0]=b
                keep = np.ones(len(y),bool)
                for j in chosen:
                    for lo,hi in intervals[j]:
                        keep[max(0,lo-margin):hi+margin] = False
                reference = np.array([np.bincount(code[keep],minlength=25).reshape(5,5) for code in codes[chosen]])
                if i==0:
                    check = matrices(prefix,blocks,[np.array([j]) for j in chosen],range(4),margin)[0]
                    assert np.array_equal(check[0],check[1])
                else:
                    check = cm[i]
                np.testing.assert_array_equal(check,reference)
        out[f"joint_{margin}"] = scores(cm)[0]
    out["fine"] = scores(matrices(prefix,blocks,indices,range(5),30))[0]
    for key,(first,second) in PAIRS.items():
        pair_ids = np.unique(np.stack([indices[first],indices[second]],axis=1),axis=0).T
        # Keep repeated C draws as separate indices, even when their starts coincide.
        out[key] = scores(matrices(prefix,blocks,pair_ids,(0,1),30))[0]
    own_ids = [np.arange(len(pred))]
    own, own_f = scores(matrices(prefix,blocks,own_ids,(0,),0))
    # Absolute performance uses each scheme's own labelled-block exclusion.
    own_macro = own_f[:,0].mean(1)
    out["own"] = [float(own_macro[a].mean()),float(own_macro[b]),float(own_macro[c].mean()),float(own_macro[d])]
    stage = np.array([sum((np.bincount(y[lo:hi],minlength=5) for lo,hi in spans),
                          start=np.zeros(5,int)) for spans in intervals])
    assert (stage.sum(1)==60).all()
    out["absolute_by_scheme"] = own_f[:,0].tolist()
    return out,stage
