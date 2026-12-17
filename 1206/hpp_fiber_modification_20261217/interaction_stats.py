"""Linear interaction estimates, family-cluster uncertainty and joint tests.

All contrasts share the same sample. The null-score random sign test is
a sensitivity analysis treating whole families as independent clusters.
Use standardized exposure and modifier, never standardize their product.
"""
import study_io as io
import numpy as np
from scipy.stats import t, f
from paths import orthogonal, grouped, adjusted
from inventory import check


def fit(c, terms, y, g):
    n = len(y)
    nf = int(g.max())+1
    q = orthogonal(c)
    k = q.shape[1]+terms.shape[1]
    check(len(np.unique(g))==nf and nf>1 and n>k+1, "group support")
    x = terms-q@(q.T@terms)
    z = y-q@(q.T@y)
    w = np.linalg.pinv(x, rcond=1.e-10)
    check(np.allclose(w@x,np.eye(x.shape[1])), "aliased parameter")
    b = w@z
    e = z-x@b
    factor = np.sqrt(nf/(nf-1.)*(n-1.)/(n-k))
    u = grouped(w.T*e[:,None],g,nf)*factor
    return b,u,w,k,e


def interval(value, u):
    se = np.linalg.norm(u)
    check(np.isfinite(se) and se>1.e-14,"zero variance")
    df = len(u)-1
    width = t.ppf(.975,df)*se
    return dict(beta=float(value), se=float(se), p=float(2*t.sf(abs(value)/se,df)),
                ci=[float(value-width),float(value+width)])


def wald(b, u):
    r = len(b)
    v = u.T@u
    check(np.linalg.matrix_rank(v)==r, "singular contrast covariance")
    stat = float(b@np.linalg.solve(v,b))/r
    return dict(df=r, statistic=stat,p=float(f.sf(stat,r,len(u)-1)),beta=b.tolist())


def sign_test(g, w, null_residual, seed, draws):
    # Efficient scalar score with controls and both main effects removed.
    u = np.bincount(g,weights=w*null_residual)
    target = abs(u.sum())
    rng = np.random.default_rng(seed)
    count = 0
    for start in range(0,draws,256):
        signs = 2.*rng.integers(0,2,size=(min(256,draws-start),len(u)),dtype=np.int8)-1.
        count += int(np.count_nonzero(np.abs(signs@u)>=target-1.e-14))
    return float((count+1)/(draws+1))


def product(c,x,m,y,g, *,seed=98201,draws=0):
    terms = np.column_stack([x,m,x*m])
    b,u,w,k,e = fit(c,terms,y,g)
    r = interval(b[-1],u[:,-1])
    r.update(rank=int(k),x=float(b[0]),m=float(b[1]))
    levels = np.quantile(m,[.25,.75])
    for key,h in zip(("low","high"),levels):
        r[key] = dict(marker=float(h),**interval(b[0]+h*b[2],u[:,0]+h*u[:,2]))
    r["slope_gap"] = float((levels[1]-levels[0])*b[2])
    r["partial_r2"] = float((b[-1]**2/(w[-1]@w[-1]))/(e@e+b[-1]**2/(w[-1]@w[-1])))
    if draws:
        # The residual from omitting the product is e + b_z * residualized z.
        z = w[-1]/(w[-1]@w[-1])
        r.update(draws=draws,score_p=sign_test(g,w[-1],e+b[-1]*z,seed,draws))
    return r


def correct(rows, label, size=None):
    vals = adjusted([r["p"] for r in rows],size=size)
    for r,h in zip(rows,vals,strict=True):
        r[label]=float(h)
    return sum(h<.05 for h in vals)


def check_clock(items):
    if "change" in items:
        check(np.isclose(items["follow"]["beta"]-items["prior"]["beta"],items["change"]["beta"],
                         atol=1.e-9), "interaction change identity")
