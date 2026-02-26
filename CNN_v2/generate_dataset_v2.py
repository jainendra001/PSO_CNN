#!/usr/bin/env python3
# ============================================================================
# FILE : CNN_v2/generate_dataset_v2.py
# PURPOSE : Generate improved training dataset for CNN Fourier coefficient
#           predictor (v2).
# USAGE  : python generate_dataset_v2.py          (100k samples)
#          python generate_dataset_v2.py --test    (500-sample sanity check)
# ============================================================================

import numpy as np
import time, os, sys, argparse
from datetime import datetime

# NumPy 2.x renamed trapz → trapezoid
_trapz = getattr(np, 'trapezoid', None) or np.trapz

PARENT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PARENT_DIR)

try:
    from lgwt import lgwt
    from poly_gravity import poly_gravity
    from poly_gravityrho import poly_gravityrho
except ImportError as e:
    print(f"ERROR: {e}\nEnsure lgwt.py, poly_gravity.py, poly_gravityrho.py are in:\n  {PARENT_DIR}")
    sys.exit(1)

# ============================================================================
# CONSTANTS
# ============================================================================
N_OBS          = 60
N_FOURIER_MAX  = 100
FOURIER_THRESH = 1e-2
N_CAP          = 30
DEPTH_MIN      = 0.0
DEPTH_MAX      = 8000.0    # max(Godavari 2963m, Sayula 993m) + 5000m
WIDTH_MIN      = 2_000.0   # 10% of Sayula (14.5km) ≈ 1.5km → 2km
WIDTH_MAX      = 47_000.0  # Godavari (37km) + 10km
TIER_WEIGHTS   = [0.50, 0.30, 0.20]   # simple / intermediate / complex

# ============================================================================
# BASIN SHAPE GENERATORS
# ============================================================================

def _peaks(n):
    x = np.linspace(-3, 3, n); y = np.linspace(-3, 3, n)
    X, Y = np.meshgrid(x, y)
    return (3*(1-X)**2*np.exp(-X**2-(Y+1)**2)
            - 10*(X/5-X**3-Y**5)*np.exp(-X**2-Y**2)
            - (1/3)*np.exp(-(X+1)**2-Y**2))

def shape_peaks_simple(rng, max_depth):
    Z = _peaks(100)
    row = rng.integers(10, 90); start = rng.integers(0, 40)
    seg = np.abs(Z[row, start:start+60])
    seg = np.interp(np.linspace(0,1,N_OBS), np.linspace(0,1,len(seg)), seg)
    seg -= seg.min()
    scale = rng.uniform(0.03, 0.25) * max_depth / (seg.max()+1e-9)
    return np.clip(seg*scale + rng.uniform(50, 300), DEPTH_MIN, max_depth)

def shape_peaks_complex(rng, max_depth):
    Z = _peaks(200)
    row = rng.integers(20, 180); start = rng.integers(0, 73)
    seg = np.abs(Z[row, start:min(start+127, 200)])
    seg = np.interp(np.linspace(0,1,N_OBS), np.linspace(0,1,len(seg)), seg)
    seg -= seg.min()
    scale = rng.uniform(0.2, 0.7) * max_depth / (seg.max()+1e-9)
    return np.clip(seg*scale + rng.uniform(100, 800), DEPTH_MIN, max_depth)

def shape_gaussian(rng, max_depth, tier):
    x = np.linspace(0,1,N_OBS); depth = np.zeros(N_OBS)
    n_bells = 1 if tier=='simple' else rng.integers(1,4)
    for _ in range(n_bells):
        amp = rng.uniform(0.1, 0.6)*max_depth
        mu  = rng.uniform(0.15, 0.85)
        sig = rng.uniform(0.05, 0.35) if tier=='simple' else rng.uniform(0.02, 0.20)
        depth += amp*np.exp(-0.5*((x-mu)/sig)**2)
    return np.clip(depth + rng.uniform(50, 500), DEPTH_MIN, max_depth)

def shape_asymmetric(rng, max_depth):
    x = np.linspace(0,1,N_OBS)
    mu = rng.uniform(0.3, 0.7); amp = rng.uniform(0.15, 0.8)*max_depth
    sl = rng.uniform(0.05, 0.20); sr = rng.uniform(0.15, 0.45)
    depth = np.where(x<mu,
                     amp*np.exp(-0.5*((x-mu)/sl)**2),
                     amp*np.exp(-0.5*((x-mu)/sr)**2))
    return np.clip(depth + rng.uniform(50, 500), DEPTH_MIN, max_depth)

def shape_multi_trough(rng, max_depth):
    x = np.linspace(0,1,N_OBS); depth = np.zeros(N_OBS)
    n_t = rng.integers(2,4)
    for mu in sorted(rng.uniform(0.1, 0.9, n_t)):
        amp = rng.uniform(0.1, 0.5)*max_depth; sig = rng.uniform(0.03, 0.15)
        depth += amp*np.exp(-0.5*((x-mu)/sig)**2)
    return np.clip(depth + rng.uniform(100, 600), DEPTH_MIN, max_depth)

def pick_basin_shape(rng, tier, max_depth):
    if tier == 'simple':
        c = rng.integers(0,3)
        if c==0: return shape_peaks_simple(rng, max_depth)
        if c==1: return shape_gaussian(rng, max_depth, 'simple')
        return shape_asymmetric(rng, max_depth)
    elif tier == 'intermediate':
        c = rng.integers(0,4)
        if c==0: return shape_peaks_simple(rng, max_depth)
        if c==1: return shape_gaussian(rng, max_depth, 'intermediate')
        if c==2: return shape_asymmetric(rng, max_depth)
        return shape_peaks_complex(rng, max_depth)
    else:  # complex
        c = rng.integers(0,3)
        if c==0: return shape_peaks_complex(rng, max_depth)
        if c==1: return shape_multi_trough(rng, max_depth)
        return shape_gaussian(rng, max_depth, 'complex')

# ============================================================================
# DENSITY FAMILIES — generalized, randomized params (NOT exact real-basin)
# ============================================================================

def density_fixed(rng):
    return rng.uniform(-900, -700), 'fixed'

def density_exponential(rng):
    A = rng.uniform(-0.50, -0.30); B = rng.uniform(-0.50, -0.30)
    k = rng.uniform(2e-4, 8e-4)
    return lambda z: (A + B*np.exp(-k*z))*1000, 'exponential'

def density_polynomial(rng):
    a0 = rng.uniform(-1.00, -0.50); a1 = rng.uniform(0.50, 1.00)
    a2 = rng.uniform(-0.35, -0.15)
    return lambda z: (a0 + a1*(z*1e-3) + a2*(z*1e-3)**2)*1000, 'polynomial'

def density_sigmoid(rng):
    rs = rng.uniform(-0.50, -0.20); rd = rng.uniform(-0.90, -0.60)
    z0 = rng.uniform(500, 3000)
    return lambda z: (rs*(1-np.tanh(z/z0)) + rd*np.tanh(z/z0))*1000, 'sigmoid'

def pick_density(rng):
    c = rng.integers(0,4)
    if c==0: return density_fixed(rng)
    if c==1: return density_exponential(rng)
    if c==2: return density_polynomial(rng)
    return density_sigmoid(rng)

# ============================================================================
# FOURIER n COMPUTATION — exact same logic as PSO code
# ============================================================================

def compute_n(gravity):
    gravdata = np.concatenate([gravity, np.flipud(gravity[:-1])])
    TT = np.arange(1, len(gravdata)+1); ll = TT[-1]-TT[0]
    vvgrv = np.zeros(N_FOURIER_MAX+1)
    for j in range(1, N_FOURIER_MAX+1):
        aa = (1/ll)*_trapz(gravdata*np.cos(j*np.pi*TT/ll), TT)
        bb = (1/ll)*_trapz(gravdata*np.sin(j*np.pi*TT/ll), TT)
        vvgrv[j] = np.sqrt(aa**2+bb**2)
    vvgrv[0] = abs((1/ll)*_trapz(gravdata, TT))
    mx = vvgrv.max()
    if mx < 1e-10: return 1
    vvgrv /= mx
    idx = np.where(vvgrv > FOURIER_THRESH)[0]
    return int(np.clip(len(idx) if len(idx)>0 else 1, 1, N_CAP))

# ============================================================================
# SAMPLE GENERATOR
# ============================================================================

def generate_sample(rng, tleg, cleg, tier):
    L     = rng.uniform(WIDTH_MIN, WIDTH_MAX)
    xobs  = np.linspace(0, L, N_OBS)
    scale = rng.uniform(0.15, 0.90)*DEPTH_MAX
    depth = pick_basin_shape(rng, tier, scale)
    if depth.max() < 10 or depth.min() < 0: return None

    zobs = 0.0
    xx1  = np.concatenate([xobs, [xobs[-1], 0.0]])
    yy1  = np.concatenate([depth, [0.0, 0.0]])
    density_val, dtype = pick_density(rng)

    try:
        if isinstance(density_val, (int, float)):
            g = poly_gravity(xobs, zobs, xx1, yy1, density_val, tleg, cleg)
        else:
            g = poly_gravityrho(xobs, zobs, xx1, yy1, density_val, tleg, cleg)
    except Exception:
        return None

    if not np.all(np.isfinite(g)) or np.max(np.abs(g)) < 1e-10: return None

    noisy = rng.random() < 0.5
    if noisy:
        g = g + rng.normal(0, rng.uniform(0.1, 1.0), N_OBS)

    n = compute_n(g)
    return g.astype(np.float32), n, tier, dtype, noisy

# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--test',    action='store_true', help='Quick 500-sample test')
    parser.add_argument('--samples', type=int, default=100_000)
    parser.add_argument('--seed',    type=int, default=42)
    args = parser.parse_args()

    N   = 500 if args.test else args.samples
    OUT = os.path.join(os.path.dirname(__file__),
                       'gravity_dataset_v2_test.npz' if args.test
                       else 'gravity_dataset_v2.npz')
    rng = np.random.default_rng(args.seed)
    tleg, cleg = lgwt(10, 0, 1)

    nc   = [int(N*TIER_WEIGHTS[0]), int(N*TIER_WEIGHTS[1]),
            N - int(N*TIER_WEIGHTS[0]) - int(N*TIER_WEIGHTS[1])]
    tlist = ['simple']*nc[0] + ['intermediate']*nc[1] + ['complex']*nc[2]
    rng.shuffle(tlist)

    print(f"\n{'='*60}")
    print(f"  CNN v2 Dataset  |  {N:,} samples  |  {datetime.now().strftime('%H:%M:%S')}")
    print(f"  Simple {nc[0]}  Intermediate {nc[1]}  Complex {nc[2]}")
    print(f"  Depth 0–{DEPTH_MAX:.0f}m  Width {WIDTH_MIN/1e3:.0f}–{WIDTH_MAX/1e3:.0f}km")
    print(f"{'='*60}\n")

    X_l=[]; y_l=[]; t_l=[]; d_l=[]; n_l=[]
    done=0; att=0; skip=0; t0=time.time()

    while done < N:
        r = generate_sample(rng, tleg, cleg, tlist[done])
        att += 1
        if r is None: skip += 1; continue
        g, n, ti, dt, ns = r
        X_l.append(g); y_l.append(n); t_l.append(ti); d_l.append(dt); n_l.append(ns)
        done += 1
        if done % max(1, N//20) == 0:
            el=time.time()-t0; rate=done/el; eta=(N-done)/rate
            print(f"  {100*done/N:5.1f}% | {done:>7,}/{N} | {rate:.0f}/s | ETA {eta/60:.1f}m | skip={skip}", flush=True)

    X = np.array(X_l, dtype=np.float32)
    y = np.array(y_l, dtype=np.int32)
    el = time.time()-t0

    uniq, cnt = np.unique(y, return_counts=True)
    print(f"\n{'='*60}")
    print(f"  DONE in {el/60:.2f} min | skip rate {100*skip/(att+1e-9):.1f}%")
    print(f"  X:{X.shape}  y:{y.min()}–{y.max()}  mean={y.mean():.2f}  std={y.std():.2f}")
    print(f"  n distribution: { {int(nv):int(nc) for nv,nc in zip(uniq[:10],cnt[:10])} } ...")
    from collections import Counter
    print(f"  Density: {dict(Counter(d_l))}")
    print(f"  Tiers:   {dict(Counter(t_l))}")
    print(f"  Noisy:   {sum(n_l)}/{len(n_l)} ({100*sum(n_l)/len(n_l):.1f}%)")

    np.savez_compressed(OUT, X=X, y=y,
        n_obs=60, n_samples=done,
        tiers=np.array(t_l), density_types=np.array(d_l),
        noisy=np.array(n_l, dtype=bool),
        depth_min=DEPTH_MIN, depth_max=DEPTH_MAX,
        width_min=WIDTH_MIN, width_max=WIDTH_MAX,
        tier_weights=np.array(TIER_WEIGHTS),
        timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S'), seed=args.seed)
    mb = os.path.getsize(OUT)/1e6
    print(f"  Saved: {OUT} ({mb:.1f} MB)")
    print(f"{'='*60}\n")

if __name__ == '__main__':
    main()
