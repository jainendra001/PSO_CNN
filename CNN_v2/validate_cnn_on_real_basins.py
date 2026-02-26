#!/usr/bin/env python3
# ============================================================================
# FILE : CNN_v2/validate_cnn_on_real_basins.py
# PURPOSE : Compare CNN v1 vs v2 against traditional threshold for
#           Godavari and Sayula basins.
# USAGE  : python validate_cnn_on_real_basins.py
# ============================================================================
import numpy as np, os, sys, pickle, warnings
warnings.filterwarnings('ignore')
_trapz = getattr(np, 'trapezoid', None) or np.trapz

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
CNN_DIR     = os.path.dirname(SCRIPT_DIR)
PARENT_DIR  = os.path.dirname(CNN_DIR)
sys.path.insert(0, CNN_DIR); sys.path.insert(0, PARENT_DIR)

try:
    import tensorflow as tf
    from tensorflow import keras
except ImportError:
    print("ERROR: TensorFlow not installed"); sys.exit(1)

BASINS = {
    'Godavari': os.path.join(PARENT_DIR, 'gravity_anomaly_Zhou2012_3a.dat'),
    'Sayula'  : os.path.join(PARENT_DIR, 'gravity_anomaly_sayula.dat'),
}

def load_model_scaler(mp, sp):
    if not (os.path.exists(mp) and os.path.exists(sp)): return None,None,None
    try:
        m = keras.models.load_model(mp, compile=False)
        with open(sp,'rb') as f: s=pickle.load(f)
        return m, s['scaler_X'], s['scaler_y']
    except Exception as e:
        print(f"  WARNING: {e}"); return None,None,None

def to60(sig):
    if len(sig)==60: return sig.copy()
    return np.interp(np.linspace(0,1,60), np.linspace(0,1,len(sig)), sig)

def cnn_predict(g60, m, sX, sy):
    x = sX.transform(g60.reshape(1,-1)).reshape(1,60,1)
    y = sy.inverse_transform(m.predict(x,verbose=0)).flatten()[0]
    return int(np.clip(round(y),1,30))

def traditional_n(g):
    gd = np.concatenate([g, np.flipud(g[:-1])])
    TT = np.arange(1,len(gd)+1); ll=TT[-1]-TT[0]
    vv=np.zeros(101)
    for j in range(1,101):
        aa=(1/ll)*_trapz(gd*np.cos(j*np.pi*TT/ll),TT)
        bb=(1/ll)*_trapz(gd*np.sin(j*np.pi*TT/ll),TT)
        vv[j]=np.sqrt(aa**2+bb**2)
    vv[0]=abs((1/ll)*_trapz(gd,TT))
    vv/=max(vv.max(),1e-10)
    idx=np.where(vv>1e-2)[0]
    return int(np.clip(len(idx) if len(idx)>0 else 1,1,30))

def main():
    print("\n"+"="*65)
    print("  CNN v1 vs v2 — REAL BASIN VALIDATION")
    print("="*65)

    m1,sX1,sy1 = load_model_scaler(
        os.path.join(CNN_DIR,'trained_cnn_model_60.h5'),
        os.path.join(CNN_DIR,'model_scalers_60.pkl'))
    m2,sX2,sy2 = load_model_scaler(
        os.path.join(SCRIPT_DIR,'trained_cnn_model_v2.h5'),
        os.path.join(SCRIPT_DIR,'model_scalers_v2.pkl'))

    print(f"  v1: {'Loaded' if m1 else 'NOT FOUND'}")
    print(f"  v2: {'Loaded' if m2 else 'NOT FOUND — run train_cnn_model_v2.py first'}")

    print(f"\n  {'Basin':<12} {'Trad-n':>8} {'v1-n':>8} {'v2-n':>8}"
          f"  {'v1 err':>7} {'v2 err':>7}  {'v2 pass?':>9}")
    print("  "+"-"*62)

    all_pass = True
    for name, path in BASINS.items():
        if not os.path.exists(path):
            print(f"  {name:<12}  MISSING DATA FILE"); continue
        g = np.loadtxt(path)
        g60 = to60(g)
        nt = traditional_n(g)
        n1 = cnn_predict(g60,m1,sX1,sy1) if m1 else None
        n2 = cnn_predict(g60,m2,sX2,sy2) if m2 else None
        e1 = f'{n1-nt:+d}' if n1 else '—'
        e2 = f'{n2-nt:+d}' if n2 else '—'
        ok = '✓ PASS' if (n2 and abs(n2-nt)<=1) else ('— N/A' if not n2 else '✗ FAIL')
        if n2 and abs(n2-nt)>1: all_pass=False
        s1 = str(n1) if n1 else '—'; s2 = str(n2) if n2 else '—'
        print(f"  {name:<12} {nt:>8} {s1:>8} {s2:>8}  {e1:>7} {e2:>7}  {ok:>9}")
        # PSO param count context
        if n2:
            print(f"    → Trad params={2*nt+1}  v2 params={2*n2+1}  "
                  f"delta={2*n2+1-(2*nt+1):+d}")

    print("  "+"-"*62)
    print(f"\n  VERDICT: {'✓ v2 ready to integrate!' if all_pass else '✗ Retrain needed'}")
    print("  (Pass = v2 within ±1 of traditional-n for all basins)")
    print("="*65+"\n")

if __name__=='__main__': main()
