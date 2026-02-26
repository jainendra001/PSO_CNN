#!/usr/bin/env python3
# ============================================================================
# FILE : CNN_v2/train_cnn_model_v2.py
# USAGE: python train_cnn_model_v2.py
# ============================================================================
import numpy as np, matplotlib.pyplot as plt
import os, sys, time, json, pickle
from datetime import datetime
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SCRIPT_DIR   = os.path.dirname(os.path.abspath(__file__))
DATASET_FILE = os.path.join(SCRIPT_DIR, 'gravity_dataset_v2.npz')
print(f"TensorFlow {tf.__version__}")

# ── Architecture (same capacity as v1, Huber loss for robustness) ────────────
def build_model(n=60):
    m = models.Sequential([
        layers.Input(shape=(n,1)),
        layers.Conv1D(64, 5, activation='relu', padding='same'),
        layers.BatchNormalization(), layers.MaxPooling1D(2), layers.Dropout(0.2),
        layers.Conv1D(128, 5, activation='relu', padding='same'),
        layers.BatchNormalization(), layers.MaxPooling1D(2), layers.Dropout(0.2),
        layers.Conv1D(256, 3, activation='relu', padding='same'),
        layers.BatchNormalization(), layers.MaxPooling1D(2), layers.Dropout(0.3),
        layers.Conv1D(128, 3, activation='relu', padding='same'),
        layers.BatchNormalization(), layers.GlobalAveragePooling1D(),
        layers.Dense(256, activation='relu'), layers.BatchNormalization(), layers.Dropout(0.4),
        layers.Dense(128, activation='relu'), layers.BatchNormalization(), layers.Dropout(0.3),
        layers.Dense(64,  activation='relu'), layers.Dropout(0.2),
        layers.Dense(1, activation='linear')
    ])
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss='huber', metrics=['mae'])
    return m

# ── Load ─────────────────────────────────────────────────────────────────────
def load():
    if not os.path.exists(DATASET_FILE):
        print(f"ERROR: {DATASET_FILE} not found. Run generate_dataset_v2.py first.")
        sys.exit(1)
    d = np.load(DATASET_FILE, allow_pickle=True)
    X, y = d['X'].astype(np.float32), d['y'].astype(np.float32)
    print(f"Loaded: X{X.shape}  y range {int(y.min())}–{int(y.max())}  mean={y.mean():.2f}")
    return X, y

# ── Prepare ──────────────────────────────────────────────────────────────────
def prepare(X, y, seed=42):
    Xt, Xte, yt, yte = train_test_split(X, y, test_size=0.15, random_state=seed)
    Xtr, Xv, ytr, yv = train_test_split(Xt, yt, test_size=0.15/0.85, random_state=seed)
    sX = StandardScaler()
    Xtr = sX.fit_transform(Xtr).reshape(-1,60,1)
    Xv  = sX.transform(Xv).reshape(-1,60,1)
    Xte = sX.transform(Xte).reshape(-1,60,1)
    sy = StandardScaler()
    ytr = sy.fit_transform(ytr.reshape(-1,1)).flatten()
    yv  = sy.transform(yv.reshape(-1,1)).flatten()
    yte_s = sy.transform(yte.reshape(-1,1)).flatten()
    print(f"Split — Train:{len(Xtr):,}  Val:{len(Xv):,}  Test:{len(Xte):,}")
    return Xtr,ytr,Xv,yv,Xte,yte_s,sX,sy,yte

# ── Train ────────────────────────────────────────────────────────────────────
def train(model, Xtr, ytr, Xv, yv):
    cbs = [
        EarlyStopping(monitor='val_loss', patience=30, restore_best_weights=True, verbose=1),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=12, min_lr=1e-7, verbose=1),
        ModelCheckpoint(os.path.join(SCRIPT_DIR,'best_cnn_model_v2.h5'),
                        monitor='val_loss', save_best_only=True, verbose=0)
    ]
    t0 = time.time()
    h = model.fit(Xtr,ytr, validation_data=(Xv,yv),
                  epochs=300, batch_size=64, callbacks=cbs, verbose=1)
    print(f"\nDone in {(time.time()-t0)/60:.1f} min  best_val_loss={min(h.history['val_loss']):.4f}")
    return h

# ── Evaluate ─────────────────────────────────────────────────────────────────
def evaluate(model, Xte, yte_orig, sy):
    yp = sy.inverse_transform(model.predict(Xte, verbose=0)).flatten()
    yp_i = np.clip(np.round(yp), 1, 30).astype(int)
    yt = yte_orig.astype(int)
    mae  = np.mean(np.abs(yt-yp_i))
    rmse = np.sqrt(np.mean((yt-yp_i)**2))
    a0 = np.mean(yt==yp_i)*100; a1 = np.mean(np.abs(yt-yp_i)<=1)*100
    a2 = np.mean(np.abs(yt-yp_i)<=2)*100
    print(f"\n── Test Metrics ──────────────────")
    print(f"  MAE={mae:.3f}  RMSE={rmse:.3f}")
    print(f"  Perfect={a0:.1f}%  ±1={a1:.1f}%  ±2={a2:.1f}%")
    return dict(MAE=mae,RMSE=rmse,Accuracy_Perfect=a0,**{'Accuracy_±1':a1,'Accuracy_±2':a2}), yt, yp_i

# ── Plots ────────────────────────────────────────────────────────────────────
def plots(h, yt, yp):
    # Training history
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    axes[0].plot(h.history['loss'],label='Train'); axes[0].plot(h.history['val_loss'],label='Val')
    axes[0].set(title='Huber Loss',xlabel='Epoch'); axes[0].legend(); axes[0].grid(alpha=0.3)
    axes[1].plot(h.history['mae'],label='Train'); axes[1].plot(h.history['val_mae'],label='Val')
    axes[1].set(title='MAE (coeffs)',xlabel='Epoch'); axes[1].legend(); axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR,'training_history_v2.png'),dpi=200,bbox_inches='tight')
    plt.close()

    # Predicted vs true
    fig,axes=plt.subplots(1,2,figsize=(14,5))
    axes[0].scatter(yt,yp,alpha=0.25,s=8,c='steelblue')
    mn,mx=yt.min(),yt.max(); axes[0].plot([mn,mx],[mn,mx],'r--',lw=2)
    axes[0].set(xlabel='True n',ylabel='Predicted n',title='Predicted vs True')
    axes[0].grid(alpha=0.3)
    err=yp-yt
    axes[1].hist(err,bins=np.arange(err.min()-0.5,err.max()+1.5),edgecolor='k',alpha=0.7)
    axes[1].axvline(0,color='r',lw=2,ls='--')
    axes[1].set(xlabel='Error',ylabel='Count',title='Error Distribution')
    axes[1].grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR,'test_results_v2.png'),dpi=200,bbox_inches='tight')
    plt.close()
    print("Plots saved.")

# ── Save ─────────────────────────────────────────────────────────────────────
def save(model, sX, sy, metrics, h):
    mp = os.path.join(SCRIPT_DIR,'trained_cnn_model_v2.h5')
    model.save(mp); print(f"✓ Model: {mp}")
    sp = os.path.join(SCRIPT_DIR,'model_scalers_v2.pkl')
    with open(sp,'wb') as f: pickle.dump({'scaler_X':sX,'scaler_y':sy},f)
    print(f"✓ Scalers: {sp}")
    ip = os.path.join(SCRIPT_DIR,'training_info_v2.json')
    with open(ip,'w') as f:
        json.dump({'metrics':metrics,'training_date':datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                   'epochs_trained':len(h.history['loss']),
                   'best_val_loss':float(min(h.history['val_loss'])),
                   'input_length':60,'loss':'huber','dataset':'gravity_dataset_v2.npz'},f,indent=4)
    print(f"✓ Info: {ip}")

# ── Main ─────────────────────────────────────────────────────────────────────
def main():
    print("\n"+"="*60+"\n  CNN v2 TRAINING\n"+"="*60)
    X,y = load()
    Xtr,ytr,Xv,yv,Xte,yte_s,sX,sy,yte_orig = prepare(X,y)
    model = build_model(); model.summary()
    h = train(model,Xtr,ytr,Xv,yv)
    metrics,yt,yp = evaluate(model,Xte,yte_orig,sy)
    plots(h,yt,yp)
    save(model,sX,sy,metrics,h)
    print("\n"+"="*60+"\n  COMPLETE\n"+"="*60)

if __name__=='__main__': main()
