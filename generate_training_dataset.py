# ========================================================================
# FILE: generate_training_dataset.py
# PURPOSE: Generate training dataset using exact logic from your PSO scripts
# OUTPUT: gravity_dataset_100k.npz
# ========================================================================

import numpy as np
import time
from datetime import datetime
import os
import sys

# Import your modules
try:
    from lgwt import lgwt
    from poly_gravity import poly_gravity
    from poly_gravityrho import poly_gravityrho
except ImportError as e:
    print(f"ERROR: {e}")
    print("Make sure lgwt.py, poly_gravity.py, poly_gravityrho.py are present.")
    sys.exit(1)


def peaks(n):
    """From your existing code - MATLAB peaks function"""
    x = np.linspace(-3, 3, n)
    y = np.linspace(-3, 3, n)
    X, Y = np.meshgrid(x, y)
    Z = (3 * (1 - X)**2 * np.exp(-X**2 - (Y + 1)**2) 
         - 10 * (X/5 - X**3 - Y**5) * np.exp(-X**2 - Y**2) 
         - (1/3) * np.exp(-(X + 1)**2 - Y**2))
    return Z


# Main generation code
if __name__ == '__main__':
    
    N_SAMPLES = 10000
    N_OBS = 60  # Set to 60 if you want 60 points
    OUTPUT_FILE = 'gravity_dataset_100k.npz'
    
    print("\n" + "="*80)
    print("DATASET GENERATION - USING YOUR EXISTING PSO CODE LOGIC")
    print("="*80)
    print(f"Samples: {N_SAMPLES:,}")
    print(f"Observation points: {N_OBS}")
    print("="*80)
    
    ans = input("\nProceed? (yes/no): ")
    if ans.lower() not in ['yes', 'y']:
        sys.exit(0)
    
    # Initialize (from your scripts)
    tleg, cleg = lgwt(10, 0, 1)
    
    X_list = []
    y_list = []
    
    start_time = time.time()
    print(f"\nStarting at {datetime.now().strftime('%H:%M:%S')}...")
    print("-"*80)
    
    for i in range(N_SAMPLES):
        
        # ===== BASIN GENERATION (from your Model-1 and Model-2 scripts) =====
        
        # Randomly choose Model-1 style or Model-2 style
        if np.random.random() < 0.5:
            # Model-1 style (simpler, like final_gravity_model1)
            zpeaks = peaks(100)
            ypeaks = zpeaks[np.random.randint(10, 90), :]
            ypeaks = ypeaks[np.random.randint(0, 50):np.random.randint(50, 100)]
            ypeaks = np.abs(ypeaks) * np.random.uniform(100, 300)
        else:
            # Model-2 style (more complex, like final_gravity_model2)
            zpeaks = peaks(200)
            row = np.random.randint(20, 180)
            col_start = np.random.randint(0, 100)
            col_end = col_start + 127
            if col_end > 200:
                col_end = 200
                col_start = 73
            ypeaks = zpeaks[row, col_start:col_end]
            ypeaks = np.abs(ypeaks) * np.random.uniform(200, 500)
        
        # Resample to N_OBS points
        x_old = np.linspace(0, 1, len(ypeaks))
        x_new = np.linspace(0, 1, N_OBS)
        depth = np.interp(x_new, x_old, ypeaks)
        
        # Add baseline
        depth = depth + np.random.uniform(100, 500)
        
        # ===== GRAVITY CALCULATION (exact from your scripts) =====
        
        xobs = np.linspace(0, 5000, N_OBS)
        zobs = 0.0
        
        # Closed polygon (from your scripts)
        xx1 = np.concatenate([xobs, [xobs[-1], 0]])
        yy1 = np.concatenate([depth, [0, 0]])
        
        # Density: 50% fixed, 50% varying (like your scripts)
        if np.random.random() > 0.5:
            # Varying density (from final_gravity_model*_varying.py)
            density = lambda z: (-0.38 - 0.42 * np.exp(-0.5 * z * 1e-3)) * 1000
            zz1 = poly_gravityrho(xobs, zobs, xx1, yy1, density, tleg, cleg)
        else:
            # Fixed density (from final_gravity_model*_fixed.py)
            density = np.random.uniform(-900, -700)
            zz1 = poly_gravity(xobs, zobs, xx1, yy1, density, tleg, cleg)
        
        # Add noise (from your scripts: mean=0, std=sqrt(0.25))
        zz1 = zz1 + np.random.normal(0, 0.5, N_OBS)
        
        # ===== FOURIER COEFFICIENT CALCULATION (exact from your scripts) =====
        
        # Create gravdata first
        gravdata = np.concatenate([zz1, np.flipud(zz1[:-1])])
        
        # Then make TT match gravdata length
        TT = np.arange(1, len(gravdata) + 1)
        ll = TT[-1] - TT[0]
        
        ncoeffs = 100
        vvgrv = np.zeros(ncoeffs + 1)
        
        for jmat in range(1, ncoeffs + 1):
            ss1 = gravdata * np.cos(jmat * np.pi * TT / ll)
            aa = (1/ll) * np.trapz(ss1, TT)
            
            ss2 = gravdata * np.sin(jmat * np.pi * TT / ll)
            bb = (1/ll) * np.trapz(ss2, TT)
            
            vvgrv[jmat] = np.sqrt(aa**2 + bb**2)
        
        vvgrv[0] = np.abs((1/ll) * np.trapz(gravdata, TT))
        vvgrv = vvgrv / np.max(vvgrv)
        
        # Select coefficients (exact from your scripts)
        indices = np.where(vvgrv > 1e-2)[0]
        n = len(indices) if len(indices) > 0 else 1
        n = max(1, min(n, 30))

        
        # Store
        X_list.append(zz1)
        y_list.append(n)
        
        # Progress
        if (i + 1) % 1000 == 0:
            elapsed = time.time() - start_time
            rate = (i + 1) / elapsed
            eta = (N_SAMPLES - i - 1) / rate
            print(f"  Progress: {i+1:,}/{N_SAMPLES:,} | "
                  f"Rate: {rate:.1f}/sec | ETA: {eta/60:.1f} min", end='\r')
    
    print()
    
    # Convert to arrays
    X = np.array(X_list)
    y = np.array(y_list)
    
    # Save
    print("\nSaving...")
    np.savez_compressed(
        OUTPUT_FILE,
        X=X,
        y=y,
        n_obs=N_OBS,
        n_samples=N_SAMPLES,
        timestamp=datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    )
    
    total_time = time.time() - start_time
    file_size = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
    
    # Summary
    print("\n" + "="*80)
    print("COMPLETE")
    print("="*80)
    print(f"Samples: {N_SAMPLES:,}")
    print(f"Time: {total_time/60:.2f} min")
    print(f"Rate: {N_SAMPLES/total_time:.1f} samples/sec")
    print(f"\nX shape: {X.shape}")
    print(f"y shape: {y.shape}")
    print(f"\nCoefficients:")
    print(f"  Min: {y.min()}, Max: {y.max()}")
    print(f"  Mean: {y.mean():.2f}, Std: {y.std():.2f}")
    print(f"\nFile: {OUTPUT_FILE} ({file_size:.2f} MB)")
    print("="*80)
