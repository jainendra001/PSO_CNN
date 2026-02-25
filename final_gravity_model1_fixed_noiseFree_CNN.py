# ***************************************************************
# *** Python function for synthetic model-1 with fixed density distribution
# *** NOISE-FREE VERSION WITH CNN COEFFICIENT PREDICTION
# *** Modified to use CNN instead of traditional threshold method
# ***************************************************************

import numpy as np
import matplotlib.pyplot as plt
from scipy.interpolate import CubicSpline, griddata
import time
import pickle

# --- Import TensorFlow/Keras for CNN ---
try:
    from tensorflow import keras
    print("✓ TensorFlow loaded for CNN prediction")
except ImportError:
    print("ERROR: TensorFlow not installed!")
    print("Install with: pip install tensorflow")
    raise SystemExit

# --- Import Custom Libraries ---
try:
    from lgwt import lgwt
    from poly_gravity import poly_gravity
    from WIPSO import WIPSO
    from pca_reduction import pca_reduction
except ImportError as e:
    print(f"--- IMPORT ERROR ---")
    print(f"Could not import a required local file.")
    print(f"Details: {e}")
    raise

# --- Helper function to replicate MATLAB's 'peaks' ---
def peaks(n=100):
    """Replication of MATLAB's peaks(n) function."""
    x = np.linspace(-3, 3, n)
    y = np.linspace(-3, 3, n)
    X, Y = np.meshgrid(x, y)
    Z = (3 * (1 - X)**2 * np.exp(-(X**2) - (Y + 1)**2)
         - 10 * (X / 5 - X**3 - Y**5) * np.exp(-X**2 - Y**2)
         - 1/3 * np.exp(-(X + 1)**2 - Y**2))
    return Z


# --- Main Script Logic ---
def main():
    plt.close('all')
    
    # ===============================================================
    # LOAD TRAINED CNN MODEL
    # ===============================================================
    print("\n" + "="*80)
    print("LOADING TRAINED CNN MODEL FOR COEFFICIENT PREDICTION")
    print("="*80)
    
    try:
        # Load the trained model
        cnn_model = keras.models.load_model('trained_cnn_model_60.h5')
        print("✓ CNN model loaded: trained_cnn_model_60.h5")
        
        # Load the scalers
        with open('model_scalers_60.pkl', 'rb') as f:
            scalers = pickle.load(f)
        scaler_X = scalers['scaler_X']
        scaler_y = scalers['scaler_y']
        print("✓ Scalers loaded: model_scalers_60.pkl")
        
        use_cnn = True
        print("✓ CNN will be used for coefficient prediction")
        
    except FileNotFoundError as e:
        print(f"WARNING: CNN model files not found: {e}")
        print("Falling back to traditional threshold method")
        use_cnn = False
    
    print("="*80 + "\n")

    # ===============================================================
    # Creation of Synthetic Model and finding Gravity anomaly
    # ===============================================================
    
    z_peaks = peaks(100)
    y_peaks = ((z_peaks[70, :]) + 0.5) * 200

    # t and c are Legendre Gaussian quadrature points
    t_leg, c_leg = lgwt(10, 0, 1) 
    
    # Synthetic depth and observation points
    x_obs = np.linspace(0, 5000, 100)
    depth = y_peaks
    
    # Finding Gravity field of the basin for density -800 kg/m^3
    density = -800
    z_obs = 0
    
    # Closed polygonic profile of the basin
    xx1 = np.concatenate([x_obs, [x_obs[-1]], [0]])
    yy1 = np.concatenate([depth, [0], [0]])
    
    # Gravity anomaly for fixed density model 
    zz1 = poly_gravity(x_obs, z_obs, xx1, yy1, density, t_leg, c_leg)
    zz2 = zz1.copy()  # Save the noise-free data
    
    # *** NOISE-FREE VERSION: No noise added ***
    
    # ===============================================================
    # FOURIER COEFFICIENT PREDICTION - CNN vs TRADITIONAL
    # ===============================================================
    
    if use_cnn:
        print("\n" + "="*80)
        print("USING CNN FOR FOURIER COEFFICIENT PREDICTION")
        print("="*80)
        
        # Prepare gravity data for CNN (needs 60 points)
        if len(zz1) != 60:
            # Resample from 100 to 60 points
            x_old = np.linspace(0, 1, len(zz1))
            x_new = np.linspace(0, 1, 60)
            zz1_resampled = np.interp(x_new, x_old, zz1)
        else:
            zz1_resampled = zz1
        
        # Scale input
        zz1_scaled = scaler_X.transform(zz1_resampled.reshape(1, -1))
        zz1_scaled = zz1_scaled.reshape(1, 60, 1)
        
        # Predict using CNN
        n_pred_scaled = cnn_model.predict(zz1_scaled, verbose=0)
        
        # Inverse transform
        n_pred = scaler_y.inverse_transform(n_pred_scaled).flatten()[0]
        n = int(np.clip(np.round(n_pred), 1, 50))
        
        print(f"✓ CNN predicted n = {n} Fourier coefficients")
        print("="*80 + "\n")
        
    else:
        # ===============================================================
        # TRADITIONAL METHOD (Power Spectrum Threshold)
        # ===============================================================
        print("\n" + "="*80)
        print("USING TRADITIONAL THRESHOLD METHOD")
        print("="*80)
        
        # Fourier coefficients for Gravity anomaly
        TT = np.arange(1, 2 * len(zz1) + 1)
        ll = (TT[-1] - TT[0]) / 2.0
        
        grav_data = np.concatenate([zz1, zz1[::-1]])
        depth_data = np.concatenate([depth, depth[::-1]])
        
        n_coeffs = 100
        aa_grv = np.zeros(n_coeffs)
        bb_grv = np.zeros(n_coeffs)
        vv_grv = np.zeros(n_coeffs + 1)
        aa_dep = np.zeros(n_coeffs)
        bb_dep = np.zeros(n_coeffs)
        vv_dep = np.zeros(n_coeffs + 1)
        wn_num = np.zeros(n_coeffs + 1)
        
        for j_mat in range(1, n_coeffs + 1):
            j_py = j_mat - 1
            
            # Coefficients for Gravity field 
            ss1 = grav_data * np.cos(j_mat * np.pi * TT / ll)  
            aa_grv[j_py] = (1 / ll) * np.trapz(ss1, TT)
            ss2 = grav_data * np.sin(j_mat * np.pi * TT / ll)  
            bb_grv[j_py] = (1 / ll) * np.trapz(ss2, TT)
            vv_grv[j_mat] = np.sqrt(aa_grv[j_py]**2 + bb_grv[j_py]**2)
            
            # Coefficients for Depth Profile  
            dd1 = depth_data * np.cos(j_mat * np.pi * TT / ll)  
            aa_dep[j_py] = (1 / ll) * np.trapz(dd1, TT)
            dd2 = depth_data * np.sin(j_mat * np.pi * TT / ll)  
            bb_dep[j_py] = (1 / ll) * np.trapz(dd2, TT)
            vv_dep[j_mat] = np.sqrt(aa_dep[j_py]**2 + bb_dep[j_py]**2)
            wn_num[j_mat] = j_mat * np.pi / ll
            
        # Normalization
        vv_grv[0] = np.abs((1 / ll) * np.trapz(grav_data, TT))
        vv_grv = vv_grv / np.max(vv_grv)
        vv_dep[0] = np.abs((1 / ll) * np.trapz(depth_data, TT))
        vv_dep = vv_dep / np.max(vv_dep)
        wn_num[0] = 0
        
        # Plotting the Fourier Spectrum
        plt.figure(1)
        plt.subplot(2, 1, 1)
        plt.semilogy(wn_num[0:51], vv_grv[0:51])
        plt.semilogy(wn_num[0:51], 1e-2 * np.ones(51), 'k--')
        plt.title('Fourier power spectrum for gravity anomaly')
        plt.xlabel('Wavenumbers')
        plt.ylabel('Amplitude')
        
        plt.subplot(2, 1, 2)
        plt.semilogy(wn_num[0:51], vv_dep[0:51])
        plt.title('Fourier power spectrum for depth profile')
        plt.xlabel('Wavenumbers')
        plt.ylabel('Amplitude')
        plt.tight_layout()
        
        # Selecting number of Fourier Coefficients    
        indices = np.where(vv_grv >= 1e-2)[0]
        if len(indices) == 0:
            print("Warning: No Fourier coefficients found above threshold. Defaulting n=1.")
            n = 1
        else:
            n = max(1, indices[-1])
        
        print(f"✓ Traditional method predicted n = {n} Fourier coefficients")
        
        # Correlation coefficients
        cc = np.corrcoef(vv_grv, vv_dep)
        print(f'Correlation coefficients: {cc[0, 1]:.4f}')
        print("="*80 + "\n")
    
    # ===============================================================
    # REST OF THE CODE REMAINS EXACTLY THE SAME
    # ===============================================================
    
    print(f'Number of parameters for Fourier coefficients of Depth profile = {n}')
    data_x = x_obs
    data = zz1

    # Creating Fourier Transformation matrix
    T = np.arange(1, 2 * len(data_x) + 1)
    l = (T[-1] - T[0]) / 2.0
    
    nVar = (2 * n + 1)
    A_mat = np.zeros((len(T), nVar))

    for i in range(len(T)):
        T_i = T[i]
        for j_py in range(nVar):
            if j_py == 0:
                A_mat[i, j_py] = 0.5
            elif j_py <= n:
                A_mat[i, j_py] = np.cos(j_py * np.pi * T_i / l)
            else:
                k = j_py - n
                A_mat[i, j_py] = np.sin(k * np.pi * T_i / l)
     
    # Problem Definition
    def myCostFunction(x, data, A_mat, t_leg, c_leg, x_obs):
        xx = x_obs
        xx1 = np.linspace(np.min(xx), np.max(xx), 40)
        
        yy1 = A_mat @ x
        yy = yy1[0:len(yy1)//2]
        
        spline_func = CubicSpline(xx, yy)
        yy1_interp = spline_func(xx1)
        
        x1 = np.concatenate([xx1, [xx1[-1]], [xx1[0]]])
        y1 = np.concatenate([yy1_interp, [0], [0]])
        
        zz1_cost = poly_gravity(xx, 0, x1, y1, -800, t_leg, c_leg)
        
        val = (np.linalg.norm(data - zz1_cost) / np.linalg.norm(data)) * 100
        return val

    def constrained1(x, A_mat):
        yy1 = A_mat @ x
        yy = yy1[0:len(yy1)//2]
        m_yy = np.min(yy)
        gg = -m_yy
        val = (np.maximum(0, gg))**2
        return val

    def constrained2(x, A_mat):
        yy1 = A_mat @ x
        yy = yy1[0:len(yy1)//2]
        m_yy = np.max(yy)
        gg = m_yy - 6000
        val = (np.maximum(0, gg))**2
        return val

    # Optimization using PSO
    c1 = 1.4
    c2 = 1.7
    
    CostFunction = lambda x: (myCostFunction(x, data, A_mat, t_leg, c_leg, x_obs)
                            + 1000 * (constrained1(x, A_mat) + 
                                      constrained2(x, A_mat)))
    
    MaxIt = 300
    nPoP = 40
    n_runs = 2
    cost_uncrtn_list = []
    var_uncrtn_list = []

    all_best = np.zeros(n_runs)
    all_var = np.zeros((nVar, n_runs))
    err_enrgy = np.zeros((MaxIt, n_runs))

    print(f"\n--- Starting PSO ({MaxIt} Iterations, {n_runs} Runs) ---")
    start_time = time.time() 

    for ii in range(n_runs):
        print(f"--- Starting PSO Run {ii + 1}/{n_runs} ---")
        bst_var, best_cost, iter_count, error_energy, tot_var, tot_cost = WIPSO(CostFunction, nVar, MaxIt, nPoP, c1, c2)
        
        all_best[ii] = best_cost
        all_var[:, ii] = bst_var
        
        run_len = len(error_energy)
        err_enrgy[0:run_len, ii] = error_energy
        if run_len < MaxIt:
            err_enrgy[run_len:, ii] = error_energy[-1]
        
        cost_uncrtn_list.extend(tot_cost)
        var_uncrtn_list.append(tot_var)

    end_time = time.time() 
    print(f"\n--- PSO FINISHED ---")
    print(f"Total time: {end_time - start_time:.2f} seconds")

    cost_uncrtn = np.array(cost_uncrtn_list)
    var_uncrtn = np.hstack(var_uncrtn_list)

    val = np.min(all_best)
    id = np.argmin(all_best)
    best_var = all_var[:, id]
    best_error = err_enrgy[:, id]
    
    # Save error energy with CNN suffix
    if use_cnn:
        np.savetxt('error_energy_model1_fixed_wo_CNN', best_error)
    else:
        np.savetxt('error_energy_model1_fixed_wo', best_error)
            
    # Plotting    
    x = best_var
    xx = x_obs
    xx1 = np.linspace(np.min(xx), np.max(xx), 40)
    
    yy_eval = A_mat @ x
    yy = yy_eval[0:len(yy_eval)//2]
    
    spline_func = CubicSpline(xx, yy)
    yy1 = spline_func(xx1)
    
    x1_poly = np.concatenate([xx1, [xx1[-1]], [xx1[0]]])
    y1_poly = np.concatenate([yy1, [0], [0]])
    
    zz_eval = poly_gravity(xx, 0, x1_poly, y1_poly, density, t_leg, c_leg)
    
    # Plotting
    plt.figure(2)
    
    ax_depth = plt.subplot(2, 1, 2)
    xx_p = np.concatenate([[0], xx, [xx[-1]]])
    depth_p = np.concatenate([[0], depth, [0]])
    
    ax_depth.fill(xx_p, depth_p, color=(0.8, 0.5, 0.2), alpha=0.6, label='True Model')
    plt.set_cmap('copper')
    
    ax_depth.plot(xx1, yy1, linewidth=1.25, color='r', label='Best Model')
    ax_depth.invert_yaxis()
    
    norm_c = plt.Normalize(vmin=density, vmax=density)
    sm = plt.cm.ScalarMappable(cmap='copper', norm=norm_c)
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax_depth, location='bottom')
    cbar.set_label('Density contrast (kg/m^3)')
    
    ax_depth.set_xlabel('Distance (m)')
    ax_depth.set_ylabel('Depth (m)')
    ax_depth.legend(loc='lower right')
    
    title_suffix = " (CNN)" if use_cnn else ""
    ax_depth.set_title(f'Depth profile of synthetic basin (Model-1){title_suffix}')
    ax_depth.grid(True)

    ax_grav = plt.subplot(2, 1, 1, sharex=ax_depth)
    ax_grav.plot(xx, data, '-o', linewidth=1.25, label='Observed Data')
    ax_grav.plot(xx, zz_eval, linewidth=1.25, color='r', label='Inverted Data')
    
    ax_grav.set_ylabel('Gravity anomaly (mGal)')
    ax_grav.set_title(f'Gravity anomaly for Model-1{title_suffix}')
    ax_grav.legend(loc='lower right')
    ax_grav.grid(True)
    plt.setp(ax_grav.get_xticklabels(), visible=False)
    
    plt.tight_layout()
     
    # RMSE Estimation 
    N_g = len(data)
    N_d = len(depth)
    
    RMSE_g = np.sqrt(np.sum((data - zz_eval)**2) / N_g) / (np.max(data) - np.min(data))
    RMSE_true = np.sqrt(np.sum((data - zz2)**2) / N_g) / (np.max(data) - np.min(data))
    RMSE_d = np.sqrt(np.sum((depth - yy)**2) / N_d) / (np.max(depth) - np.min(depth))
    
    print(f'\nRMSE in gravity field={RMSE_g:.6f}, and in depth profile={RMSE_d:.6f}')
    print(f'True RMSE in gravity field={RMSE_true:.6f}')

    # Uncertainty appraisal
    cnt = 0
    model_finall_list = []
    cost_finall_list = []
    
    for ii in range(len(cost_uncrtn)):
        if cost_uncrtn[ii] <= 40:
            cnt += 1
            cost_finall_list.append(cost_uncrtn[ii])
            vall_1 = A_mat @ var_uncrtn[:, ii]
            model_finall_list.append(vall_1[0:len(vall_1)//2])

    if cnt > 3:
        cost_finall = np.array(cost_finall_list)
        model_finall = np.stack(model_finall_list, axis=1)

        v = np.min(cost_finall)
        p = np.argmin(cost_finall)
        best_model = model_finall[:, p]
        best_cost_unc = v
        
        [pc, Evalues, W] = pca_reduction(model_finall)
        
        x_pc = pc[0, :]
        y_pc = pc[1, :]
        
        try:
            xi = np.linspace(np.min(x_pc), np.max(x_pc), 100)
            yi = np.linspace(np.min(y_pc), np.max(y_pc), 100)
            xq, yq = np.meshgrid(xi, yi)
            
            vq = griddata((x_pc, y_pc), cost_finall, (xq, yq), method='cubic')
            
            plt.figure(3)
            plt.contourf(xq, yq, vq, levels=10)
            plt.set_cmap('jet')
            plt.colorbar(label='Relative Misfit (%)')
        
        except Exception as e:
            print(f"Could not create contour plot: {e}")
            plt.figure(3)
            
        true_model = depth
        true_cost = (np.linalg.norm(zz2 - zz1) / np.linalg.norm(zz2)) * 100
        
        mean_model = np.mean(model_finall, axis=1)
        loc_best_model = W @ (best_model - mean_model)
        loc_true_model = W @ (true_model - mean_model)
        
        plt.plot(loc_best_model[0], loc_best_model[1], 'r^', markersize=8, 
                 label=f'Best model (relative misfit {best_cost_unc:.2f}%)')
        plt.plot(loc_true_model[0], loc_true_model[1], 'gv', markersize=8, 
                 label=f'True model (relative misfit {true_cost:.2f}%)')
        
        plt.xlabel('Principal component 1')
        plt.ylabel('Principal component 2')
        plt.title(f'Relative Misfit in PCA space Model-1{title_suffix}')
        plt.legend(loc='best')
        
        print('\nFor noise-free problem')
        print(f'\tRelative misfit for Best model={best_cost_unc:.2f}%')
        print(f'\tRelative misfit for True model={true_cost:.2f}%')
        
    else:
        print(f"\nUncertainty Analysis: Not enough models found (found {cnt}) with cost <= 40.")

    plt.show()


if __name__ == "__main__":
    main()
