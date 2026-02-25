# ***************************************************************
# *** Python code for an arbritary model for finding correlation with depth and gravity profile.
# *** Source Code is mainly written for research purposes. The codes are
# *** having copyrights and required proper citations whenever it is used.
# *** Originated by:
# *** Mr. Arka Roy (email: arka.phy@gmail.com)
# *** Dr. Chandra Prakash Dubey (email:p.dubey48@gmail.com)
# *** Mr. M. Prasad (email:prasadgoud333@gmail.com)
# *** Crustal Processes Group, National Centre for Earth Science Studies,
# *** Ministry of Earth Sciences, Government of India
# *** Thiruvanthapuram, Kerala, India
# ****************************************************************

#Synthetic model for gravity field and Fourier transform
import numpy as np
import matplotlib.pyplot as plt

# --- Import Custom Libraries ---
try:
    from lgwt import lgwt
    from poly_gravityrho import poly_gravityrho
except ImportError as e:
    print(f"--- IMPORT ERROR ---")
    print(f"Could not import 'lgwt' or 'poly_gravityrho'.")
    print("Please make sure 'lgwt.py' and 'poly_gravityrho.py' are in the same folder.")
    print(f"Details: {e}")
    raise

def reconstruct_and_plot(n, x_obs, zz2, depth_p, xx_p, density, 
                       aa_grv, bb_grv, aa_dep, bb_dep, 
                       grav_data, depth_data, ll, TT, fig_num):
    """
    Helper function to create Fourier matrix, reconstruct signals, and plot.
    """
    print(f'Number of parameters for Fourier coefficients = {n}')
    
    T = np.arange(1, 2 * len(x_obs) + 1)
    l = (T[-1] - T[0]) / 2.0
    
    nVar = 2 * n + 1
    A_mat = np.zeros((len(T), nVar))
    
    for i in range(len(T)):
        T_i = T[i]
        for j_py in range(nVar): # j_py goes 0 to 2*n
            if j_py == 0:
                A_mat[i, j_py] = 0.5 # Constant term
            elif j_py <= n:
                # Cosine terms (j_py = 1 to n)
                A_mat[i, j_py] = np.cos(j_py * np.pi * T_i / l)
            else:
                # Sine terms (j_py = n+1 to 2*n)
                k = j_py - n # k goes 1 to n
                A_mat[i, j_py] = np.sin(k * np.pi * T_i / l)

    # --- Coefficients for gravity anomaly reconstruction ---
    x_var_g = np.zeros(nVar)
    x_var_g[0] = (1 / l) * np.trapz(grav_data, TT)
    x_var_g[1 : n + 1] = aa_grv[0:n]
    x_var_g[n + 1 : nVar] = bb_grv[0:n]
    
    dtaa_grav = A_mat @ x_var_g
    
    plt.figure(fig_num)
    plt.subplot(2, 1, 1)
    plt.plot(x_obs, zz2, linewidth=1.25, label='Synthetic Data')
    plt.plot(x_obs, dtaa_grav[0:len(x_obs)], '--', linewidth=1.25, label='Reconstructed Data')
    plt.xlabel('Observation points (m)')
    plt.ylabel('Gravity anomaly (mGal)')
    plt.legend(loc='southeast')

    # --- Coefficients for depth profile reconstruction ---
    x_var_d = np.zeros(nVar)
    x_var_d[0] = (1 / l) * np.trapz(depth_data, TT)
    x_var_d[1 : n + 1] = aa_dep[0:n]
    x_var_d[n + 1 : nVar] = bb_dep[0:n]
    
    dtaa_depth = A_mat @ x_var_d

    ax_d = plt.subplot(2, 1, 2)
    #patch plot for true model 
    zd_p = density(depth_p)
    ax_d.fill(xx_p, depth_p, color=(0.8, 0.5, 0.2), alpha=0.6)
    plt.set_cmap('copper')
    
    ax_d.plot(x_obs, dtaa_depth[0:len(x_obs)], 'r.-', linewidth=1, label='Reconstructed Model')
    ax_d.invert_yaxis() # set(gca,'Ydir','reverse')
    ax_d.set_xlabel('Distance (m)')
    ax_d.set_ylabel('Depth (m)')
    ax_d.legend(loc='southeast')
    ax_d.grid(True) # box on
    
    # Create manual colorbar
    norm_c = plt.Normalize(vmin=np.min(zd_p), vmax=np.max(zd_p))
    sm = plt.cm.ScalarMappable(cmap='copper', norm=norm_c)
    sm.set_array([])
    c = plt.colorbar(sm, ax=ax_d, location='southoutside')
    c.set_label('Density contrast (kg/m^3)')
    plt.tight_layout()


def main():
    plt.close('all')

    #data for an arbritary synthetic basin 
    try:
        x_obs = np.loadtxt('x_obs_Model3.dat')
        depth = np.loadtxt('depth_Model3.dat')
    except IOError as e:
        print(f"Error loading data files: {e}")
        print("Please make sure 'x_obs_Model3.dat' and 'depth_Model3.dat' exist.")
        raise
        
    #Finding Gravity field of the basin for exponential density in kg/m^3
    density = lambda z: (-0.38 - 0.42 * np.exp(-0.5 * z * 1e-3)) * 1000 
    
    #t and c are Legendre Gaussian quadrature points for numerical integration
    t_leg, c_leg = lgwt(10, 0, 1) 
    
    #plotting of x_obs vs. depth
    fig1 = plt.figure(1)
    ax_depth = plt.subplot(2, 1, 2)
    
    xx_p = np.concatenate([[0], x_obs, [x_obs[-1]]])
    depth_p = np.concatenate([[0], depth, [0]])
    
    #patch plot for true model 
    zd_p = density(depth_p)
    ax_depth.fill(xx_p, depth_p, color=(0.8, 0.5, 0.2), alpha=0.6)
    plt.set_cmap('copper')
    
    ax_depth.plot(x_obs, depth, 'k', linewidth=2)
    ax_depth.invert_yaxis() # set(gca,'Ydir','reverse')
    ax_depth.set_xlabel('Distance (m)')
    ax_depth.set_ylabel('Depth (m)')
    ax_depth.set_title('Depth profile of a complex synthetic basin')
    ax_depth.grid(True) # box on
    
    # Create manual colorbar
    norm_c = plt.Normalize(vmin=np.min(zd_p), vmax=np.max(zd_p))
    sm = plt.cm.ScalarMappable(cmap='copper', norm=norm_c)
    sm.set_array([])
    c = plt.colorbar(sm, ax=ax_depth, location='southoutside')
    c.set_label('Density contrast (kg/m^3)')
    
    z_obs = 0   #Vertical position of observation point is in surface
    #Closed polygonic profile of the basin
    xx1 = np.concatenate([x_obs, [x_obs[-1]], [0]])
    yy1 = np.concatenate([depth, [0], [0]])
    
    #Gravity anomaly for fixed density model 
    zz1 = poly_gravityrho(x_obs, z_obs, xx1, yy1, density, t_leg, c_leg)
    zz2 = zz1.copy()
    
    #Plotting the Gravity field anomaly 
    ax_grav = plt.subplot(2, 1, 1)
    ax_grav.plot(x_obs, zz2)
    ax_grav.set_xlabel('Observation points (m)')
    ax_grav.set_ylabel('Gravity anomaly (mGal)')
    ax_grav.set_title('Gravity anomaly for complex synthetic basin')
    plt.tight_layout()
    
    #Fourier coefficients for Gravity anomaly
    TT = np.arange(1, 2 * len(zz1) + 1)
    ll = (TT[-1] - TT[0]) / 2.0
    
    #Gravity data for Fourier series 
    grav_data = np.concatenate([zz1, zz1[::-1]])
    #Depth data for Fourier series 
    depth_data = np.concatenate([depth, depth[::-1]])
    
    #1st 100 Fourier Coefficients
    n_coeffs = 100
    aa_grv = np.zeros(n_coeffs)
    bb_grv = np.zeros(n_coeffs)
    vv_grv = np.zeros(n_coeffs + 1)
    aa_dep = np.zeros(n_coeffs)
    bb_dep = np.zeros(n_coeffs)
    vv_dep = np.zeros(n_coeffs + 1)
    wn_num = np.zeros(n_coeffs + 1)
     
    for j_mat in range(1, n_coeffs + 1): # j_mat from 1 to 100
      j_py = j_mat - 1 # j_py from 0 to 99
      
      #Fourier coefficients for Gravity field 
      ss1 = grav_data * np.cos(j_mat * np.pi * TT / ll)  
      aa_grv[j_py] = (1 / ll) * np.trapz(ss1, TT)
      ss2 = grav_data * np.sin(j_mat * np.pi * TT / ll)  
      bb_grv[j_py] = (1 / ll) * np.trapz(ss2, TT)
      vv_grv[j_mat] = np.sqrt(aa_grv[j_py]**2 + bb_grv[j_py]**2)
      
      #Fourier coefficients for Depth Profile  
      dd1 = depth_data * np.cos(j_mat * np.pi * TT / ll)  
      aa_dep[j_py] = (1 / ll) * np.trapz(dd1, TT)
      dd2 = depth_data * np.sin(j_mat * np.pi * TT / ll)  
      bb_dep[j_py] = (1 / ll) * np.trapz(dd2, TT)
      vv_dep[j_mat] = np.sqrt(aa_dep[j_py]**2 + bb_dep[j_py]**2)
      wn_num[j_mat] = j_mat * np.pi / ll
      
    #Normalized amplitude of Power spectrum for Gravity anomaly
    vv_grv[0] = np.abs((1 / ll) * np.trapz(grav_data, TT))
    vv_grv = vv_grv / np.max(vv_grv)
    
    #Normalized amplitude of Power spectrum for Depth Profile 
    vv_dep[0] = np.abs((1 / ll) * np.trapz(depth_data, TT))
    vv_dep = vv_dep / np.max(vv_dep)
    wn_num[0] = 0
    
    #Plotting the power spectrum
    plt.figure(2)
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
    
    # --- First Reconstruction (n based on threshold) ---
    cc = np.corrcoef(vv_grv, vv_dep)
    print(f'Correlation coefficients of power spectrum for gravity and depth profile is {cc[0, 1]}')

    #selecting number of Fourier Coefficients
    indices = np.where(vv_grv >= 1e-2)[0]
    if len(indices) == 0:
        print("Warning: No coefficients found >= 1e-2. Defaulting to n1=1")
        n1 = 1
    else:
        # MATLAB find(...,'last') gives the index.
        # vv_grv[j+1] means index n1 corresponds to harmonic n1.
        n1 = indices[-1] 
        
    reconstruct_and_plot(n1, x_obs, zz2, depth_p, xx_p, density, 
                       aa_grv, bb_grv, aa_dep, bb_dep, 
                       grav_data, depth_data, ll, TT, fig_num=3)
    
    # --- Second Reconstruction (n = 100) ---
    n2 = 100
    # Re-printing correlation to match MATLAB script's redundancy
    cc = np.corrcoef(vv_grv, vv_dep)
    print(f'Correlation coefficients of power spectrum for gravity and depth profile is {cc[0, 1]}')

    reconstruct_and_plot(n2, x_obs, zz2, depth_p, xx_p, density, 
                       aa_grv, bb_grv, aa_dep, bb_dep, 
                       grav_data, depth_data, ll, TT, fig_num=4)

    # Show all figures
    plt.show()

if __name__ == "__main__":
    main()