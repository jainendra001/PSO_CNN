# ***************************************************************
# *** Python function for inversion of sedimentary basin from observed
#     gravity anomalies.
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

import numpy as np
import matplotlib.pyplot as plt
import os

# --- Import Custom Libraries ---
try:
    from lgwt import lgwt
    from poly_gravityrho import poly_gravityrho
    from Fourier_PSO import Fourier_PSO
except ImportError as e:
    print(f"--- IMPORT ERROR ---")
    print(f"Could not import a required local file.")
    print(f"Make sure lgwt.py, poly_gravityrho.py, and fourier_pso.py are in the same folder.")
    print(f"Details: {e}")
    raise

# --- Helper function to replicate MATLAB's 'peaks' ---
def peaks(n=100):
    """
    Replication of MATLAB's peaks(n) function.
    """
    x = np.linspace(-3, 3, n)
    y = np.linspace(-3, 3, n)
    X, Y = np.meshgrid(x, y)
    Z = (3 * (1 - X)**2 * np.exp(-(X**2) - (Y + 1)**2)
         - 10 * (X / 5 - X**3 - Y**5) * np.exp(-X**2 - Y**2)
         - 1/3 * np.exp(-(X + 1)**2 - Y**2))
    return Z

def run_model_1_fixed():
    """
    Effect of incorrect density for model 1 fixed density
    """
    print("--- Running Model-1 Fixed Density Test ---")
    plt.close('all')
    
    #location of true depth for model1 fixed density
    z_peaks = peaks(100)
    y_peaks = ((z_peaks[70, :]) + 0.5) * 200 # MATLAB (71,:)
    
    t_leg, c_leg = lgwt(10, 0, 1) 
    x_obs = np.linspace(0, 5000, 100)
    depth = y_peaks
    
    #function for incorrect density contrast 
    density1 = lambda z: -800 + 0.*z + (-800 * 0.1)
    #function for correct density contrast 
    density2 = lambda z: -800 + 0.*z
    z_obs = 0   #height of observation point is in surface
    
    #Closed polygonic profile of the basin
    xx1 = np.concatenate([x_obs, [x_obs[-1]], [0]])
    yy1 = np.concatenate([depth, [0], [0]])
    
    #Gravity anomaly for fixed density model 
    gg = poly_gravityrho(x_obs, z_obs, xx1, yy1, density2, t_leg, c_leg)
    
    #saving temporarily all data
    np.savetxt('x_obs_data.dat', x_obs)
    np.savetxt('gravity_anomaly_data.dat', gg)

    x_obs_data = 'x_obs_data.dat'     
    gravity_anomaly_data = 'gravity_anomaly_data.dat'   
    data = np.loadtxt(gravity_anomaly_data)
    
    max_depth = 6000
    #calling the function for inversion with incorrect density
    depth_inverted, grav_inverted = Fourier_PSO(x_obs_data, gravity_anomaly_data, density1, max_depth)
    
    #error norm
    err_depth = np.linalg.norm((depth - depth_inverted) / depth) * 100
    err_gravity = np.linalg.norm((data - grav_inverted) / data) * 100
    print(f'For Model-1 fixed density the relative percentage error in depth profile is {err_depth}')
    print(f'For Model-1 fixed density the relative percentage error in gravity anomaly profile is {err_gravity}')

def run_model_1_varying():
    """
    Effect of incorrect density for model 1 variable density
    """
    print("\n--- Running Model-1 Varying Density Test ---")
    plt.close('all')

    z_peaks = peaks(100)
    y_peaks = ((z_peaks[70, :]) + 0.5) * 200 # MATLAB (71,:)

    t_leg, c_leg = lgwt(10, 0, 1) 
    x_obs = np.linspace(0, 5000, 100)
    depth = y_peaks
    
    #function for correct density contrast 
    density2 = lambda z: (-0.38 - 0.42 * np.exp(-0.5 * z * 1e-3)) * 1000 
    #function for incorrect density contrast 
    density1 = lambda z: density2(z) + (density2(z) * 0.1) 
    
    z_obs = 0   #height of observation point is in surface
    #Closed polygonic profile of the basin
    xx1 = np.concatenate([x_obs, [x_obs[-1]], [0]])
    yy1 = np.concatenate([depth, [0], [0]])
    
    #Gravity anomaly for fixed density model 
    gg = poly_gravityrho(x_obs, z_obs, xx1, yy1, density2, t_leg, c_leg)
    
    #saving temporarily all data
    np.savetxt('x_obs_data.dat', x_obs)
    np.savetxt('gravity_anomaly_data.dat', gg)

    x_obs_data = 'x_obs_data.dat'     
    gravity_anomaly_data = 'gravity_anomaly_data.dat'   
    data = np.loadtxt(gravity_anomaly_data)
    
    max_depth = 6000
    #calling the function for inversion with incorrect density
    depth_inverted, grav_inverted = Fourier_PSO(x_obs_data, gravity_anomaly_data, density1, max_depth)
    
    #error norm
    err_depth = np.linalg.norm((depth - depth_inverted) / depth) * 100
    err_gravity = np.linalg.norm((data - grav_inverted) / data) * 100
    print(f'For Model-1 variable density the relative percentage error in depth profile is {err_depth}')
    print(f'For Model-1 variable density the relative percentage error in gravity anomaly profile is {err_gravity}')

def run_model_2_fixed():
    """
    Effect of incorrect density for model 2 fixed density
    """
    print("\n--- Running Model-2 Fixed Density Test ---")
    plt.close('all')

    z_peaks = peaks(160)
    yy = z_peaks[79, :] * 400 # MATLAB (80,:)
    y_peaks = yy[60:160] # MATLAB (61:160)
    
    t_leg, c_leg = lgwt(10, 0, 1) 
    x_obs = np.linspace(0, 5000, 100)
    depth = y_peaks
    
    #function for incorrect density contrast 
    density1 = lambda z: -800 + 0.*z + (-800 * 0.1)
    #function for correct density contrast 
    density2 = lambda z: -800 + 0.*z
    z_obs = 0
    
    xx1 = np.concatenate([x_obs, [x_obs[-1]], [0]])
    yy1 = np.concatenate([depth, [0], [0]])
    
    gg = poly_gravityrho(x_obs, z_obs, xx1, yy1, density2, t_leg, c_leg)
    
    np.savetxt('x_obs_data.dat', x_obs)
    np.savetxt('gravity_anomaly_data.dat', gg)
    
    x_obs_data = 'x_obs_data.dat'     
    gravity_anomaly_data = 'gravity_anomaly_data.dat'   
    data = np.loadtxt(gravity_anomaly_data)
    
    max_depth = 6000
    depth_inverted, grav_inverted = Fourier_PSO(x_obs_data, gravity_anomaly_data, density1, max_depth)
    
    #error norm
    err_depth = np.linalg.norm((depth - depth_inverted) / depth) * 100
    err_gravity = np.linalg.norm((data - grav_inverted) / data) * 100
    print(f'For Model-2 fixed density the relative percentage error in depth profile is {err_depth}')
    print(f'For Model-2 fixed density the relative percentage error in gravity anomaly profile is {err_gravity}')

def run_model_2_varying():
    """
    Effect of incorrect density for model 2 variable density
    """
    print("\n--- Running Model-2 Varying Density Test ---")
    plt.close('all')
    
    z_peaks = peaks(160)
    yy = z_peaks[79, :] * 400 # MATLAB (80,:)
    y_peaks = yy[60:160] # MATLAB (61:160)
    
    t_leg, c_leg = lgwt(10, 0, 1) 
    x_obs = np.linspace(0, 5000, 100)
    depth = y_peaks
    
    #function for correct density contrast 
    density2 = lambda z: (-0.38 - 0.42 * np.exp(-0.5 * z * 1e-3)) * 1000 
    #function for incorrect density contrast 
    density1 = lambda z: density2(z) + (density2(z) * 0.1) 
    
    z_obs = 0
    
    xx1 = np.concatenate([x_obs, [x_obs[-1]], [0]])
    yy1 = np.concatenate([depth, [0], [0]])
    
    gg = poly_gravityrho(x_obs, z_obs, xx1, yy1, density2, t_leg, c_leg)
    
    np.savetxt('x_obs_data.dat', x_obs)
    np.savetxt('gravity_anomaly_data.dat', gg)
    
    x_obs_data = 'x_obs_data.dat'     
    gravity_anomaly_data = 'gravity_anomaly_data.dat'   
    data = np.loadtxt(gravity_anomaly_data)
    
    max_depth = 6000
    depth_inverted, grav_inverted = Fourier_PSO(x_obs_data, gravity_anomaly_data, density1, max_depth)
    
    #error norm
    err_depth = np.linalg.norm((depth - depth_inverted) / depth) * 100
    err_gravity = np.linalg.norm((data - grav_inverted) / data) * 100
    # Typo in original print statement, should be Model-2 variable
    print(f'For Model-2 variable density the relative percentage error in depth profile is {err_depth}')
    print(f'For Model-2 variable density the relative percentage error in gravity anomaly profile is {err_gravity}')

def run_all_models():
    """
    Runs all four models in sequence and then cleans up.
    """
    run_model_1_fixed()
    run_model_1_varying()
    run_model_2_fixed()
    run_model_2_varying()
    
    # Final cleanup
    print("\n--- Deleting temporary files ---")
    try:
        if os.path.exists('x_obs_data.dat'):
            os.remove('x_obs_data.dat')
        if os.path.exists('gravity_anomaly_data.dat'):
            os.remove('gravity_anomaly_data.dat')
        print("Temporary files deleted.")
    except OSError as e:
        print(f"Error deleting files: {e}")

# Standard Python entry point
if __name__ == "__main__":
    run_all_models()