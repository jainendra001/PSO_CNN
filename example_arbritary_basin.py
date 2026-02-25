# ***************************************************************
# *** Python function for inversion of sedimentary basin from observed
#     gravity anomalies.
# *** Source Code is mainly written for research purposes. The codes are
# *** having copyrights and required proper citations whenever it is used.
# *** Originated by:
# *** Mr. Arka Roy (email: arka.phy@gmail.com)
# *** Dr. Chandra Prakash Dubey (email:p.dubey4F8@gmail.com)
# *** Mr. M. Prasad (email:prasadgoud333@gmail.com)
# *** Crustal Processes Group, National Centre for Earth Science Studies,
# *** Ministry of Earth Sciences, Government of India
# *** Thiruvanthapuram, Kerala, India
# ****************************************************************

## Python function for inversion of sedimentary basin using PSO and adaptive

import matplotlib.pyplot as plt
import numpy as np

# --- Function Import ---
# Assuming your file in the same folder is named 'fourier_pso.py'
# and it contains a function named 'Fourier_PSO'.
# 
# *** If your file is named something else (e.g., 'my_utils.py'),
# *** change 'fourier_pso' to 'my_utils' below.
try:
    from Fourier_PSO import Fourier_PSO
except ImportError:
    print("--- IMPORT ERROR ---")
    print("Could not find 'Fourier_PSO' function in 'fourier_pso.py'.")
    print("Please make sure the file 'fourier_pso.py' is in the same folder")
    print("and contains a function named 'def Fourier_PSO(...):'")
    # Re-raise the error to stop the script
    raise

# Main script logic
def main():
    # close all
    plt.close('all')

    # horizontal location of observation points for Godavari basin
    # data files for observation points and gravity anomaly must be in single collum array with multiple rows 

    # horizontal location of observation points
    x_obs_data = 'x_obs_Zhou2012_3a.dat'     

    # corresponding gravity anomalies at observation points
    gravity_anomaly_data = 'gravity_anomaly_Zhou2012_3a.dat'

    # function for density contrast 
    # MATLAB's @(z) is a lambda function in Python
    # 'exp' becomes 'np.exp' and 10^-4 becomes 1e-4 or 10**-4
    density = lambda z: (-0.4692 * np.exp(-4.078e-4 * z)) * 1000

    # Max depth 
    max_depth = 6000
    
    # calling the function for inversion
    # This now calls the imported Fourier_PSO function
    depth_inverted, grav_inverted = Fourier_PSO(x_obs_data, gravity_anomaly_data, density, max_depth)

    # (Optional) Print results to confirm successful run
    print("\n--- Script Finished ---")
    print("Inverted Depths (first 5):", depth_inverted[:5])
    print("Inverted Gravity (first 5):", grav_inverted[:5])


if __name__ == "__main__":
    main()
    plt.show()

            # %%%%%%%%%%%%%%%%% End of Code %%%%%%%%%%%%%%%%%%