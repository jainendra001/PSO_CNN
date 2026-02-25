# ***************************************************************
# *** Python code for error energy plot   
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

##Python code for Error energy plot
# clear all -> Not typically needed in Python scripts
plt.close('all')  # Equivalent to MATLAB's 'close all'

# importing all data for error energy plot
# Note: np.loadtxt needs the full filename, including extensions (e.g., .txt, .dat)
# If your files have extensions, you must add them here.
try:
    # noise free data
    y1 = np.loadtxt('error_energy_model1_fixed_wo')
    y2 = np.loadtxt('error_energy_model1_varying_wo')
    y3 = np.loadtxt('error_energy_model2_fixed_wo')
    y4 = np.loadtxt('error_energy_model2_varying_wo')

    # noisy data
    z1 = np.loadtxt('error_energy_model1_fixed_w')
    z2 = np.loadtxt('error_energy_model1_varying_w')
    z3 = np.loadtxt('error_energy_model2_fixed_w')
    z4 = np.loadtxt('error_energy_model2_varying_w')

except IOError as e:
    print(f"Error loading data files: {e}")
    print("Please make sure the data files exist and have the correct filenames.")
    print("NOTE: If your files have extensions (e.g., 'filename.txt'), "
          "you must add them to the np.loadtxt() calls.")
    # Exit or raise error if data loading fails
    raise

# plotting the error energies for noise free data
plt.figure(1)
plt.semilogy(y1, linewidth=2)
# 'hold on' is the default behavior in Matplotlib
plt.semilogy(y2, linewidth=2)
plt.semilogy(y3, linewidth=2)
plt.semilogy(y4, linewidth=2)
plt.ylabel('Error Energy (mGal^2)')
plt.xlabel('Generation')
# plt.title('Error energy plot for noise free case')
plt.legend(['Model1 fixed density', 'Model1 varying density', 
            'Model2 fixed density', 'Model2 varying density'])

# plotting the error energies for noisy data
plt.figure(2)
plt.semilogy(z1, linewidth=2)
# 'hold on' is the default behavior in Matplotlib
plt.semilogy(z2, linewidth=2)
plt.semilogy(z3, linewidth=2)
plt.semilogy(z4, linewidth=2)
plt.ylabel('Error Energy (mGal^2)')
plt.xlabel('Generation')
# plt.title('Error energy plot for noisy case')
plt.legend(['Model1 fixed density', 'Model1 varying density', 
            'Model2 fixed density', 'Model2 varying density'])

# Display the plots
plt.show()