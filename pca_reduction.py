# ***************************************************************
# *** Python function for pca for reducing data dimension
# *** Source Code is mainly written for research purposes. The codes are
# *** having copyrights and required proper citations whenever it is used.
# *** Originated by:
# *** Mr. Arka Roy (email: arka.phy@gmail.com)
# *** Dr. Chandra Prakash Dubey (email:p.dubey48@gmail.com)
# *** Mr. M. Prasad (email:prasadgoud333@gmail.com)
# *** Crustal Processes Group, National Centre for Earth Science Studies,
# *** Ministry of Earth Sciences, Government of India
# *** Thiruvanthapuram, Kerala, India
# ***************************************************************

## Python function for pca for reducing data dimention

# consider an data set of m parameters and n models
#   For example : data=np.random.rand(m,n);
#   data dimension should be (mxn) order
import numpy as np

def pca_reduction(data):
    """
    Performs Principal Component Analysis on the input data.
    Assumes data is in (m, n) shape, where m=features and n=samples.
    """
    
    # remove the mean variable-wise (row-wise)
    # We use keepdims=True to get (m, 1) shape for broadcasting
    mean_vec = np.mean(data, axis=1, keepdims=True)
    data = data - mean_vec

    # calculate eigenvectors (loadings) W, and eigenvalues of the covariance matrix
    # np.cov assumes rows are variables, so np.cov(data) is correct for (m, n) data
    covariance_matrix = np.cov(data)
    
    # np.linalg.eig returns: 1. eigenvalues (1D array), 2. eigenvectors (as columns)
    # This is the reverse of MATLAB's [W, EvalueMatrix] output
    Evalues_vec, W_cols = np.linalg.eig(covariance_matrix)

    # order by largest eigenvalue
    # 1. Get sorting indices for eigenvalues in descending order
    sort_indices = np.argsort(Evalues_vec)[::-1]
    
    # 2. Sort eigenvalues and eigenvectors using these indices
    Evalues = Evalues_vec[sort_indices]
    W_cols_sorted = W_cols[:, sort_indices]
    
    # 3. Transpose to get eigenvectors as rows, matching MATLAB's output W
    W = W_cols_sorted.T  

    # generate PCA component space (PCA scores)
    # Use the @ operator for matrix multiplication (W @ data)
    pc = W @ data
    
    return pc, Evalues, W

# %%%%%%%%%%%%%%%%%%%%%%%%%%% End of Code %%%%%%%%%%%%%%%%%%%%%%%%%%%