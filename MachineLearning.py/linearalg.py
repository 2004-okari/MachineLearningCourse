import numpy as np

A = np.array([[1, 2], [5, 6]])
determinant = np.linalg.det(A)
print("The determinant is : \n", determinant)

inverse  = np.linalg.inv(A)
print("The inverse is : \n", inverse)

B = np.array([[4, 3], [2, 1]])
eigenvalues, eigenvectors = np.linalg.eig(B)
print("The eigenvalues are : \n", eigenvalues)
print("The eigenvectors are : \n", eigenvectors)

svd_u, svd_s, svd_v = np.linalg.svd(B)
print("The SVD U matrix is : \n", svd_u)
print("The SVD singular values are : \n", svd_s)
print("The SVD V matrix is : \n", svd_v)

