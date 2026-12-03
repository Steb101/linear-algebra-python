# %% [markdown]
# # Lab 7 - PCA
# ___
# In this lab, we will be exploring the use of Principal Component Analysis in a practical application: in particular, we will be utilizing PCA to fit an oriented bounding box around a set of points in 2D Cartesian space.
# 
# <img src="images/obb.gif">
# 
# In computer graphics, one practical application that can be computed for various meshes is the **oriented bounding box** or OBB. We can generally represent meshes and data as sets of points in 2D or 3D space, or point clouds. Unlike the meshes with triangles and faces that we covered before in previous labs, the points in point clouds have no particular order to them.
# 
# <img src="images/face_point_cloud.png">
# 
# In applications such as games and simulations, we need to compute a bounding box around objects for the purpose of rendering algorithms or detecting when an object collides with another. At some point, it becomes impractical to manually create bounding boxes for each object, so an OBB can be automatically computed in place using an algorithm called Principal Component Analysis (PCA). 
# 
# <img src="images/obb_model.jpg">

# %% [markdown]
# ## PCA
# ___
# Principal Component Analysis, or PCA, is a dimensionality-reduction method that is often used to reduce the dimensionality of large data sets, by transforming a large set of variables into a smaller one that still contains most of the information in the large set.
# 
# Reducing the number of variables of a data set naturally comes at the expense of accuracy, but the trick in dimensionality reduction is to trade a little accuracy for simplicity. Because smaller data sets are easier to explore and visualize and make analyzing data much easier and faster for machine learning algorithms without extraneous variables to process.
# 
# So to sum up, the idea of PCA is simple — reduce the number of variables of a data set, while preserving as much information as possible. 
# 
# While this method is often used in data science with large, multi-dimensional datasets, for the purposes of this lab, we will be making use of the PCA algorithm to extract and make use of the eigenvectors and eigenvalues of the given points below to determine a fit for an oriented bounding box around a set of 2D points.

# %% [markdown]
# ## Data
# ___
# For the purposes of this lab, the data we will be looking at in particular will be a set of 2D points.

# %%
import numpy as np
import matplotlib.pyplot as plt

# The set of points we want to compute a bounding box around.
points = np.array([(3.7, 1.7), 
                   (4.1, 3.8), 
                   (4.7, 2.9), 
                   (5.2, 2.8), 
                   (6.0, 4.0), 
                   (6.3, 3.6), 
                   (9.7, 6.3), 
                   (10.0, 4.9), 
                   (11.0, 3.6), 
                   (12.5, 6.4)])

# Visualize the points in a plot
fig, ax = plt.subplots()
ax.set_aspect('equal')
ax.plot(points[:,0], points[:,1], 'o')
plt.xlim(-6, 16)
plt.ylim(-2, 12)
plt.show()

# %% [markdown]
# ## Computing the covariance matrix
# ___
# The aim of this step is to understand how the variables of the input data set are varying from the mean with respect to each other, or in other words, to see if there is any relationship between them. Because sometimes, variables are highly correlated in such a way that they contain redundant information. So, in order to identify these correlations, we compute the covariance matrix.
# 
# The covariance matrix is a p × p symmetric matrix (where p is the number of dimensions) that has as entries the covariances associated with all possible pairs of the initial variables. For example, for a 3-dimensional data set with 3 variables x, y, and z, the covariance matrix is a 3×3 matrix of this from:
# 
# Covariance Matrix for 3-Dimensional Data
# <img src='images/cov_matrix.png'>
# 
# Since the covariance of a variable with itself is its variance (Cov(a,a)=Var(a)), in the main diagonal (Top left to bottom right) we actually have the variances of each initial variable. And since the covariance is commutative (Cov(a,b)=Cov(b,a)), the entries of the covariance matrix are symmetric with respect to the main diagonal, which means that the upper and the lower triangular portions are equal.
# 
# What do the covariances that we have as entries of the matrix tell us about the correlations between the variables?
# 
# It’s actually the sign of the covariance that matters :
# 
# * if positive then : the two variables increase or decrease together (correlated)
# * if negative then : One increases when the other decreases (Inversely correlated)
# 
# Now, that we know that the covariance matrix is not more than a table that summaries the correlations between all the possible pairs of variables, let's compute the covariance matrix for our set of points.
# 
# You can do this easily in NumPy, but a good reference to consult would be the following link: https://numpy.org/doc/stable/reference/generated/numpy.cov.html

# %%
covariance_matrix = np.cov(points, rowvar=0, bias=1)

# %% [markdown]
# Let's check out the values of the covariance matrix below:

# %%
covariance_matrix

# %% [markdown]
# In this case, since our data is two-dimensional, our covariance matrix will be in the format:
# 
# $\begin{pmatrix}
# Cov(x, x) & Cov(x, y)  \\
# Cov(y, x) & Cov(y, y)  \\
# \end{pmatrix}$
# 
# From the matrix, we can see that the variance of the points along the x-axis is $9.0836$, the variance of the points along the y-axis is $2.016$, and from the values of $Cov(x, y)$ and $Cov(y, x)$ at $3.365$, you can see that there is a positive correlation between x and y. This is apparent by taking a look at the distribution of points in the plot generated before.

# %% [markdown]
# ## Eigendecomposition
# ___
# Geometrically speaking, principal components represent the directions of the data that explain a maximal amount of variance, that is to say, the lines that capture most information of the data. The relationship between variance and information here, is that, the larger the variance carried by a line, the larger the dispersion of the data points along it, and the larger the dispersion along a line, the more the information it has. To put all this simply, just think of principal components as new axes that provide the best angle to see and evaluate the data, so that the differences between the observations are better visible.
# 
# Once we have the covariance matrix, we can retrieve the eigenvectors and eigenvalues to find the principal components of our data. Before getting to the explanation of these concepts, let's first understand what do we mean by principal components.
# 
# Principal components are new variables that are constructed as linear combinations or mixtures of the initial variables. These combinations are done in such a way that the new variables (i.e., principal components) are uncorrelated and most of the information within the initial variables is squeezed or compressed into the first components. So, the idea is 10-dimensional data gives you 10 principal components, but PCA tries to put maximum possible information in the first component, then maximum remaining information in the second and so on, until having something like shown in the screen plot below.
# 
# <img src='images/pca_plot.png'>
# 
# Organizing information in principal components this way, allows to determine which components have a low amount of information. An important thing to realize here is that, the principal components are less interpretable and don't have any real meaning since they are constructed as linear combinations of the initial variables.
# 
# Below, we can start using the np.linalg.eig function to retrieve the eigenvalues and eigenvectors from our covariance matrix for later use. The NumPy documentation remains an excellent source to consult for this purpose: https://numpy.org/doc/stable/reference/generated/numpy.linalg.eig.html

# %%
# Perform eigendecomposition to find the eigenvalues and eigenvectors respectively
D, P = np.linalg.eig(covariance_matrix)

# Since the eig function returns a vector of diagonals for D, make a diagonal matrix.
D = np.diagflat(D)

# Get P_inv by transposing P, since it is an orthogonal matrix
P_inv = P.T

# %%
P

# %%
D

# %%
P_inv

# %% [markdown]
# Let's double check and confirm to see if $P D P^{-1}$ equals the original covariance matrix.

# %%
P @ D @ P_inv

# %%
covariance_matrix

# %% [markdown]
# ## Visualize the bounding box
# ___
# Principal components are constructed in such a manner that the first principal component accounts for the largest possible variance in the data set. For example, let's assume that the scatter plot of our data set is as shown below, can we guess the first principal component? Yes, it's approximately the line that matches the purple marks because it goes through the origin and it's the line in which the projection of the points (red dots) is the most spread out. Or mathematically speaking, it's the line that maximizes the variance (the average of the squared distances from the projected points (red dots) to the origin).
# 
# <img src='images/pca_animated.gif'>
# 
# The second principal component is calculated in the same way, with the condition that it is uncorrelated with (i.e., perpendicular to) the first principal component and that it accounts for the next highest variance.
# 
# This continues until a total of p principal components have been calculated, equal to the original number of variables.
# 
# Now that we understood what we mean by principal components, let's go back to eigenvectors and eigenvalues. What you firstly need to know about them is that they always come in pairs, so that every eigenvector has an eigenvalue. And their number is equal to the number of dimensions of the data. For example, for a 3-dimensional data set, there are 3 variables, therefore there are 3 eigenvectors with 3 corresponding eigenvalues.
# 
# Without further ado, it is eigenvectors and eigenvalues who are behind all the magic explained above, because the eigenvectors of the Covariance matrix are actually the directions of the axes where there is the most variance(most information) and that we call Principal Components. And eigenvalues are simply the coefficients attached to eigenvectors, which give the amount of variance carried in each Principal Component.
# 
# By ranking your eigenvectors in order of their eigenvalues, highest to lowest, you get the principal components in order of significance.
# 
# From here, you can start to see how using these ranked eigenvectors start to become useful when it comes to finding the best orientation for a bounding box fit on a set of data. By running PCA, we can find the eigenvectors that represent the axes of greatest variance such that we can orient and rotate a box to fit around the data.
# 
# Below, we can retrieve the eigenvectors $v_{1}$ and $v_{2}$ for our bounding box axes.

# %%
v1 = P[:, 0]
v2 = P[:, 1]

# %%
v1

# %%
v2

# %% [markdown]
# Here we can visualize the eigenvectors $v_{1}$ and $v_{2}$ when plotted alongside our original set of points.

# %%
# Visualize the axes
fig, ax = plt.subplots()
ax.set_aspect('equal')
ax.plot(points[:,0], points[:,1], 'o')
scaling_factor = 10  # Scale the vectors by 10 so we can see them in the plot
ax.arrow(0.0, 0.0, v1[0] * scaling_factor, v1[1] * scaling_factor, lw=2, 
         head_width=0.5, head_length=0.7, fc='red', alpha=0.5, ec='red', label='v1')
ax.arrow(0.0, 0.0, v2[0] * scaling_factor, v2[1] * scaling_factor, lw=2, 
         head_width=0.5, head_length=0.7, fc='green', alpha=0.5, ec='green', label='v2')
plt.xlim(-6, 16)
plt.ylim(-2, 12)
plt.show()

# %% [markdown]
# Now that we have the eigenvectors for the bounding box, we have to determine the points that represent the boundaries of the bounding box. 
# 
# We can find these points by finding out the minimum and maximum scalar projections of the points onto the eigenvectors. We can do this easily by using the eigenvectors as a rotation matrix and finding the minimum and maximal points.

# %%
# Use the eigenvectors as a linear transformation to rotate the points 
# so they align with the x and y axes provided by the eigenvectors
rotated_points = np.dot(points, P)

fig, ax = plt.subplots()
ax.set_aspect('equal')
ax.plot(rotated_points[:,0], rotated_points[:,1], 'o')
plt.xlim(-6, 16)
plt.ylim(-2, 12)
plt.show()

# %% [markdown]
# Now we find the minimum and maximum points that represent the boundaries of the bounding box, and we can calculate the corners, that is, the width and height of the bounding box from a center point.

# %%
# Get the minimum and maximum x and y within the rotated points
min_rotated = np.min(rotated_points, axis=0)
max_rotated = np.max(rotated_points, axis=0)
diff = (max_rotated - min_rotated) * 0.5

# Find the center of the bounding box, which is halfway between the min and max x, y
center = min_rotated + diff

# Get the 4 corners by subtracting and adding half the bounding 
# boxes height and width to the center.
corners = np.array([center + [-diff[0], -diff[1]],
                    center + [diff[0], -diff[1]],
                    center + [diff[0], diff[1]],
                    center + [-diff[0], diff[1]],
                    center + [-diff[0], -diff[1]]])

# Use the the inverse of the eigenvectors as a rotation matrix and
# rotate the corners and the center back.
corners = np.dot(corners, P_inv)
center = np.dot(center, P_inv)

# Create a plot and visualize the bounding box.
fig = plt.figure(figsize=(12,12))
ax = fig.add_subplot(111)
ax.scatter(points[:,0], points[:,1])
ax.scatter(center[0], center[1])    
ax.plot(corners[:,0], corners[:,1],  '-')
plt.axis('equal')
plt.show()

# %% [markdown]
# ## Exercise
# Now, using the examples and what you've learned following this lab, fill out a function that performs PCA on a set of m x n points, returning the principal components P of the given points.

# %%
def calc_PCA(points: np.array) -> np.array:
    # Generate a covariance matrix
    points_mean = points.mean(axis=0)
    points_centered = points - points_mean
    covariance_matrix = np.cov(points_centered, rowvar=False)

    # Perform eigendecomposition
    eigenvalues, eigenvectors = np.linalg.eig(covariance_matrix)
    
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues_sorted = eigenvalues[idx]
    eigenvectors_sorted = eigenvectors[:, idx]

    P = eigenvectors_sorted

    return P

# %% [markdown]
# You can visually check the results of your exercise by running the sample cases below.

# %%
def visualize_2D_points(points: np.array, P: np.array):
    v1 = P[:, 0]
    v2 = P[:, 1]
    fig, ax = plt.subplots()
    ax.set_aspect('equal')
    ax.plot(points[:,0], points[:,1], 'o')
    scaling_factor = 10  # Scale the vectors by 10 so we can see them in the plot
    ax.arrow(0.0, 0.0, v1[0] * scaling_factor, v1[1] * scaling_factor, lw=2, 
             head_width=0.5, head_length=0.7, fc='red', alpha=0.5, ec='red', label='v1')
    ax.arrow(0.0, 0.0, v2[0] * scaling_factor, v2[1] * scaling_factor, lw=2, 
             head_width=0.5, head_length=0.7, fc='green', alpha=0.5, ec='green', label='v2')
    plt.show()
    
# Some sample points to test.
points1 = np.array([(23, 21), (1, 35), (39, 36), (21, 39), 
                    (38, 19), (4, 18), (36, 28), (24, 6), 
                    (7, 9), (12, 30), (19, 4), (32, 10), 
                    (26, 37), (18, 19), (12, 1), (17, 14), 
                    (7, 32), (3, 26), (11, 22), (33, 34)])
points2 = np.array([(1, 1), (2, 2), (3, 3.5), (4, 4), 
                    (5, 5), (5.5, 6), (7, 7.5), (8, 8), 
                    (9, 9), (10, 10), (11, 11), (12, 12)])
points3 = np.dot(points, np.array([[np.cos(np.pi/2), -np.sin(np.pi/2)],
                                   [np.sin(np.pi/2), np.cos(np.pi/2)]]))
visualize_2D_points(points, calc_PCA(points))
visualize_2D_points(points1, calc_PCA(points1))
visualize_2D_points(points2, calc_PCA(points2))
visualize_2D_points(points3, calc_PCA(points3))

# %% [markdown]
# ### References:
# 
# These exercises and explanations were borrowed and modified from  
# 
# * https://builtin.com/data-science/step-step-explanation-principal-component-analysis
# * https://blog.bioturing.com/2018/06/14/principal-component-analysis-explained-simply/
# * https://hewjunwei.wordpress.com/2013/01/26/obb-generation-via-principal-component-analysis/
# 
# which remain great resources to consult for further information on PCA and OBBs.

# %%




