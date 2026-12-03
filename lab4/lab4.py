# %% [markdown]
# # 2D Triangular Meshes
# In lab 2, you become familiar with triangular meshes in 3D space. As mentioned in that assignment, in computer graphics, objects can be digitally represented as a triangular mesh that consists of vertices and triangles. There are many commercial software packages (e.g. Maya) that you can design an object and save it on your computer in the form of triangular mesh files.
# 
# In this programming assignment we focus on application of linear transformation in computer graphics. Since it is easier to perform linear translation in 2D space, we introduce the 2D triangular meshes here. Note that 2D triangular meshes are exactly the same as 3D triangular meshes with a difference that the vertices (points) are in a 2D space instead of 3D. The following simple "two triangle" example in programming assignment 2 is still valid with the following vertices and triangles.
# 
# <img src="images/mesh_2d.jpg">
# 
# Here we represent the above 2D triangular mesh with two matrices: vertex matrix (V) and triangles matrix (F). Note that in Programming Assignment 2 the triangle matrix was called T, but here we want to preserve T for translation. The vertex matrix (V) is an $n \times 2$ matrix that represents $n$ vertices that each vertex is a row of this matrix which is a point in 2D space. The triangle matrix (F) is an $m \times 3$ that represents $m$ triangles that each triangle is a row of this matrix which is the index of vertices that form a triangle. For example the V and F matrices for above 2D mesh is:
# 
# ```
# V = np.array([
#     [-1, -1],
#     [1, -1],
#     [1, 1],
#     [-1, 1]])
# 
# F = np.array([
#     [0, 1, 2],
#     [0, 2, 3]])
# ```
# 
# Again, this is exactly the same concept that you learned in Lab 2, with three differences:
# 
# * The vertices are points in 2D space instead of 3D
# * The vertices and triangles are rows of matrices instead of being embedded in tuples and arrays
# * The triangles matrix is named F instead of T
# 

# %% [markdown]
# ## Visualizing 2D triangular meshes in Python
# If you have not yet installed matplotlib, you can do so by following the instructions below:
# 
# In this section you will learn how to have Python draw a 2D triangular mesh. For this reason we should install the library "matplotlib" that is widely used for plotting many different functions, distributions, meshes, etc. You can install this library in the same way you did for "numpy". Windows users should open a "Command Prompt" and run the following command:
# 
# ```pip install matplotlib```
# 
# MacOS users should open a "Terminal" and run the following command:
# 
# ```pip3 install matplotlib```
# 
# Assuming you have used pip to install matplotlib into your PC the following script below will draw a 2D triangular mesh.

# %%
import numpy as np
import matplotlib.pyplot as plt

V = np.array([
    [-1, -1],
    [1, -1],
    [1, 1],
    [-1, 1]])
F = np.array([
    [0, 1, 2],
    [0, 2, 3]])

fig, ax = plt.subplots()
ax.set_aspect('equal')
ax.triplot(V[:,0], V[:,1], F, 'o-')
plt.xlim(-4,4)
plt.ylim(-4,4)
plt.show()

# %% [markdown]
# Once you run the above code in your computer a window will pop up and the mesh will be drawn as below:
# 
# <img src="images/mesh_2d_plot.png">
# 
# Note that the function "ax.triplot" takes x and y coordinate of the vertices separately. As you learned in introduction to NumPy, you can extract the first and second column of matrix V with V[ : , 0] and V[ : , 1], respectively. The function takes the triangle matrix as is. We also put the limit on x and y range (using "xlim" and "ylim" functions) for drawing window, to have a wider viewpoint.
# 
# 

# %% [markdown]
# ##  Translations as Linear Operation
# One of main operations in computer graphics is "translation". Translation means we move an object (a triangular mesh) from one point to another. In order to do that we only need to translate the vertices of the mesh, since triangles are independent of value of vertices. For example a vertex v is translated by vector t to a new coordinate of v':
# 
# $v' = v + t$
# 
# In 2D we represent a translation with a 2-dim vector (t). For example, if: $t=\begin{bmatrix}1\\2\end{bmatrix}$ and $v=\begin{bmatrix}1\\1\end{bmatrix}$, the translated vertex $v'$ is:
# 
# $v' = v + t =\begin{bmatrix}1\\1\end{bmatrix}+\begin{bmatrix}1\\2\end{bmatrix}=\begin{bmatrix}2\\3\end{bmatrix}$
# 
# But, is translation a linear operator?
# 
# To answer this question, we define a transformation $T:\mathbb{R} ^2\longrightarrow \mathbb{R} ^2$ that adds each input vector $v$ with vector $t$. Assume we have two points $v_1$ and $v_2$, and two scalars  $c_1$ and $c_2$. The transformation $T$ is linear if:
# 
# $T(c_1v_1+c_2v_2)=c_1T(v_1)+c_2T(v_2)$
# 
# We calculate the two sides of above equation. On the right-hand side we have:
# 
# $T(c_1v_1+c_2v_2)=c_1v_1+c_2v_2+t$
# 
# while on the left-hand side we have
# 
# $c_1T(v_1)+c_2T(v_2)=c_1(v_1+t)+c_2(v_2+t)=c_1v_1+c_2v_2+(c_1+c_2)t$
# 
# Since $t$ is not same as $(c_1+c_2)t$, translation is not a linear operation. In computer graphics we desire to perform all our operations as matrix multiplication, however we cannot perform it with a matrix operation, since we can only represent linear transformations as matrix operations.
# 
# Indeed, in computer graphics, we perform translation by adding an extra dimension to the point coordinate and the new coordinate system is called "Homogenous Coordinate". Here we explain how it works.
# 
# Assume we have a 2D point $v=\begin{bmatrix}v_1\\v_2\end{bmatrix}$, in homogenous coordinate this point becomes $u=\begin{bmatrix}v_1\\v_2\\1\end{bmatrix}$. The translation matrix that translates point $v$ along the vector $t$ is:
# 
# 
# $T=\begin{bmatrix}1&0&t_1\\0&1&t_2\\ 0&0&1\end{bmatrix}$
# 
# Now assume the point $v'$ is the translated point along translation vector $t$ and the point $u'$ is the same point in homogenous coordinate. Then:
# 
# $u'=Tu=
# \begin{bmatrix}1&0&t_1\\0&1&t_2\\0&0&1\end{bmatrix}
# \begin{bmatrix}v_1\\v_2\\1\end{bmatrix}=
# \begin{bmatrix}v_1+t_1\\v_2+t_2\\1\end{bmatrix}$
# 
# You got your translated point using matrix operation. Now let's try to do the same operation in Python and then plot the result.

# %%
import numpy as np
import matplotlib.pyplot as plt

V = np.array([
[-1, -1],
[1, -1],
[1, 1],
[-1, 1]])
F = np.array([
[0, 1, 2],
[0, 2, 3]])
t = np.array([1, 2]) # Translation vector

# Creating the homogenous coordinates (q) from V
n,_ = V.shape
U = np.concatenate((V, np.ones((n,1))), axis=1)

# Creating translation matrix (T) from translation vector t
T = np.eye(3)
T[0:2, 2] = t

U = U.transpose()
U_prime = T @ U
U_prime = U_prime.transpose()
V_prime = U_prime[:, 0:2] # Retrieving 2D coordinates from homogenous coordinate

fig, ax = plt.subplots()
ax.set_aspect('equal')
ax.triplot(V_prime[:,0], V_prime[:,1], F, 'o-')
plt.xlim(-4,4)
plt.ylim(-4,4)
plt.show()

# %% [markdown]
# Once you run the above program, you will get the following drawing that shows the mesh is translated along the vector $t=\begin{bmatrix}1\\2\end{bmatrix}$. Note that we created homogenous coordinates from vertex matrix (V) and named it "U". Then apply the linear transformation (T) on all points and named the translated points as "U_prime". Then we retrieved the translated version of V by removing the last dimension from "U_prime" and named it "V_prime". Here is the result of drawing the translated mesh.
# 
# <img src="images/translated_mesh.png">
# 
# Also, you may wonder why we multiplied the matrix T on transposed of homogenous coordinates. We could multiply each vector of U in a for loop. But, we can take advantage of Linear Algebra properties and multiply T by a matrix that its each column is a homogenous coordinate of a vertex.  The resulting matrix is translated of each of these vertices.
# 
# $\left[u'_1\mid u'_2\mid\dots\mid u'_n\right]=T\:\left[u_1\mid u_2\mid\dots\mid u_n\right]$
# 
# ## Scaling
# Scaling is another operation in Computer Graphics that is a linear transformation. We don't go through the steps to show you it is a linear transformation, but if you want to make sure, you can do it yourself. In 2D space we can represent a scaling by a 2x2 diagonal matrix. In computer graphics, the scaling factor is a positive and non-zero real number. Although in linear algebra we can scale each dimension with a separate scaling factor, in computer graphics we multiply all dimension by the same scaling factor to preserve the object's aspect ratio. For example the following matrix multiplies each vertex vector by 2.
# 
# $S=\begin{bmatrix}2&0\\0&2\end{bmatrix}$
# 
# In previous section, you saw that we applied the translation matrix (T) on vertices in homogenous coordinate. To be consistent, in computer graphics, we do the same for all other operations (e.g. scaling). Therefore, the scaling matrix should be 3x3 and the last diagonal term is always 1, as below.
# 
# $S=\begin{bmatrix}s&0&0\\0&s&0\\0&0&1\end{bmatrix}$
# 
# where s is the scaling factor. Here is the result of scaling the mesh by scaling factor of 2.
# 
# <img src="images/scaled_mesh.png">
# 
# ## Rotation
# Another linear transformation operation that is widely used in computer graphics is rotation. Here we only focus on 2D rotations which means simply rotating around the center of coordinates. In 3D, an object can rotate around any arbitrary vector, and it is far more complicated than the rotation matrix in 2D. As you may have seen before, rotation matrix in 2D is a 2x2 matrix as follows:
# 
# $R=\begin{bmatrix}\cos(\theta)&-\sin(\theta)\\\sin(\theta)&\cos(\theta)\end{bmatrix}$
# 
# which rotates a point in 2D around the center of coordinates in $\theta$ degrees counter-clockwise. Since we can write it as a 2x2 matrix, it is already a linear transformation in 2D. However, to be consistent, we also need to have a rotation matrix to be applied on vertices in homogenous coordinates. That is simply the following matrix:
# 
# $R=\begin{bmatrix}\cos(\theta)&-\sin(\theta)&0\\\sin(\theta)&\cos(\theta)&0\\0&0&1\end{bmatrix}$
# 
# Here is the result of rotating the mesh by 45 degrees.
# 
# <img src="images/mesh_rotated.png">
# 
# ## TRS Matrix
# You may have seen many CG animations or computer games. There are different objects in each scene. Each of these objects are created by artists in the computer game or animation company. As mentioned before, this model can be represented as a triangular mesh that has vertices and triangles information. It may have other properties such as color or type of materials which are beyond our assignment. 
# 
# Each object can be defined in its own coordinate system and the object is centered at the origin of coordinates. One of steps at the beginning of computer graphics  pipelines to make the CG images is to apply scaling, rotation and translation to bring the object in an appropriate size, state, and location in the scene.
# 
# <img src="images/srt.jpg">
# 
# Note that the order of applying the above transformation is important. We first apply the scaling, then rotation, and finally translation. Because if you do translation first, since the rotation and scaling are applied around the center of coordinate, the result will not be satisfactory. Also, we can take advantage of the linear transformation properties and multiply the matrices first, then apply the resulting matrix (TRS) to the points.
# 
# $TRS=
# \begin{bmatrix}1&0&t_1\\0&1&t_2\\ 0&0&1\end{bmatrix}
# \begin{bmatrix}\cos(\theta)&-\sin(\theta)&0\\\sin(\theta)&\cos(\theta)&0\\0&0&1\end{bmatrix}
# \begin{bmatrix}s&0&0\\0&s&0\\0&0&1\end{bmatrix}$
# 
# ## Writing 2D TRS function
# As we learned how a 2D mesh is represented and reviewed all Scaling, Translation and Rotation matrices, we can write a function to apply these linear transformation on vertices. You should complete the following "trs" function that applies the  scaling, rotation and translation on the input mesh. The inputs to this function are the matrix of vertices of a 2D triangular mesh (V), scaling factor (s), rotation in degree (theta), and finally the translation vector (t). Note that theta is in degrees. It returns the 2D triangular mesh (V_prime) which is scaled, rotated and translated.

# %%
import numpy as np

def trs(V: np.array, s: float, theta: float, t: np.array) -> np.array:  

    # Creating the homogenous coordinates (Q) from V
    n,_ = V.shape
    Q = np.concatenate((V, np.ones((n,1))), axis=1)

    #####################################
    # Create the matrix T to apply translation vector t

    T = np.array([[1, 0, t[0]],
                  [0, 1, t[1]],
                  [0, 0, 1]])

    #####################################



    #####################################
    # Create the matrix R to apply rotation of angle theta 
    # (convert degrees to radians)

    theta_rad = np.radians(theta)
    R = np.array([[np.cos(theta_rad), -np.sin(theta_rad), 0],
                  [np.sin(theta_rad), np.cos(theta_rad), 0],
                  [0, 0, 1]])

    #####################################



    #####################################
    # Create the matrix S to apply scaling with scale factor s

    S = np.array([[s, 0, 0],
                [0, s, 0],
                [0, 0, 1]])

    #####################################



    TRS = T @ R @ S
    Q = Q.T
    Q = TRS @ Q
    Q = Q.T
    V = Q[:, 0:2]

    return V


# %% [markdown]
# Once you completed this function you can test it with the following Python script:

# %%
import numpy as np
import matplotlib.pyplot as plt

V = np.array([
[-1, -1],
[1, -1],
[1, 1],
[-1, 1]])
F = np.array([
[0, 1, 2],
[0, 2, 3]])

V = trs(V, 2, 45, np.array([1,2]))

fig, ax = plt.subplots()
ax.set_aspect('equal')
ax.triplot(V[:,0], V[:,1], F, 'o-')

plt.xlim(-5,5)
plt.ylim(-5,5)
plt.show()

# %% [markdown]
# It should draw the following image for you.
# 
# <img src="images/trs_result.png">
# 
# ## EXERCISE
# Please complete the function "trs" in this notebook. Then convert this notebook to lab4.py and upload it to Gradescope. 

# %%




