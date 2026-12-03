# %% [markdown]
# # ICS 6N Lab 3 - Python
# Student Name:   
# Student ID:   

# %% [markdown]
# ## What to hand in
# Go to File on the top left corner of Jupyter Notebook, and hover over the Download As... option. Download this completed lab as a .py file, and submit it to Gradescope. Make sure the .py file is named lab3_exercise7.py

# %%
import numpy as np
import sympy as sp

# %% [markdown]
# ___
# ## Exercise 7
# (a) Create a linking matrix L which contains the information of which site links to which just as we did in the popularity example. Remember to normalize, and be sure that your input is exact (for example, make sure you enter 1/3 instead of .333 - this is important for part b, since our columns must sum to 1). Save L as a NumPy array.

# %%
L = np.array([
    [0, 1, 1, 1],  # Jane's column
    [1, 0, 1, 0],  # Charlie's column
    [1, 1, 0, 1],  # Mary's column
    [0, 1, 1, 0]   # Fred's column
], dtype=float)

L = L / np.sum(L, axis=0)


# %% [markdown]
# (b) Use the rref command to find all solutions x to the matrix equation $(L - I)x = 0$. Save the row-reduced form to the variable z7. (If you get something like "Empty matrix: 5-by-0", be sure to double check your answer to part a!).
# 
# 
# Note: Due to floating point approximation errors, you may get an incorrect row-reduced form. You can avoid this by specifying a parameter for rref:
# 
# `z7 = A.rref(iszerofunc=lambda x:abs(x)<10**-10)`

# %%
L_sym = sp.Matrix(L)
I_sym = sp.Matrix(np.eye(L.shape[0]))

A = L_sym - I_sym
x = sp.symbols('x:4')


z7 = A.rref(iszerofunc=lambda x: abs(x) <10**-10)
z7 = z7[0]

# %% [markdown]
# (c) Whose website has the highest PageRank? Explain your answer, especially in light of any negative
# numbers which may have arisen in part (b). List the remaining websites in order of decreasing PageRank.

# %% [markdown]
# **Type in your response to exercise 7 here:** 
# The person with the highest PageRank would be Jane. The value of Jane was a 2.0 which was determined using the rref output. Teh remaining people listed in decending order are:
# charlie(1.5), Mary (1.5), and Fred at the bottom with a PageRank of 1.
# 

# %% [markdown]
# ___

# %% [markdown]
# In practice L is often huge. So a question to mull over is how can we solve $Lr = r$ for problems of huge size? Working in our favor is the fact that that most entries of L are 0. Such an L is called a sparse matrix, and a major branch of mathematics research is exploiting this to find a solution. What do we do? A hint: Gaussian Elimination (row reduction) will not work. Later in these assignments we shall get a glimpse of something that does.

# %%




