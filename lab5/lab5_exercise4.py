# %% [markdown]
# # ICS 6N Lab 5 - Python
# Student Name: Youssef Dessouky

# %% [markdown]
# <h1>Table of Contents<span class="tocSkip"></span></h1>
# <div class="toc"><ul class="toc-item"><li><span><a href="#ICS-6N-Lab-3---Python" data-toc-modified-id="ICS-6N-Lab-3---Python-1"><span class="toc-item-num">1&nbsp;&nbsp;</span>ICS 6N Lab 5 - Python</a></span><ul class="toc-item"><li><span><a href="#What-to-hand-in" data-toc-modified-id="What-to-hand-in-1.1"><span class="toc-item-num">1.1&nbsp;&nbsp;</span>What to hand in</a></span></li><li><span><a href="#Exercise-4" data-toc-modified-id="Exercise-4-1.2"><span class="toc-item-num">1.2&nbsp;&nbsp;</span>Exercise 4</a></span></li></ul></li></ul></div>

# %% [markdown]
# ## What to hand in
# For the exercises, go to File on the top left corner of Jupyter Notebook, and hover over the Download As... option. Download the completed exercises as .py files, and submit it to Gradescope. Submit this file under the name lab5_exercise4.py

# %% [markdown]
# Before we start, let's first import numpy.

# %%
import numpy as np

# %% [markdown]
# ___
# ## Exercise 4
# 
# (a) Recall from before in the incidence matrices section, we got the matrix $A$. 
# 

# %%
A = np.array([[0, 1, 0, 0, 0, 0],
              [1, 0, 1, 1, 1, 1],
              [0, 1, 0, 1, 1, 0],
              [1, 1, 1, 0, 1, 0],
              [0, 0, 1, 1, 0, 1],
              [0, 1, 0, 1, 1, 0]])

# %% [markdown]
# From there, state the number of ways to get from San Diego to Moscow with exactly 3 stopovers.  Simply solve $A^{4}$. Hint: use `np.linalg.matrix_power` and read off the entry in the first row and fifth column. Write how many stopovers you find in num_stopovers_SD_Moscow.

# %%
# Use np.linalg.matrix_power here
A_4 = np.linalg.matrix_power(A, 4)

# %%
num_stopovers_SD_Moscow = A_4[0, 4]

# %% [markdown]
# (b) Find the number of ways to get from San Francisco to Chicago with at most 4 stopovers. (Note, this is not the same as finding the number of ways with exactly 4 stopovers!)
# 
# Write your answer in num_stopovers_SF_Chicago.

# %%
num_stopovers_SF_Chicago = sum(np.linalg.matrix_power(A, i)[2, 3] for i in range(1, 5))

num_stopovers_SF_Chicago



