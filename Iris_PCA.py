from sklearn.datasets import load_iris
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
import pandas as pd
import matplotlib.pyplot as plt
import mpl_toolkits.mplot3d
import numpy as np

# Load the dataset as a pandas object
iris = load_iris(as_frame=True)

# Standardization isn't strictly necessary here
# since all features share the same unit, buy
#  we'll apply it just for practice.

scaler = StandardScaler()
standar_data = scaler.fit_transform(iris.data)

# Find all the principal components
parameters = PCA(n_components=4).fit(standar_data)
all_components = parameters.transform(standar_data)

# Here we are showing all the PCs variances
# We can analyse that we have most of the variance in the first PC
# and maybe it can be the only one we need
tabela = pd.DataFrame({
    "Component": [f"PC{i+1}" for i in range(4)],
    "Variance (%)": parameters.explained_variance_ratio_
})
print(tabela)

print("\n")
print("\n")
print("\n")

# Just to visualize and analyse we'll show the First, first and second
# and the last one will show the first three


# Only the first
fig = plt.figure(1, figsize=(8, 6))
ax = fig.add_subplot(111)

first_component = all_components[:,:1]
zeros = np.zeros(first_component[:, 0].shape)

scatter = ax.scatter(
    first_component[:, 0],
    zeros,
    c=iris.target,
    s=40,
)

ax.set(
    title="First principal components",
    xlabel="1st Principal Component",
)

ax.xaxis.set_ticklabels([])

legend1 = ax.legend(
    scatter.legend_elements()[0],
    iris.target_names.tolist(),
    loc="upper right",
    title="Classes",
)
ax.add_artist(legend1)

plt.show()

print("\n")
print("\n")
print("\n")

# Only first and the second
fig = plt.figure(1, figsize=(8, 6))
ax = fig.add_subplot(111)

first_two_components = all_components[:,:2]
scatter = ax.scatter(
    first_two_components[:, 0],
    first_two_components[:, 1],
    c=iris.target,
    s=40,
)

ax.set(
    title="First two principal components",
    xlabel="1st Principal Component",
    ylabel="2nd Principal Component",
)

ax.xaxis.set_ticklabels([])
ax.yaxis.set_ticklabels([])

legend1 = ax.legend(
    scatter.legend_elements()[0],
    iris.target_names.tolist(),
    loc="upper right",
    title="Classes",
)
ax.add_artist(legend1)

plt.show()

# The first three
fig = plt.figure(1, figsize=(8, 6))
ax = fig.add_subplot(111, projection="3d", elev=-150, azim=110 )

first_three_components = all_components[:,:3]
scatter = ax.scatter(
    first_three_components[:, 0],
    first_three_components[:, 1],
    first_three_components[:, 2],
    c=iris.target,
    s=40,
)

ax.set(
    title="First three principal components",
    xlabel="1st Principal Component",
    ylabel="2nd Principal Component",
    zlabel="3rd Principal Component",
)

ax.xaxis.set_ticklabels([])
ax.yaxis.set_ticklabels([])
ax.zaxis.set_ticklabels([])

legend1 = ax.legend(
    scatter.legend_elements()[0],
    iris.target_names.tolist(),
    loc="upper right",
    title="Classes",
)
ax.add_artist(legend1)

plt.show()
