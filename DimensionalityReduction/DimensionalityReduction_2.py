import pandas as pd
import numpy as np
from scipy.io import arff
from sklearn.preprocessing import StandardScaler as scaler
from sklearn_som.som import SOM
import matplotlib.pyplot as plt

# Load data
data, _ = arff.loadarff('mnist_784.arff')
df = pd.DataFrame(data)

#Remove class column
labels = 'class'
X = df.drop(columns=[labels])

y = df[labels].astype(int)

# Samples (2000) just to make it fast
X = X.sample(n=2000, random_state=30)
y = y[X.index]

# Scale features
X_scaled = scaler().fit_transform(X)

# SOM
som = SOM(m=20, n=20, dim=784, random_state=30)
som.fit(X_scaled)

# predictions
predictions = som.predict(X_scaled)

# Visualization
plt.figure(figsize=(7, 7))
for i, x in enumerate(X_scaled):
    w = np.unravel_index(predictions[i], (20, 20))
    plt.scatter(w[0], w[1],color=plt.cm.tab10(y.iloc[i] / 10.0),s=10, alpha=0.6)

plt.title("SOM visualization")
plt.xlim([-0.5, 19.5])
plt.ylim([-0.5, 19.5])
plt.show()
