import pandas as pd
import numpy as np
from scipy.io import arff
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_squared_error

# Load data
data, _ = arff.loadarff('dataset.arff')
df = pd.DataFrame(data)
df = df.apply(lambda col: col.map(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x))

y = df['count'].astype(float)

# Drop columns to get only features
X = df.drop(['count', 'casual', 'registered'], axis=1)

# Change non numeric columns into numeric
X = pd.get_dummies(X, drop_first=True)

# Scale
X_scaled = StandardScaler().fit_transform(X)

# PCA
X_pca = PCA(n_components=2).fit_transform(X_scaled)

# t-SNE
X_tsne = TSNE(n_components=2, random_state=30).fit_transform(X_scaled)

# Train and evaluate
def evaluate_model(X_data, y_data):
    #split
    X_train, X_test, y_train, y_test = train_test_split(X_data, y_data, test_size=0.2, random_state=30)
    #Random forest
    model = RandomForestRegressor(random_state=30)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    r2 = r2_score(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    return r2, rmse


r2_orig, rmse_orig = evaluate_model(X_scaled, y)
r2_pca, rmse_pca = evaluate_model(X_pca, y)
r2_tsne, rmse_tsne = evaluate_model(X_tsne, y)

print(f"Original: R^2 = {r2_orig:.3f}, RMSE = {rmse_orig:.2f}")
print(f"PCA: R^2 = {r2_pca:.3f}, RMSE = {rmse_pca:.2f}")
print(f"t-SNE: R^2 = {r2_tsne:.3f}, RMSE = {rmse_tsne:.2f}")
