import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import accuracy_score



# STEP 1: Synthetic Data Creation (with Noise for realism)

np.random.seed(42)
n = 200

# slope: 0~45 degrees
slope = np.random.uniform(0, 45, n)

# base logistic probability (smooth S-curve)
p = 1 / (1 + np.exp(-(0.2 * slope - 4)))

# add realistic noise
noise = np.random.normal(0, 0.12, n)   # noise level adjustable
p_noisy = np.clip(p + noise, 0, 1)

# label: random draw based on noisy probabilities
labels = (np.random.rand(n) < p_noisy).astype(int)



# STEP 2: Save to CSV

df = pd.DataFrame({"slope": slope, "landslide": labels})
df.to_csv("landslide_data.csv", index=False)
print("CSV saved as landslide_data.csv")



# STEP 3: Load CSV & Train/Test Split

dataset = pd.read_csv("landslide_data.csv")

X = dataset["slope"].values.reshape(-1, 1)
y = dataset["landslide"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2
)

print("Train/Test split completed")


# STEP 4: Models (Linear, Logistic, Ridge)


# Linear Regression
lin = LinearRegression()
lin.fit(X_train, y_train)
lin_pred = (lin.predict(X_test) > 0.5).astype(int)
lin_acc = accuracy_score(y_test, lin_pred)
print("Linear accuracy:", lin_acc)


# Logistic Regression
logi = LogisticRegression()
logi.fit(X_train, y_train)
logi_pred = logi.predict(X_test)
logi_acc = accuracy_score(y_test, logi_pred)
print("Logistic accuracy:", logi_acc)


# Ridge Regression (with alpha tuning)

alphas = [0, 0.1, 1, 10, 50, 100]
ridge_scores = []

for a in alphas:
    model = LinearRegression() if a == 0 else Ridge(alpha=a)
    model.fit(X_train, y_train)
    pred = (model.predict(X_test) > 0.5).astype(int)
    ridge_scores.append(accuracy_score(y_test, pred))

print("Ridge accuracy scores:", ridge_scores)



# STEP 5: Visualization (3 Graphs)

# 1) Scatter + Logistic curve
grid = np.linspace(0, 45, 200).reshape(-1, 1)
logi_curve = logi.predict_proba(grid)[:, 1]

plt.scatter(X, y, color="blue", alpha=0.6)
plt.plot(grid, logi_curve, color="red")
plt.title("Slope vs Landslide Probability")
plt.xlabel("Slope (deg)")
plt.ylabel("Probability")
plt.show()


# 2) Linear vs Logistic comparison
lin_line = lin.predict(grid)

plt.plot(grid, lin_line, label="Linear", color="green")
plt.plot(grid, logi_curve, label="Logistic", color="red")
plt.title("Linear vs Logistic Regression Comparison")
plt.xlabel("Slope (deg)")
plt.ylabel("Prediction")
plt.legend()
plt.show()


# 3) Ridge alpha vs accuracy curve

plt.plot(alphas, ridge_scores, marker="o")
plt.title("Ridge Alpha vs Accuracy")
plt.xlabel("alpha")
plt.ylabel("accuracy")
plt.ylim(0, 1)
plt.show()
