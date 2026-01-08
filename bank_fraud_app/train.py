import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression
import pickle

# Load dataset
data = pd.read_csv("data/transactions.csv")

X = data.drop("fraud", axis=1)
y = data["fraud"]

# Classification model
clf = RandomForestClassifier(n_estimators=200, random_state=42)
clf.fit(X, y)

# Regression model (risk score)
reg = LinearRegression()
reg.fit(X, y * 100)

# Save both models
pickle.dump(clf, open("model.pkl", "wb"))
pickle.dump(reg, open("risk_model.pkl", "wb"))

print("✅ model.pkl and risk_model.pkl created")
