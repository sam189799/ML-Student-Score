import pandas as pd
from sklearn.linear_model import LinearRegression

# Load dataset
data = pd.read_csv("data/student_scores.csv")

# Input and Output
X = data[["Hours"]]
y = data["Score"]

# Create model
model = LinearRegression()

# Train model
model.fit(X, y)

# Predict
prediction = model.predict([[1]])

print("Predicted Score:", prediction)