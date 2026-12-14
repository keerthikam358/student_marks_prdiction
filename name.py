# Student Marks Prediction using Linear Regression

# Step 1: Import Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Step 2: Create Dataset
data = {
    "study_hours": [1, 2, 3, 4, 5, 6, 7, 8],
    "marks": [35, 40, 50, 55, 65, 70, 80, 90]
}

df = pd.DataFrame(data)

print("STUDENT DATASET")
print(df)

# Step 3: Split Data
X = df[["study_hours"]]
y = df["marks"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Step 4: Train Model
model = LinearRegression()
model.fit(X_train, y_train)

# Step 5: Predict Marks
y_pred = model.predict(X_test)

print("\nACTUAL MARKS:", list(y_test))
print("PREDICTED MARKS:", y_pred.round(2))

# Step 6: Model Evaluation
print("\nMODEL EVALUATION")
print("MAE:", mean_absolute_error(y_test, y_pred))
print("MSE:", mean_squared_error(y_test, y_pred))
print("R2 Score:", r2_score(y_test, y_pred))

# Step 7: Predict New Student Marks
hours = pd.DataFrame({"study_hours": [9]})
prediction = model.predict(hours)

print("\nPREDICTED MARKS FOR 9 HOURS:", round(prediction[0], 2))

# Step 8: Graph
plt.scatter(X, y, color="blue", label="Actual Marks")
plt.plot(X, model.predict(X), color="red", label="Prediction Line")

plt.xlabel("Study Hours")
plt.ylabel("Student Marks")
plt.title("Student Marks Prediction")
plt.legend()
plt.grid()
plt.show()
