import pandas as pd
import matplotlib.pyplot as plt

# Machine Learning Library
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# =========================
# STEP 1: LOAD DATASET
# =========================

df = pd.read_csv("Salary_dataset.csv")

print("Dataset Preview:")
print(df.head())

# =========================
# STEP 2: SELECT FEATURES
# =========================

# Input Feature
X = df[["YearsExperience"]]

# Target Variable
y = df["Salary"]

# =========================
# STEP 3: TRAIN TEST SPLIT
# =========================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("\nTraining Data Size:", len(X_train))
print("Testing Data Size:", len(X_test))

# =========================
# STEP 4: CREATE MODEL
# =========================

model = LinearRegression()

# =========================
# STEP 5: TRAIN MODEL
# =========================

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# =========================
# STEP 6: MAKE PREDICTIONS
# =========================

predictions = model.predict(X_test)

print("\nPredicted Salaries:")
print(predictions)

# =========================
# STEP 7: PREDICT CUSTOM VALUE
# =========================

experience = [[5]]

predicted_salary = model.predict(experience)

print(f"\nPredicted Salary for 5 Years Experience: {predicted_salary[0]:.2f}")

# =========================
# STEP 8: VISUALIZATION
# =========================

plt.figure(figsize=(10,6))

# Scatter Points
plt.scatter(
    X,
    y,
    s=100,
    alpha=0.7,
    label="Actual Salary Data"
)

# Regression Line
plt.plot(
    X,
    model.predict(X),
    linewidth=3,
    label="Regression Line"
)

# Labels
plt.xlabel("Years of Experience", fontsize=12)
plt.ylabel("Salary", fontsize=12)

# Title
plt.title("Salary Prediction using Linear Regression", fontsize=15)

# Grid
plt.grid(True)

# Legend
plt.legend()

# Auto Save Chart
plt.savefig("salary_prediction_chart.png")

# Show Plot
plt.show()