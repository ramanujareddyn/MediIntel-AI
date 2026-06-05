import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

print("Script started...")

df = pd.read_csv("data/heart.csv")

features = [
    "cp",
    "thalach",
    "oldpeak",
    "ca",
    "thal"
]

X = df[features]
y = df["target"]

print("Data loaded")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

print("Training model...")

model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

print("Model trained")

pred = model.predict(X_test)

acc = accuracy_score(y_test, pred)

print("Accuracy:", acc)

print("Script completed")
import matplotlib.pyplot as plt

df["target"].value_counts().plot(kind="bar")

plt.title("Heart Disease Distribution")
plt.show()