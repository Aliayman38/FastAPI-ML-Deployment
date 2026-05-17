import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

np.random.seed(42)
data_size = 100
hours_studied = np.random.randint(1, 11, data_size)
attendance_rate = np.random.randint(50, 101, data_size)
assignments_completed = np.random.randint(0, 11, data_size)

passed = ((hours_studied >= 5) & (attendance_rate >= 75) & (assignments_completed >= 5)).astype(int)

for i in range(data_size):
    if hours_studied[i] > 7 and attendance_rate[i] > 85:
        passed[i] = 1

df = pd.DataFrame({
    'hours_studied': hours_studied,
    'attendance_rate': attendance_rate,
    'assignments_completed': assignments_completed,
    'passed': passed
})

df.to_csv('data.csv', index=False)

X = df[['hours_studied', 'attendance_rate', 'assignments_completed']]
y = df['passed']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

joblib.dump(model, 'model.pkl')
print("Successfully retrained! New model.pkl and data.csv are ready.")