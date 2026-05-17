# Student Performance Deployment

## Project Idea
Deploying a simple Machine Learning model using FastAPI to predict if a student will pass or fail based on their study habits.

## Dataset and Features
- `hours_studied`: Number of hours the student studies per week.
- `attendance_rate`: Percentage of classes attended.
- `assignments_completed`: Number of submitted assignments.
- `passed`: Target variable (1 for Pass, 0 for Fail).

## ML Model Used
Logistic Regression from scikit-learn.

## How to Run
1. Install requirements: `pip install -r requirements.txt`
2. Train the model: `python train_model.py`
3. Run FastAPI: `uvicorn main:app --reload`
4. Go to `http://127.0.0.1:8000/docs` to test the `/predict` endpoint.