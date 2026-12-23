# Student Performance API

A small example of serving a scikit-learn model with FastAPI. It predicts whether a student will pass from study habits, through a JSON endpoint and a simple web form.

## Data and model

`model.py` generates 100 synthetic student records, trains a logistic regression model on them, and saves `data.csv` and `model.pkl`. The data is artificial, so the predictions only demonstrate the deployment.

| Field | Meaning |
|---|---|
| `hours_studied` | Study hours, 1 to 10 |
| `attendance_rate` | Classes attended, in percent |
| `assignments_completed` | Assignments submitted, 0 to 10 |
| `passed` | Target: 1 for pass, 0 for fail |

## Run it

```bash
pip install -r requirements.txt
python model.py
uvicorn main:app --reload
```

- Web form: `http://127.0.0.1:8000`
- API docs, where you can try `/predict`: `http://127.0.0.1:8000/docs`
