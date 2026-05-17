from fastapi import FastAPI, Form
from fastapi.responses import HTMLResponse
from pydantic import BaseModel
import joblib
import pandas as pd

model = joblib.load('model.pkl')

app = FastAPI(title="Student Performance Predictor")

class StudentData(BaseModel):
    hours_studied: float
    attendance_rate: float
    assignments_completed: float

@app.post("/predict")
def predict_performance(data: StudentData):
    input_df = pd.DataFrame([data.model_dump()])
    prediction = model.predict(input_df)
    result = "Pass" if prediction[0] == 1 else "Fail"
    return {"prediction": result}


HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Student Performance Predictor</title>
    <link href="https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
            font-family: 'Poppins', sans-serif;
        }}
        body {{
            background: linear-gradient(135deg, #e0eafc, #cfdef3);
            display: flex;
            justify-content: center;
            align-items: center;
            min-height: 100vh;
            padding: 20px;
        }}
        .card {{
            background-color: #ffffff;
            padding: 40px;
            border-radius: 20px;
            box-shadow: 0 15px 35px rgba(0, 0, 0, 0.1);
            width: 100%;
            max-width: 450px;
            transition: transform 0.3s ease;
        }}
        .card:hover {{
            transform: translateY(-5px);
        }}
        h2 {{
            text-align: center;
            color: #2c3e50;
            margin-bottom: 10px;
            font-weight: 700;
            font-size: 26px;
        }}
        p.subtitle {{
            text-align: center;
            color: #7f8c8d;
            font-size: 14px;
            margin-bottom: 30px;
        }}
        .form-group {{
            margin-bottom: 22px;
        }}
        label {{
            display: block;
            margin-bottom: 8px;
            color: #34495e;
            font-weight: 500;
            font-size: 14px;
        }}
        input[type="number"] {{
            width: 100%;
            padding: 14px 16px;
            border: 2px solid #e2e8f0;
            border-radius: 10px;
            outline: none;
            font-size: 15px;
            color: #2d3748;
            transition: all 0.3s ease;
            background-color: #f8fafc;
        }}
        input[type="number"]:focus {{
            border-color: #4a90e2;
            background-color: #ffffff;
            box-shadow: 0 0 0 4px rgba(74, 144, 226, 0.1);
        }}
        button {{
            width: 100%;
            padding: 15px;
            background: linear-gradient(135deg, #4a90e2, #357abd);
            color: white;
            border: none;
            border-radius: 10px;
            font-size: 16px;
            font-weight: 600;
            cursor: pointer;
            box-shadow: 0 4px 12px rgba(74, 144, 226, 0.3);
            transition: all 0.3s ease;
            margin-top: 10px;
        }}
        button:hover {{
            background: linear-gradient(135deg, #357abd, #286090);
            box-shadow: 0 6px 20px rgba(74, 144, 226, 0.4);
        }}
        .result-box {{
            margin-top: 30px;
            padding: 18px;
            border-radius: 12px;
            text-align: center;
            font-size: 18px;
            font-weight: 600;
            animation: fadeIn 0.5s ease;
        }}
        .pass {{
            background-color: #e6f4ea;
            color: #1e7e34;
            border: 2px solid #b3e6c3;
        }}
        .fail {{
            background-color: #fce8e6;
            color: #c82333;
            border: 2px solid #fad1cc;
        }}
        @keyframes fadeIn {{
            from {{ opacity: 0; transform: translateY(10px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
    </style>
</head>
<body>

    <div class="card">
        <h2>Student Predictor</h2>
        <p class="subtitle">Enter student data to predict the final status</p>
        
        <form method="post" action="/">
            <div class="form-group">
                <label>Weekly Study Hours (1 - 10):</label>
                <input type="number" name="hours_studied" min="0" max="168" step="any" value="{hours_studied}" required placeholder="e.g. 6">
            </div>
            <div class="form-group">
                <label>Attendance Rate (50% - 100%):</label>
                <input type="number" name="attendance_rate" min="0" max="100" step="any" value="{attendance_rate}" required placeholder="e.g. 85">
            </div>
            <div class="form-group">
                <label>Completed Assignments (0 - 10):</label>
                <input type="number" name="assignments_completed" min="0" max="50" step="any" value="{assignments_completed}" required placeholder="e.g. 8">
            </div>
            <button type="submit">Predict Success Status</button>
        </form>
        
        {result_html}
    </div>

</body>
</html>
"""

@app.get("/", response_class=HTMLResponse)
def render_form():
    return HTML_TEMPLATE.format(hours_studied="", attendance_rate="", assignments_completed="", result_html="")

@app.post("/", response_class=HTMLResponse)
def handle_form(
    hours_studied: float = Form(...),
    attendance_rate: float = Form(...),
    assignments_completed: float = Form(...)
):
    input_df = pd.DataFrame([{
        'hours_studied': hours_studied,
        'attendance_rate': attendance_rate,
        'assignments_completed': assignments_completed
    }])
    prediction = model.predict(input_df)
    
    if prediction[0] == 1:
        result_html = '<div class="result-box pass">🎉 Result: Student will PASS!</div>'
    else:
        result_html = '<div class="result-box fail">❌ Result: Student might FAIL</div>'
        
    return HTML_TEMPLATE.format(
        hours_studied=hours_studied,
        attendance_rate=attendance_rate,
        assignments_completed=assignments_completed,
        result_html=result_html
    )