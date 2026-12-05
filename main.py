
from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import joblib
import pandas as pd
from pathlib import Path

# Initialize FastAPI
app = FastAPI(
    title="Student Performance Prediction",
    description="Predict student Performance Index using Linear Regression"
)

# Project directory
BASE_DIR = Path(__file__).resolve().parent

# Load trained model and scaler
model = joblib.load(BASE_DIR / "model" / "regmodel.pkl")
scaler = joblib.load(BASE_DIR / "model" / "scaling.pkl")

# Configure templates
templates = Jinja2Templates(
    directory=str(BASE_DIR / "templates")
)

# Configure static files
app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static"
)


# Home page
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={"request": request}
    )


# Prediction
@app.post("/predict", response_class=HTMLResponse)
def predict(
    request: Request,
    hours_studied: float = Form(...),
    previous_scores: float = Form(...),
    extracurricular_activities: str = Form(...),
    sleep_hours: float = Form(...),
    sample_question_papers_practiced: int = Form(...)
):

    # Validate inputs
    if (
        hours_studied < 0
        or not 0 <= previous_scores <= 100
        or not 0 <= sleep_hours <= 24
        or sample_question_papers_practiced < 0
        or extracurricular_activities not in ["Yes", "No"]
    ):
        return templates.TemplateResponse(
            request=request,
            name="index.html",
            context={
                "request": request,
                "error": "Please enter valid student details."
            },
            status_code=400
        )

    # Convert extracurricular activity to numerical value
    extracurricular = 1 if extracurricular_activities == "Yes" else 0

    # Prepare input data in the same feature order used during training
    input_data = pd.DataFrame([{
        "Hours Studied": hours_studied,
        "Previous Scores": previous_scores,
        "Extracurricular Activities": extracurricular,
        "Sleep Hours": sleep_hours,
        "Sample Question Papers Practiced": sample_question_papers_practiced
    }])

    # Scale input data
    scaled_data = scaler.transform(input_data)

    # Predict performance
    prediction = model.predict(scaled_data)[0]

    # Display result
    return templates.TemplateResponse(
        request=request,
        name="result.html",
        context={
            "request": request,
            "prediction": round(float(prediction), 2)
        }
    )


# Health check
@app.get("/health")
def health():
    return {"status": "healthy"}
