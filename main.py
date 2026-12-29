
from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
import pickle
import numpy as np

app = FastAPI()

# Load trained model
with open("iris_pipeline.pkl", "rb") as file:
    model = pickle.load(file)

# Templates and static files
templates = Jinja2Templates(directory="templates")

app.mount("/static", StaticFiles(directory="static"), name="static")

# Iris class names
iris_names = [
    "Iris Setosa",
    "Iris Versicolor",
    "Iris Virginica"
]



@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        "index.html",
        {"request": request, "prediction": None}
    )


@app.post("/predict")
def predict(
    request: Request,
    sepal_length: float = Form(...),
    sepal_width: float = Form(...),
    petal_length: float = Form(...),
    petal_width: float = Form(...)
):

    features = np.array([[
        sepal_length,
        sepal_width,
        petal_length,
        petal_width
    ]])

    prediction = model.predict(features)[0]

    # Convert prediction into flower name
    if isinstance(prediction, (int, np.integer)):
        result = iris_names[int(prediction)]
    else:
        result = str(prediction)

    return templates.TemplateResponse(
        "index.html",
        {
            "request": request,
            "prediction": result
        }
    )
