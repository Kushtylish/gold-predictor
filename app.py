from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List
import uvicorn
from predict import GoldPredictor

app = FastAPI(title="Gold Return Predictor",
              description="Predicts next month's gold return from last 12 gold and oil returns.")

predictor = GoldPredictor()

class PredictionInput(BaseModel):
    gold_returns: List[float]  # 12 values, oldest first
    oil_returns: List[float]   # 12 values, oldest first

class PredictionOutput(BaseModel):
    predicted_return: float

@app.post("/predict", response_model=PredictionOutput)
def predict(input_data: PredictionInput):
    try:
        pred = predictor.predict(input_data.gold_returns, input_data.oil_returns)
        return {"predicted_return": pred}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/health")
def health():
    return {"status": "ok"}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

