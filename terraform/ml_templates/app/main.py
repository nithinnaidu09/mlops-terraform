from fastapi import FastAPI
from pydantic import BaseModel
from app.pipeline_runner import train_xgboost_model

app = FastAPI()

class TrainRequest(BaseModel):
    command: str

@app.post("/train")
async def train_model(request: TrainRequest):
    try:
        result = train_xgboost_model()
        return {"status": "success", "message": result}
    except Exception as e:
        return {"status": "error", "message": str(e)}
