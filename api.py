from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import pickle
from typing import List

app = FastAPI(
    title="Twitter Sentiment Analysis API",
    description="API สำหรับวิเคราะห์ความรู้สึกของข้อความ (Positive/Negative)",
    version="1.0.0"
)

# เปิดใช้งาน CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# โหลดโมเดลและ vectorizer
try:
    with open('vectorizer.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    
    with open('model_logreg.pkl', 'rb') as f:
        model = pickle.load(f)
    
    print("Models loaded successfully!")
except FileNotFoundError:
    print("Error: Model files not found. Please run the notebook first to train and save models.")
    vectorizer = None
    model = None

# Pydantic models
class TweetInput(BaseModel):
    text: str
    
    class Config:
        json_schema_extra = {
            "example": {
                "text": "I love this product! It's amazing!"
            }
        }

class TweetBatchInput(BaseModel):
    texts: List[str]
    
    class Config:
        json_schema_extra = {
            "example": {
                "texts": [
                    "I love this!",
                    "I hate that!",
                    "It was okay, not great."
                ]
            }
        }

class PredictionResponse(BaseModel):
    text: str
    sentiment: str
    score: int
    confidence: float

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]

# Helper functions
def clean_text(text: str) -> str:
    """ทำความสะอาดข้อความ"""
    return text.lower()

def predict_sentiment(text: str):
    """ทำนายความรู้สึกของข้อความ"""
    if vectorizer is None or model is None:
        raise HTTPException(status_code=500, detail="Models not loaded")
    
    # ทำความสะอาดข้อความ
    clean = clean_text(text)
    
    # แปลงเป็น vector
    vec = vectorizer.transform([clean])
    
    # ทำนาย
    prediction = model.predict(vec)[0]
    
    # คำนวณความมั่นใจ
    if hasattr(model, 'predict_proba'):
        probabilities = model.predict_proba(vec)[0]
        confidence = float(max(probabilities))
    elif hasattr(model, 'decision_function'):
        decision = model.decision_function(vec)[0]
        # แปลง decision function เป็น probability-like score
        confidence = float(1 / (1 + abs(decision)))
    else:
        confidence = 1.0
    
    sentiment = "positive" if prediction == 1 else "negative"
    
    return {
        "text": text,
        "sentiment": sentiment,
        "score": int(prediction),
        "confidence": confidence
    }

# API Endpoints
@app.get("/")
def read_root():
    """หน้าแรกของ API"""
    return {
        "message": "Twitter Sentiment Analysis API",
        "version": "1.0.0",
        "status": "running" if model is not None else "models not loaded",
        "endpoints": {
            "GET /": "หน้าแรก",
            "POST /predict": "วิเคราะห์ความรู้สึกของข้อความเดี่ยว",
            "POST /predict-batch": "วิเคราะห์ความรู้สึกของข้อความหลายๆ ข้อความ",
            "GET /health": "ตรวจสอบสถานะ API",
            "GET /docs": "API Documentation (Swagger UI)",
            "GET /redoc": "API Documentation (ReDoc)"
        }
    }

@app.get("/health")
def health_check():
    """ตรวจสอบสถานะของ API"""
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "models_loaded": model is not None,
        "vectorizer_loaded": vectorizer is not None
    }

@app.post("/predict", response_model=PredictionResponse)
def predict_single(tweet: TweetInput):
    """
    วิเคราะห์ความรู้สึกของข้อความเดี่ยว
    
    - **text**: ข้อความที่ต้องการวิเคราะห์
    
    Returns:
    - **text**: ข้อความต้นฉบับ
    - **sentiment**: ความรู้สึก (positive/negative)
    - **score**: คะแนน (0=negative, 1=positive)
    - **confidence**: ความมั่นใจ (0.0-1.0)
    """
    try:
        result = predict_sentiment(tweet.text)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/predict-batch", response_model=BatchPredictionResponse)
def predict_batch(tweets: TweetBatchInput):
    """
    วิเคราะห์ความรู้สึกของข้อความหลายๆ ข้อความพร้อมกัน
    
    - **texts**: รายการของข้อความที่ต้องการวิเคราะห์
    
    Returns:
    - **predictions**: รายการผลการวิเคราะห์แต่ละข้อความ
    """
    try:
        results = []
        for text in tweets.texts:
            result = predict_sentiment(text)
            results.append(result)
        return {"predictions": results}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting Twitter Sentiment Analysis API...")
    print("📖 API Documentation: http://localhost:8000/docs")
    print("📖 Alternative Docs: http://localhost:8000/redoc")
    uvicorn.run(app, host="0.0.0.0", port=8000)
