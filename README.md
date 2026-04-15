# Twitter Sentiment Analysis API

API สำหรับวิเคราะห์ความรู้สึกของข้อความ (Sentiment Analysis) โดยใช้ Machine Learning

## 🚀 การติดตั้งและใช้งาน

### 1. ติดตั้ง Dependencies

```bash
pip install -r requirements.txt
```

### 2. เทรนโมเดล

รันทุก cells ใน notebook `twitter-analyze.ipynb` เพื่อ:
- เทรนโมเดล Machine Learning
- บันทึกโมเดลและ vectorizer

ไฟล์ที่จะถูกสร้าง:
- `vectorizer.pkl` - TF-IDF vectorizer
- `model_logreg.pkl` - Logistic Regression model (ใช้เป็นโมเดลหลัก)
- `model_svm.pkl` - SVM model
- `model_bernoulli.pkl` - BernoulliNB model

### 3. รัน API Server

```bash
python api.py
```

หรือใช้ uvicorn โดยตรง:

```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```

API จะรันที่: `http://localhost:8000`

## 📖 API Documentation

เมื่อรัน API แล้ว สามารถดู documentation ได้ที่:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

## 🔌 API Endpoints

### 1. GET `/`
ข้อมูลพื้นฐานของ API

### 2. GET `/health`
ตรวจสอบสถานะของ API

### 3. POST `/predict`
วิเคราะห์ความรู้สึกของข้อความเดี่ยว

**Request Body:**
```json
{
  "text": "I love this product!"
}
```

**Response:**
```json
{
  "text": "I love this product!",
  "sentiment": "positive",
  "score": 1,
  "confidence": 0.89
}
```

### 4. POST `/predict-batch`
วิเคราะห์ความรู้สึกของหลายข้อความพร้อมกัน

**Request Body:**
```json
{
  "texts": [
    "I love this!",
    "I hate that!",
    "It was okay, not great."
  ]
}
```

**Response:**
```json
{
  "predictions": [
    {
      "text": "I love this!",
      "sentiment": "positive",
      "score": 1,
      "confidence": 0.92
    },
    {
      "text": "I hate that!",
      "sentiment": "negative",
      "score": 0,
      "confidence": 0.88
    },
    {
      "text": "It was okay, not great.",
      "sentiment": "negative",
      "score": 0,
      "confidence": 0.65
    }
  ]
}
```

## 🧪 ทดสอบ API

### ใช้ curl

```bash
# ทดสอบข้อความเดี่ยว
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d "{\"text\": \"I love this product!\"}"

# ทดสอบหลายข้อความ
curl -X POST "http://localhost:8000/predict-batch" \
  -H "Content-Type: application/json" \
  -d "{\"texts\": [\"I love this!\", \"I hate that!\"]}"
```

### ใช้ Python

```python
import requests

# ทดสอบข้อความเดี่ยว
response = requests.post(
    "http://localhost:8000/predict",
    json={"text": "I love this product!"}
)
print(response.json())

# ทดสอบหลายข้อความ
response = requests.post(
    "http://localhost:8000/predict-batch",
    json={"texts": ["I love this!", "I hate that!"]}
)
print(response.json())
```

### ใช้ JavaScript/Fetch

```javascript
// ทดสอบข้อความเดี่ยว
fetch('http://localhost:8000/predict', {
  method: 'POST',
  headers: {
    'Content-Type': 'application/json',
  },
  body: JSON.stringify({
    text: 'I love this product!'
  })
})
.then(response => response.json())
.then(data => console.log(data));
```

## 📊 โมเดล

โปรเจกต์นี้เทรนและเปรียบเทียบ 3 โมเดล:
1. **Logistic Regression** (ใช้ใน API) - มักให้ผลลัพธ์ดีที่สุด
2. **Support Vector Machine (SVM)**
3. **Bernoulli Naive Bayes**

โมเดลถูกเทรนด้วยข้อมูล Twitter 1.6 ล้านทวีต และใช้ TF-IDF vectorization

## 🎯 Features

- ✅ วิเคราะห์ความรู้สึก Positive/Negative
- ✅ รองรับข้อความเดี่ยวและหลายข้อความ
- ✅ คำนวณความมั่นใจ (confidence score)
- ✅ CORS enabled (เรียกใช้จาก frontend ได้)
- ✅ API Documentation (Swagger/ReDoc)
- ✅ Fast and lightweight

## 🚢 Deployment

### Deploy บน Heroku

1. สร้างไฟล์ `Procfile`:
```
web: uvicorn api:app --host 0.0.0.0 --port $PORT
```

2. Deploy:
```bash
git init
git add .
git commit -m "Initial commit"
heroku create your-app-name
git push heroku main
```

### Deploy บน Railway/Render

อัปโหลดโค้ดและตั้งค่า:
- Start Command: `uvicorn api:app --host 0.0.0.0 --port $PORT`
- Python Version: 3.11+

## 📝 License

MIT License
