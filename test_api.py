"""
ไฟล์ทดสอบ API
รันไฟล์นี้เพื่อทดสอบการทำงานของ API
"""

import requests
import json

# URL ของ API
API_URL = "http://localhost:8000"

def test_root():
    """ทดสอบ root endpoint"""
    print("=" * 50)
    print("Testing GET /")
    print("=" * 50)
    response = requests.get(f"{API_URL}/")
    print(json.dumps(response.json(), indent=2, ensure_ascii=False))
    print()

def test_health():
    """ทดสอบ health check"""
    print("=" * 50)
    print("Testing GET /health")
    print("=" * 50)
    response = requests.get(f"{API_URL}/health")
    print(json.dumps(response.json(), indent=2, ensure_ascii=False))
    print()

def test_single_prediction():
    """ทดสอบการทำนายข้อความเดี่ยว"""
    print("=" * 50)
    print("Testing POST /predict (Single Text)")
    print("=" * 50)
    
    test_cases = [
        "I love this product! It's amazing!",
        "This is terrible. I hate it.",
        "It was okay, not great.",
        "Best experience ever!",
        "Worst service I've ever had.",
        "สินค้าดีมาก ชอบมาก!",  # ภาษาไทย (อาจไม่ได้ผลดี)
    ]
    
    for text in test_cases:
        response = requests.post(
            f"{API_URL}/predict",
            json={"text": text}
        )
        result = response.json()
        emoji = "😊" if result["sentiment"] == "positive" else "😞"
        print(f"{emoji} Text: {result['text']}")
        print(f"   Sentiment: {result['sentiment']} (score: {result['score']}, confidence: {result['confidence']:.2%})")
        print()

def test_batch_prediction():
    """ทดสอบการทำนายหลายข้อความ"""
    print("=" * 50)
    print("Testing POST /predict-batch (Multiple Texts)")
    print("=" * 50)
    
    texts = [
        "I love this!",
        "I hate that!",
        "It was okay, not great.",
        "Amazing product!",
        "Terrible service."
    ]
    
    response = requests.post(
        f"{API_URL}/predict-batch",
        json={"texts": texts}
    )
    
    results = response.json()["predictions"]
    for result in results:
        emoji = "😊" if result["sentiment"] == "positive" else "😞"
        print(f"{emoji} Text: {result['text']}")
        print(f"   Sentiment: {result['sentiment']} (score: {result['score']}, confidence: {result['confidence']:.2%})")
        print()

def main():
    """รันการทดสอบทั้งหมด"""
    print("\n🚀 เริ่มทดสอบ Twitter Sentiment Analysis API\n")
    
    try:
        test_root()
        test_health()
        test_single_prediction()
        test_batch_prediction()
        
        print("=" * 50)
        print("✅ ทดสอบทั้งหมดเสร็จสิ้น!")
        print("=" * 50)
        
    except requests.exceptions.ConnectionError:
        print("❌ Error: ไม่สามารถเชื่อมต่อกับ API ได้")
        print("กรุณาตรวจสอบว่า API กำลังรันอยู่ที่ http://localhost:8000")
        print("รัน API ด้วยคำสั่ง: python api.py")
    except Exception as e:
        print(f"❌ Error: {str(e)}")

if __name__ == "__main__":
    main()
