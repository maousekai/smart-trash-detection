import requests
import io
import sys
from PIL import Image

# Reconfigure stdout to use UTF-8 on Windows to print Vietnamese/Unicode correctly
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')

# Địa chỉ IP/Port của server
SERVER_URL = "http://localhost:5000"


def test_predict():
    print("[Test API] Bat dau test POST /predict...")
    
    # 1. Tạo một ảnh nháp ngẫu nhiên bằng PIL
    img = Image.new("RGB", (300, 300), color=(100, 200, 50))
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    img_byte_arr.seek(0)
    
    # 2. Gửi ảnh lên server qua API
    files = {
        'image': ('test_image.jpg', img_byte_arr, 'image/jpeg')
    }
    
    try:
        response = requests.post(f"{SERVER_URL}/predict", files=files)
        print(f"[Test API] Response Code: {response.status_code}")
        print(f"[Test API] Response JSON: {response.json()}")
        
        if response.status_code == 200 and response.json().get("success"):
            print("=> TEST PREDICT: PASSED ✅")
        else:
            print("=> TEST PREDICT: FAILED ❌")
    except Exception as e:
        print(f"=> TEST PREDICT: FAILED (Server chua chay?) ❌\nLoi: {str(e)}")

def test_update_levels():
    print("\n[Test API] Bat dau test POST /api/bin-levels...")
    
    payload = {
        "metal": 80,
        "paper": 45,
        "plastic": 15,
        "other": 92
    }
    
    try:
        response = requests.post(f"{SERVER_URL}/api/bin-levels", json=payload)
        print(f"[Test API] Response Code: {response.status_code}")
        print(f"[Test API] Response JSON: {response.json()}")
        
        if response.status_code == 200 and response.json().get("success"):
            print("=> TEST UPDATE LEVELS: PASSED ✅")
        else:
            print("=> TEST UPDATE LEVELS: FAILED ❌")
    except Exception as e:
        print(f"=> TEST UPDATE LEVELS: FAILED ❌\nLoi: {str(e)}")

if __name__ == "__main__":
    test_predict()
    test_update_levels()
