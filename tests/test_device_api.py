import requests
import sys

# Reconfigure stdout to use UTF-8 on Windows
if sys.platform.startswith('win'):
    sys.stdout.reconfigure(encoding='utf-8')

SERVER_URL = "http://localhost:5000"

def test_heartbeat():
    print("[Test Device API] Bắt đầu test POST /api/device-heartbeat...")
    
    # 1. Gửi heartbeat cho controller
    payload_controller = {
        "device_id": "controller",
        "ip": "192.168.1.105"
    }
    
    # 2. Gửi heartbeat cho camera
    payload_camera = {
        "device_id": "camera",
        "ip": "192.168.1.106"
    }
    
    try:
        res_ctrl = requests.post(f"{SERVER_URL}/api/device-heartbeat", json=payload_controller)
        res_cam = requests.post(f"{SERVER_URL}/api/device-heartbeat", json=payload_camera)
        
        print(f"[Controller HB] Code: {res_ctrl.status_code}, Res: {res_ctrl.json()}")
        print(f"[Camera HB] Code: {res_cam.status_code}, Res: {res_cam.json()}")
        
        if res_ctrl.status_code == 200 and res_cam.status_code == 200:
            print("=> TEST HEARTBEAT: PASSED ✅")
            return True
        else:
            print("=> TEST HEARTBEAT: FAILED ❌")
            return False
    except Exception as e:
        print(f"=> TEST HEARTBEAT: FAILED (Server chưa chạy?) ❌\nLỗi: {str(e)}")
        return False

def test_config_api():
    print("\n[Test Device API] Bắt đầu test Cấu hình thiết bị...")
    
    # 1. Lưu cấu hình mới qua POST /api/device-config
    new_config = {
        "wifi_ssid": "SmartBin_WiFi_Test",
        "wifi_password": "supersecretpassword",
        "server_host": "192.168.1.100:5000",
        "cam_host": "192.168.1.106",
        "trash_threshold": 18
    }
    
    try:
        # Cập nhật config
        res_save = requests.post(f"{SERVER_URL}/api/device-config", json=new_config)
        print(f"[Save Config] Code: {res_save.status_code}, Res: {res_save.json()}")
        
        # 2. Lấy cấu hình cho controller
        res_get_ctrl = requests.get(f"{SERVER_URL}/api/device-config/controller")
        ctrl_cfg = res_get_ctrl.json()
        print(f"[Get Controller Config] Code: {res_get_ctrl.status_code}, Config: {ctrl_cfg}")
        
        # 3. Lấy cấu hình cho camera
        res_get_cam = requests.get(f"{SERVER_URL}/api/device-config/camera")
        cam_cfg = res_get_cam.json()
        print(f"[Get Camera Config] Code: {res_get_cam.status_code}, Config: {cam_cfg}")
        
        # Xác thực kết quả
        checks = [
            ctrl_cfg.get("wifi_ssid") == "SmartBin_WiFi_Test",
            ctrl_cfg.get("wifi_password") == "supersecretpassword", # password thực tế không bị che ở endpoint esp
            ctrl_cfg.get("server_host") == "192.168.1.100:5000",
            ctrl_cfg.get("cam_host") == "192.168.1.106",
            ctrl_cfg.get("trash_threshold") == 18,
            cam_cfg.get("wifi_ssid") == "SmartBin_WiFi_Test",
            cam_cfg.get("wifi_password") == "supersecretpassword"
        ]
        
        if all(checks):
            print("=> TEST CONFIG REMOTE: PASSED ✅")
            return True
        else:
            print("=> TEST CONFIG REMOTE: FAILED (Dữ liệu không trùng khớp) ❌")
            return False
            
    except Exception as e:
        print(f"=> TEST CONFIG REMOTE: FAILED ❌\nLỗi: {str(e)}")
        return False

if __name__ == "__main__":
    hb = test_heartbeat()
    cfg = test_config_api()
    if hb and cfg:
        print("\n🏆 TẤT CẢ TEST ĐÃ VƯỢT QUA THÀNH CÔNG!")
        sys.exit(0)
    else:
        print("\n❌ CÓ LỖI XẢY RA TRONG CÁC BÀI TEST.")
        sys.exit(1)
