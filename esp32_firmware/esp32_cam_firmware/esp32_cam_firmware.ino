#include "esp_camera.h"
#include <WiFi.h>
#include <HTTPClient.h>
#include <WebServer.h>
#include <DNSServer.h>
#include <Preferences.h>
#include <ESPmDNS.h>
#include "camera_config.h"

#define BOARD_SERIAL Serial

// Khai báo các đối tượng
WebServer server(80);
DNSServer dnsServer;
Preferences preferences;

// Biến lưu cấu hình
String ssid = "";
String password = "";
String server_url = "http://10.28.149.33:5000/predict"; // URL mặc định
int trash_threshold = 15; // Ngưỡng nhận rác

unsigned long lastDeviceSync = 0;
const unsigned long deviceSyncInterval = 10000; // Đồng bộ cấu hình & Heartbeat mỗi 10 giây
unsigned long currentSyncInterval = deviceSyncInterval;
int syncFailCount = 0;       // Đếm số lần thất bại liên tiếp
bool lastSyncOk = false;     // Trạng thái lần sync trước

// Các biến phục vụ đọc Serial từ Controller
String inputString = "";
bool stringComplete = false;

// HTML giao diện cấu hình Web Portal (Giao diện Dark Glassmorphism hiện đại)
const char PORTAL_HTML[] PROGMEM = R"rawliteral(
<!DOCTYPE html>
<html>
<head>
  <meta charset='utf-8'>
  <meta name='viewport' content='width=device-width, initial-scale=1.0'>
  <title>Cấu hình ESP32-CAM</title>
  <style>
    body {
      font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
      background: linear-gradient(135deg, #0f172a, #1e1b4b);
      color: #f8f9fa;
      margin: 0;
      padding: 0;
      display: flex;
      justify-content: center;
      align-items: center;
      min-height: 100vh;
    }
    .container {
      width: 90%;
      max-width: 420px;
      padding: 35px;
      background: rgba(255, 255, 255, 0.03);
      border-radius: 20px;
      backdrop-filter: blur(16px);
      box-shadow: 0 15px 35px rgba(0, 0, 0, 0.5);
      border: 1px solid rgba(255, 255, 255, 0.08);
      box-sizing: border-box;
    }
    h2 {
      text-align: center;
      margin-bottom: 24px;
      color: #60a5fa;
      font-size: 24px;
      letter-spacing: 0.5px;
    }
    .form-group {
      margin-bottom: 20px;
    }
    label {
      display: block;
      margin-bottom: 8px;
      font-size: 13px;
      color: #94a3b8;
      text-transform: uppercase;
      letter-spacing: 0.5px;
    }
    input, select {
      width: 100%;
      padding: 12px 14px;
      border-radius: 10px;
      border: 1px solid rgba(255, 255, 255, 0.15);
      background: rgba(15, 23, 42, 0.6);
      color: #fff;
      font-size: 14px;
      transition: all 0.3s ease;
      box-sizing: border-box;
    }
    input:focus, select:focus {
      outline: none;
      border-color: #3b82f6;
      background: rgba(15, 23, 42, 0.8);
      box-shadow: 0 0 0 3px rgba(59, 130, 246, 0.3);
    }
    select option {
      background: #0f172a;
      color: #fff;
    }
    button {
      width: 100%;
      padding: 14px;
      background: linear-gradient(135deg, #3b82f6, #2563eb);
      color: #fff;
      border: none;
      border-radius: 10px;
      font-size: 15px;
      font-weight: 600;
      cursor: pointer;
      transition: all 0.3s ease;
      box-shadow: 0 4px 15px rgba(37, 99, 235, 0.3);
    }
    button:hover {
      background: linear-gradient(135deg, #2563eb, #1d4ed8);
      transform: translateY(-2px);
      box-shadow: 0 6px 20px rgba(37, 99, 235, 0.4);
    }
    .scan-container {
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 8px;
    }
    .scan-btn {
      background: transparent;
      border: 1px solid #60a5fa;
      color: #60a5fa;
      padding: 6px 12px;
      font-size: 11px;
      font-weight: 600;
      border-radius: 6px;
      cursor: pointer;
      width: auto;
      box-shadow: none;
    }
    .scan-btn:hover {
      background: rgba(96, 165, 250, 0.1);
      transform: none;
      box-shadow: none;
    }
    .info {
      font-size: 11px;
      color: #64748b;
      text-align: center;
      margin-top: 25px;
      border-top: 1px solid rgba(255, 255, 255, 0.05);
      padding-top: 15px;
    }
  </style>
</head>
<body>
  <div class='container'>
    <h2>Cấu hình ESP32-CAM</h2>
    <form action='/save' method='POST'>
      <div class='form-group'>
        <div class='scan-container'>
          <label for='ssid_select'>Chọn Wi-Fi</label>
          <button type='button' class='scan-btn' onclick='scanWifi()'>Quét mạng</button>
        </div>
        <select id='ssid_select' onchange='selectSSID()'>
          <option value=''>-- Đang chờ quét Wi-Fi --</option>
        </select>
        <input type='text' id='ssid' name='ssid' placeholder='Hoặc tự nhập tên WiFi' style='margin-top: 8px;' required>
      </div>
      <div class='form-group'>
        <label for='password'>Mật khẩu Wi-Fi</label>
        <input type='password' id='password' name='password' placeholder='Nhập mật khẩu Wi-Fi'>
      </div>
      <div class='form-group'>
        <label for='server_url'>AI Server Predict URL</label>
        <input type='text' id='server_url' name='server_url' placeholder='http://192.168.1.100:5000/predict' required>
      </div>
      <div class='form-group'>
        <label for='trash_threshold'>Ngưỡng nhận rác (cm)</label>
        <input type='number' id='trash_threshold' name='trash_threshold' min='3' max='40' placeholder='Mặc định: 15' required>
      </div>
      <button type='submit'>Lưu & Khởi động lại</button>
    </form>
    <div style='margin-top:18px;'>
      <button onclick="if(confirm('Xóa WiFi đã lưu và chuyển sang chế độ cấu hình (AP)?'))fetch('/reset-wifi').then(()=>document.body.innerHTML='<div style=\"text-align:center;padding:60px;color:#60a5fa;font-family:sans-serif\"><h2>Đang khởi động lại...</h2><p>Kết nối WiFi \"SmartBin_Camera\" để cấu hình lại.</p></div>')" style='width:100%;padding:12px;background:transparent;color:#f87171;border:1px solid #f87171;border-radius:10px;font-size:14px;font-weight:600;cursor:pointer;transition:all 0.3s ease;box-shadow:none;'>⚠ Xóa WiFi & Cấu hình lại</button>
    </div>
    <div class='info'>Thiết bị: ESP32-CAM | Powered by Antigravity</div>
  </div>
  <script>
    function scanWifi() {
      var select = document.getElementById('ssid_select');
      select.innerHTML = '<option value=\"\">Đang quét mạng...</option>';
      fetch('/scan').then(res => res.json()).then(data => {
        select.innerHTML = '<option value=\"\">-- Chọn mạng WiFi --</option>';
        data.forEach(net => {
          var opt = document.createElement('option');
          opt.value = net.ssid;
          opt.textContent = net.ssid + ' (' + net.rssi + ' dBm)';
          select.appendChild(opt);
        });
      }).catch(err => {
        select.innerHTML = '<option value=\"\">Lỗi khi quét mạng</option>';
      });
    }
    function selectSSID() {
      var select = document.getElementById('ssid_select');
      var input = document.getElementById('ssid');
      if (select.value) {
        input.value = select.value;
      }
    }
    // Load cấu hình hiện tại khi load trang
    fetch('/config').then(res => res.json()).then(config => {
      document.getElementById('ssid').value = config.ssid || '';
      document.getElementById('server_url').value = config.server_url || '';
      document.getElementById('trash_threshold').value = config.trash_threshold || 15;
    });
    // Tự động quét WiFi lần đầu
    setTimeout(scanWifi, 500);
  </script>
</body>
</html>
)rawliteral";

// Hàm hỗ trợ kiểm tra xem chuỗi có phải IP không
bool isIp(String str) {
  for (size_t i = 0; i < str.length(); i++) {
    int c = str.charAt(i);
    if (c != '.' && (c < '0' || c > '9')) return false;
  }
  return true;
}

// Chuyển IPAddress thành chuỗi
String toStringIp(IPAddress ip) {
  return String(ip[0]) + "." + String(ip[1]) + "." + String(ip[2]) + "." + String(ip[3]);
}

// Redirect yêu cầu khi chạy Captive Portal (khi chưa kết nối WiFi)
void handleNotFound() {
  if (WiFi.status() != WL_CONNECTED) {
    server.sendHeader("Location", "http://" + toStringIp(WiFi.softAPIP()) + "/", true);
    server.send(302, "text/plain", "");
  } else {
    server.send(404, "text/plain", "Not Found");
  }
}

// Trả về giao diện web cấu hình chính
void handleRoot() {
  server.send(200, "text/html", PORTAL_HTML);
}

// API quét các mạng WiFi xung quanh
void handleScan() {
  int n = WiFi.scanNetworks();
  String json = "[";
  for (int i = 0; i < n; ++i) {
    if (i > 0) json += ",";
    json += "{\"ssid\":\"" + WiFi.SSID(i) + "\",\"rssi\":" + String(WiFi.RSSI(i)) + "}";
  }
  json += "]";
  server.send(200, "application/json", json);
}

// API lấy cấu hình hiện tại để điền vào form
void handleConfig() {
  String json = "{\"ssid\":\"" + ssid + "\",\"server_url\":\"" + server_url + "\",\"trash_threshold\":" + String(trash_threshold) + "}";
  server.send(200, "application/json", json);
}

// Xử lý lưu cấu hình từ Web form
void handleSave() {
  if (server.hasArg("ssid") && server.hasArg("server_url") && server.hasArg("trash_threshold")) {
    String new_ssid = server.arg("ssid");
    String new_password = server.arg("password");
    String new_server_url = server.arg("server_url");
    int new_trash_threshold = server.arg("trash_threshold").toInt();

    preferences.begin("wifi-config", false);
    preferences.putString("ssid", new_ssid);
    preferences.putString("password", new_password);
    preferences.putString("server_url", new_server_url);
    preferences.putInt("trash_threshold", new_trash_threshold);
    preferences.end();

    // Cập nhật biến toàn cục
    trash_threshold = new_trash_threshold;

    // Gửi cấu hình mới sang bộ điều khiển qua Serial trước khi khởi động lại
    BOARD_SERIAL.printf("CFG:threshold=%d\n", trash_threshold);
    delay(500); // Đợi truyền Serial hoàn tất

    String html = "<html><head><meta charset='utf-8'></head><body style='font-family:sans-serif; background:#0f172a; color:#fff; text-align:center; padding-top:50px;'>";
    html += "<h3>Luu cau hinh thanh cong!</h3>";
    html += "<p>ESP32-CAM dang khoi dong lai de ket noi vao mang WiFi moi.</p>";
    html += "</body></html>";
    server.send(200, "text/html", html);
    delay(1000);
    ESP.restart();
  } else {
    server.send(400, "text/plain", "Bad Request");
  }
}

// Xóa WiFi đã lưu và khởi động lại vào chế độ AP cấu hình
void handleResetWifi() {
  BOARD_SERIAL.println("[ESP32-CAM] Nhan lenh RESET WIFI! Xoa thong tin WiFi da luu...");
  
  preferences.begin("wifi-config", false);
  preferences.putString("ssid", "");
  preferences.putString("password", "");
  preferences.end();
  
  String html = "<html><head><meta charset='utf-8'></head>";
  html += "<body style='font-family:sans-serif; background:#0f172a; color:#fff; text-align:center; padding-top:50px;'>";
  html += "<h3>Đã xóa WiFi!</h3>";
  html += "<p>ESP32-CAM đang khởi động lại.<br>Kết nối WiFi <b>SmartBin_Camera</b> để cấu hình lại.</p>";
  html += "</body></html>";
  server.send(200, "text/html", html);
  delay(1000);
  ESP.restart();
}

// --- HÀM TRỢ GIÚP PHÂN TÍCH URL ---
String getHostFromUrl(String url) {
  int start = url.indexOf("://");
  if (start == -1) start = 0;
  else start += 3;
  int end = url.indexOf("/", start);
  if (end == -1) return url.substring(start);
  return url.substring(start, end);
}

// --- HÀM TRỢ GIÚP PHÂN TÍCH JSON ĐƠN GIẢN ---
String getJsonValue(String json, String key) {
  String searchKey = "\"" + key + "\":\"";
  int index = json.indexOf(searchKey);
  if (index == -1) {
    searchKey = "\"" + key + "\":";
    index = json.indexOf(searchKey);
    if (index == -1) return "";
    int start = index + searchKey.length();
    int end1 = json.indexOf(",", start);
    int end2 = json.indexOf("}", start);
    int end = -1;
    if (end1 != -1 && end2 != -1) {
      end = min(end1, end2);
    } else if (end1 != -1) {
      end = end1;
    } else {
      end = end2;
    }
    if (end == -1) return "";
    String val = json.substring(start, end);
    val.trim();
    return val;
  }
  int start = index + searchKey.length();
  int end = json.indexOf("\"", start);
  if (end == -1) return "";
  return json.substring(start, end);
}

// --- ĐỒNG BỘ CẤU HÌNH VÀ GỬI HEARTBEAT LÊN SERVER ---
void syncDeviceConfig() {
  if (WiFi.status() != WL_CONNECTED || server_url.length() == 0) return;

  String host = getHostFromUrl(server_url);
  HTTPClient http;

  // 1. Gửi Heartbeat báo trạng thái Online
  String heartbeatUrl = "http://" + host + "/api/device-heartbeat";
  http.begin(heartbeatUrl);
  http.setTimeout(4000); // Đặt timeout 4s tránh treo
  http.addHeader("Content-Type", "application/json");
  String ipStr = WiFi.localIP().toString();
  String heartbeatPayload = "{\"device_id\":\"camera\",\"ip\":\"" + ipStr + "\"}";
  int hbCode = http.POST(heartbeatPayload);
  bool hbOk = (hbCode > 0);
  if (hbOk) {
    BOARD_SERIAL.println("[ESP32-CAM] Gui Heartbeat thanh cong.");
  }
  http.end();

  // 2. Tải cấu hình mới từ xa
  String configUrl = "http://" + host + "/api/device-config/camera";
  http.begin(configUrl);
  http.setTimeout(4000); // Đặt timeout 4s tránh treo
  int cfgCode = http.GET();
  if (cfgCode == 200) {
    String response = http.getString();
    BOARD_SERIAL.println("[ESP32-CAM] Nhan cau hinh tu xa: " + response);

    String r_ssid = getJsonValue(response, "wifi_ssid");
    String r_password = getJsonValue(response, "wifi_password");
    String r_server_host = getJsonValue(response, "server_host");
    String r_trash_val = getJsonValue(response, "trash_threshold");
    int r_trash_threshold = r_trash_val.length() > 0 ? r_trash_val.toInt() : 15;

    if (r_ssid.length() > 0) {
      String r_server_url = "http://" + r_server_host + "/predict";
      bool changed = false;
      if (r_ssid != ssid) changed = true;
      if (r_password != password) changed = true;
      if (r_server_url != server_url) changed = true;
      if (r_trash_threshold != trash_threshold) changed = true;

      if (changed) {
        BOARD_SERIAL.println("[ESP32-CAM] Cau hinh thay doi! Dang cap nhat preferences...");
        preferences.begin("wifi-config", false);
        preferences.putString("ssid", r_ssid);
        preferences.putString("password", r_password);
        preferences.putString("server_url", r_server_url);
        preferences.putInt("trash_threshold", r_trash_threshold);
        preferences.end();

        // Cập nhật biến toàn cục
        trash_threshold = r_trash_threshold;

        // Đồng bộ sang controller
        BOARD_SERIAL.printf("CFG:threshold=%d\n", trash_threshold);
        delay(500);

        BOARD_SERIAL.println("[ESP32-CAM] Da luu cau hinh moi. Dang khoi dong lai...");
        delay(1000);
        ESP.restart();
      }
    }
  } else {
    // Không log lỗi config riêng, xử lý chung ở dưới
  }
  http.end();

  // --- Xử lý backoff khi server không truy cập được ---
  bool syncOk = hbOk; // Chỉ cần heartbeat thành công là coi như server reachable
  if (syncOk) {
    // Server truy cập được → reset backoff
    if (!lastSyncOk) {
      BOARD_SERIAL.println("[ESP32-CAM] Ket noi lai Server thanh cong!");
    }
    syncFailCount = 0;
    currentSyncInterval = deviceSyncInterval; // Trở lại 10s
    lastSyncOk = true;
  } else {
    // Server không truy cập được → tăng backoff
    syncFailCount++;
    if (syncFailCount == 1) {
      // Chỉ log lỗi lần đầu
      BOARD_SERIAL.printf("[ESP32-CAM] Khong the ket noi Server (HTTP %d). Se thu lai voi khoang cach tang dan...\n", hbCode);
    }
    // Backoff: 10s → 30s → 60s → 120s (tối đa 2 phút)
    if (syncFailCount <= 2) currentSyncInterval = 30000;
    else if (syncFailCount <= 5) currentSyncInterval = 60000;
    else currentSyncInterval = 120000;
    
    if (syncFailCount % 6 == 0) {
      // Log nhắc nhở mỗi ~6 lần thất bại (~12 phút)
      BOARD_SERIAL.printf("[ESP32-CAM] Van chua ket noi duoc Server (%d lan that bai). Thu lai sau %lus...\n", syncFailCount, currentSyncInterval / 1000);
    }
    lastSyncOk = false;
  }
}

// Chụp ảnh và gửi lên AI Server, sau đó phân tích và trả về kết quả
String captureAndPredict() {
  if (WiFi.status() != WL_CONNECTED) {
    return "offline_error";
  }

  // Giải phóng toàn bộ khung hình cũ trong bộ đệm (flush buffer)
  // Vì cấu hình có fb_count = 2, ta cần đọc bỏ ít nhất 3 khung hình cũ
  // để đảm bảo cảm biến camera đã cảm nhận được ánh sáng từ đèn flash trợ sáng.
  for (int i = 0; i < 3; i++) {
    camera_fb_t * fb_temp = esp_camera_fb_get();
    if (fb_temp) {
      esp_camera_fb_return(fb_temp);
    }
    delay(50); // Chờ cảm biến cập nhật khung hình mới ổn định hơn
  }

  // Chụp ảnh thực tế từ camera (khung hình mới nhất)
  camera_fb_t * fb = esp_camera_fb_get();
  if (!fb) {
    return "camera_error";
  }

  HTTPClient http;
  http.begin(server_url);
  http.setTimeout(4000); // Đặt timeout 4s tránh Controller bị quá hạn 12s trước

  // Tạo body dạng multipart/form-data
  String boundary = "----ESP32CAMBoundary";
  http.addHeader("Content-Type", "multipart/form-data; boundary=" + boundary);

  String head = "--" + boundary + "\r\nContent-Disposition: form-data; name=\"image\"; filename=\"capture.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n";
  String tail = "\r\n--" + boundary + "--\r\n";

  size_t totalLen = head.length() + fb->len + tail.length();

  uint8_t *reqBuf = (uint8_t*) malloc(totalLen);
  if (!reqBuf) {
    esp_camera_fb_return(fb);
    http.end();
    return "memory_error";
  }

  memcpy(reqBuf, head.c_str(), head.length());
  memcpy(reqBuf + head.length(), fb->buf, fb->len);
  memcpy(reqBuf + head.length() + fb->len, tail.c_str(), tail.length());

  int httpResponseCode = http.sendRequest("POST", reqBuf, totalLen);
  free(reqBuf);

  String prediction = "unknown_error";
  if (httpResponseCode > 0) {
    String response = http.getString();
    
    // Tìm trường "prediction" trong JSON phản hồi
    int predIndex = response.indexOf("\"prediction\":\"");
    if (predIndex != -1) {
      int start = predIndex + 14;
      int end = response.indexOf("\"", start);
      prediction = response.substring(start, end);
    } else {
      prediction = "parse_error";
    }
  } else {
    prediction = "http_error_" + String(httpResponseCode);
  }

  esp_camera_fb_return(fb);
  http.end();
  return prediction;
}

// Xử lý API kích hoạt chụp ảnh từ xa
void handleCapture() {
  BOARD_SERIAL.println("[ESP32-CAM] Nhan lenh CAPTURE tu HTTP...");
  String result = captureAndPredict();
  BOARD_SERIAL.print("[ESP32-CAM] Ket qua phan loai: ");
  BOARD_SERIAL.println(result);
  server.send(200, "text/plain", result);
}

// --- HÀM HỖ TRỢ ĐỌC SERIAL VÀ CẬP NHẬT MỨC RÁC ---
int getVal(String str, int startIdx) {
  int endIdx = str.indexOf(',', startIdx);
  if (endIdx == -1) {
    return str.substring(startIdx).toInt();
  }
  return str.substring(startIdx, endIdx).toInt();
}

void sendBinLevelsToServer(int paper, int metal, int plastic, int other) {
  if (WiFi.status() != WL_CONNECTED || server_url.length() == 0) return;

  String host = getHostFromUrl(server_url);
  HTTPClient http;
  String levelsUrl = "http://" + host + "/api/bin-levels";
  http.begin(levelsUrl);
  http.setTimeout(4000); // Đặt timeout 4s tránh treo
  http.addHeader("Content-Type", "application/json");

  String jsonPayload = "{\"paper\":" + String(paper) + 
                       ",\"metal\":" + String(metal) +
                       ",\"plastic\":" + String(plastic) + 
                       ",\"other\":" + String(other) + "}";

  int httpResponseCode = http.POST(jsonPayload);
  if (httpResponseCode > 0) {
    BOARD_SERIAL.println("[ESP32-CAM] Gui muc rac tu Controller len Server thanh cong.");
  } else {
    BOARD_SERIAL.printf("[ESP32-CAM] Loi gui muc rac tu Controller: %d\n", httpResponseCode);
  }
  http.end();
}

void readSerial() {
  while (BOARD_SERIAL.available() > 0) {
    char inChar = (char)BOARD_SERIAL.read();
    if (inChar == '\n') {
      stringComplete = true;
      break;
    }
    if (inChar != '\r' && inputString.length() < 128) {
      inputString += inChar;
    }
  }
}

void setup() {
  BOARD_SERIAL.begin(115200);
  BOARD_SERIAL.println();
  BOARD_SERIAL.println("[ESP32-CAM] Dang khoi dong...");

  // Khởi tạo và đọc cấu hình từ Preferences
  preferences.begin("wifi-config", true);
  ssid = preferences.getString("ssid", "");
  password = preferences.getString("password", "");
  server_url = preferences.getString("server_url", "http://192.168.1.100:5000/predict");
  trash_threshold = preferences.getInt("trash_threshold", 15);
  preferences.end();

  // Khởi tạo Camera
  camera_config_t config;
  config.ledc_channel = LEDC_CHANNEL_0;
  config.ledc_timer = LEDC_TIMER_0;
  config.pin_d0 = Y2_GPIO_NUM;
  config.pin_d1 = Y3_GPIO_NUM;
  config.pin_d2 = Y4_GPIO_NUM;
  config.pin_d3 = Y5_GPIO_NUM;
  config.pin_d4 = Y6_GPIO_NUM;
  config.pin_d5 = Y7_GPIO_NUM;
  config.pin_d6 = Y8_GPIO_NUM;
  config.pin_d7 = Y9_GPIO_NUM;
  config.pin_xclk = XCLK_GPIO_NUM;
  config.pin_pclk = PCLK_GPIO_NUM;
  config.pin_vsync = VSYNC_GPIO_NUM;
  config.pin_href = HREF_GPIO_NUM;
  config.pin_sscb_sda = SIOD_GPIO_NUM;
  config.pin_sscb_scl = SIOC_GPIO_NUM;
  config.pin_pwdn = PWDN_GPIO_NUM;
  config.pin_reset = RESET_GPIO_NUM;
  config.xclk_freq_hz = 20000000;
  config.pixel_format = PIXFORMAT_JPEG;

  if(psramFound()){
    config.frame_size = FRAMESIZE_VGA;
    config.jpeg_quality = 12;
    config.fb_count = 2;
  } else {
    config.frame_size = FRAMESIZE_SVGA;
    config.jpeg_quality = 12;
    config.fb_count = 1;
  }

  esp_err_t err = esp_camera_init(&config);
  if (err != ESP_OK) {
    BOARD_SERIAL.printf("[ESP32-CAM] Loi khoi tao Camera: 0x%x\n", err);
    while (true) { delay(1000); }
  }
  BOARD_SERIAL.println("[ESP32-CAM] Camera da khoi dong xong.");

  // Thử kết nối WiFi
  bool isConnected = false;
  if (ssid.length() > 0) {
    WiFi.mode(WIFI_STA);
    WiFi.begin(ssid.c_str(), password.c_str());
    BOARD_SERIAL.print("[ESP32-CAM] Dang ket noi toi WiFi: ");
    BOARD_SERIAL.println(ssid);
    
    int retry = 0;
    while (WiFi.status() != WL_CONNECTED && retry < 20) { // Đợi tối đa 10s
      delay(500);
      BOARD_SERIAL.print(".");
      retry++;
    }
    
    if (WiFi.status() == WL_CONNECTED) {
      isConnected = true;
      BOARD_SERIAL.println();
      BOARD_SERIAL.print("[ESP32-CAM] WiFi da ket noi! IP: ");
      BOARD_SERIAL.println(WiFi.localIP());

      // Khởi chạy mDNS responder
      if (MDNS.begin("esp32cam")) {
        BOARD_SERIAL.println("[ESP32-CAM] mDNS dang chay tai http://esp32cam.local");
      }
    } else {
      BOARD_SERIAL.println("\n[ESP32-CAM] Khong the ket noi WiFi.");
    }
  }

  // Nếu không có cấu hình hoặc kết nối thất bại, mở Access Point cấu hình
  if (!isConnected) {
    WiFi.softAP("SmartBin_Camera", ""); // Không mật khẩu để dễ kết nối
    BOARD_SERIAL.println("[ESP32-CAM] Đã khởi động Access Point 'SmartBin_Camera'.");
    BOARD_SERIAL.print("[ESP32-CAM] Hay truy cap vao IP: ");
    BOARD_SERIAL.println(WiFi.softAPIP());

    // Khởi chạy DNS Server chuyển hướng tất cả các tên miền về IP của AP (Captive Portal)
    dnsServer.start(53, "*", WiFi.softAPIP());
  }

  // Đăng ký các route cho Web Server
  server.on("/", HTTP_GET, handleRoot);
  server.on("/scan", HTTP_GET, handleScan);
  server.on("/config", HTTP_GET, handleConfig);
  server.on("/save", HTTP_POST, handleSave);
  server.on("/capture", HTTP_GET, handleCapture); // Route kích hoạt chụp ảnh không dây
  server.on("/reset-wifi", HTTP_GET, handleResetWifi); // Route xóa WiFi và vào AP mode
  server.onNotFound(handleNotFound);

  server.begin();
  BOARD_SERIAL.println("[ESP32-CAM] HTTP Web Server da bat.");

  // Gửi cấu hình ngưỡng rác ban đầu sang Controller qua Serial
  BOARD_SERIAL.printf("CFG:threshold=%d\n", trash_threshold);

  // Đồng bộ cấu hình & Heartbeat lần đầu tiên
  syncDeviceConfig();
}

void loop() {
  // Nếu đang ở chế độ Access Point, cần chạy DNS Server để chuyển hướng yêu cầu
  if (WiFi.status() != WL_CONNECTED) {
    dnsServer.processNextRequest();
  }
  server.handleClient();

  // Đọc dữ liệu từ Serial (nhận lệnh từ ESP32 Controller)
  readSerial();
  if (stringComplete) {
    inputString.trim();
    if (inputString.startsWith("CMD:CAPTURE")) {
      BOARD_SERIAL.println("[ESP32-CAM] Nhan lenh CAPTURE tu Controller...");
      String result = captureAndPredict();
      BOARD_SERIAL.printf("RES:%s\n", result.c_str());
    } 
    else if (inputString.startsWith("BIN:")) {
      // Nhận chỉ số mức rác từ Controller: BIN:paper=20,metal=30,plastic=40,other=50
      int paper = 0, metal = 0, plastic = 0, other = 0;
      
      int paperIdx = inputString.indexOf("paper=");
      int metalIdx = inputString.indexOf("metal=");
      int plasticIdx = inputString.indexOf("plastic=");
      int otherIdx = inputString.indexOf("other=");
      
      if (paperIdx != -1) paper = getVal(inputString, paperIdx + 6);
      if (metalIdx != -1) metal = getVal(inputString, metalIdx + 6);
      if (plasticIdx != -1) plastic = getVal(inputString, plasticIdx + 8);
      if (otherIdx != -1) other = getVal(inputString, otherIdx + 6);

      sendBinLevelsToServer(paper, metal, plastic, other);
    }
    inputString = "";
    stringComplete = false;
  }

  // Đồng bộ cấu hình định kỳ & Gửi Heartbeat (khi có WiFi, với backoff)
  if (WiFi.status() == WL_CONNECTED && millis() - lastDeviceSync > currentSyncInterval) {
    lastDeviceSync = millis();
    syncDeviceConfig();
  }

  delay(1);
}
