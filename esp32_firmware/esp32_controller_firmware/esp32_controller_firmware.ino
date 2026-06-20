#include <ESP32Servo.h>
#include <Preferences.h>

// Động cơ
int nap = 15;
int de = 13;

// Cảm biến siêu âm 4 ngăn
int trig1 = 2;
int echo1 = 4;

int trig2 = 27; // Chân chuyển đổi từ 34 sang 27 để xuất OUTPUT được
int echo2 = 35; // Chân 35 chỉ INPUT, dùng cho Echo rất phù hợp

int trig3 = 32;
int echo3 = 33;

int trig4 = 5;
int echo4 = 18;

// Cảm biến siêu âm chính (phát hiện rác)
int trig = 23;
int echo = 22;

// Đèn trợ sáng
int light1 = 19;
int light2 =
    26; // Đã đổi từ 12 sang 26 để tránh lỗi Strapping Pin (MTDI) lúc khởi động

// --- KHAI BÁO ĐỐI TƯỢNG ---
Servo myServo1;
Servo myServo2;
Preferences preferences;

// --- BIẾN TOÀN CỤC & CẤU HÌNH ---
int trash_threshold = 15; // Ngưỡng khoảng cách nhận rác mặc định (cm)

int deg1 = 90;
int delta1 = 50;
int deg2 = 105;
int delta2 = 45;

// Biến theo dõi vị trí hiện tại của servo (dùng cho attach/detach pattern)
int pos1 = 90;  // Vị trí hiện tại Servo1 (nắp)
int pos2 = 105; // Vị trí hiện tại Servo2 (đế)

bool trashDetected = false;
unsigned long lastBinLevelCheck = 0;
const unsigned long binLevelInterval = 10000; // Đo mức rác mỗi 10 giây

bool isAnyBinFull = false;             // Trạng thái có ngăn nào đầy không
const float FULL_BIN_THRESHOLD = 18.0; // Ngưỡng khoảng cách báo đầy (cm)

// --- HÀM LẮNG NGHE SERIAL2 TỪ ESP32-CAM ---
void checkIncomingSerial() {
  static String inputBuf = "";
  while (Serial2.available() > 0) {
    char c = (char)Serial2.read();
    if (c == '\n') {
      inputBuf.trim();
      if (inputBuf.startsWith("CFG:threshold=")) {
        int new_threshold = inputBuf.substring(14).toInt();
        if (new_threshold >= 3 && new_threshold <= 40) {
          trash_threshold = new_threshold;
          preferences.begin("wifi-config", false);
          preferences.putInt("trash_threshold", trash_threshold);
          preferences.end();
          Serial.printf(
              "[ESP32 Controller] Cap nhat nguong nhan rac moi: %d cm\n",
              trash_threshold);
        }
      }
      inputBuf = "";
    } else if (c != '\r') {
      inputBuf += c;
    }
  }
}



void servoAttach() {
  // Ghi lại vị trí hiện tại TRƯỚC KHI attach để servo không giật
  myServo1.setPeriodHertz(50);
  myServo2.setPeriodHertz(50);
  myServo1.attach(nap, 500, 2400);
  myServo2.attach(de, 500, 2400);
  myServo1.write(pos1); // giữ nguyên vị trí → không giật khi re-attach
  myServo2.write(pos2);
  delay(50);
}

void servoDetach() {
  myServo1.detach(); // ngắt PWM → servo im, WiFi không nhiễu được
  myServo2.detach();
}

// --- CÁC HÀM DI CHUYỂN NGĂN SERVO (attach → move → detach) ---
void ngan1() {
  servoAttach();
  pos2 = deg2 + delta2;
  myServo2.write(pos2);
  delay(1000);
  pos1 = deg1 - delta1; // Đổi từ + sang - để sửa ngược ngăn 1 <=> 3
  myServo1.write(pos1);
  delay(1000);
  pos1 = deg1;
  myServo1.write(pos1);
  delay(1000);
  pos2 = deg2;
  myServo2.write(pos2);
  delay(1000);
  servoDetach();
}

void ngan2() {
  servoAttach();
  pos2 = deg2 - delta2;
  myServo2.write(pos2);
  delay(1000);
  pos1 = deg1 - delta1; // Đổi từ + sang - để sửa ngược ngăn 2 <=> 4
  myServo1.write(pos1);
  delay(1000);
  pos1 = deg1;
  myServo1.write(pos1);
  delay(1000);
  pos2 = deg2;
  myServo2.write(pos2);
  delay(1000);
  servoDetach();
}

void ngan3() {
  servoAttach();
  pos2 = deg2 + delta2;
  myServo2.write(pos2);
  delay(1000);
  pos1 = deg1 + delta1; // Đổi từ - sang + để sửa ngược ngăn 3 <=> 1
  myServo1.write(pos1);
  delay(1000);
  pos1 = deg1;
  myServo1.write(pos1);
  delay(1000);
  pos2 = deg2;
  myServo2.write(pos2);
  delay(1000);
  servoDetach();
}

void ngan4() {
  servoAttach();
  pos2 = deg2 - delta2;
  myServo2.write(pos2);
  delay(1000);
  pos1 = deg1 + delta1; // Đổi từ - sang + để sửa ngược ngăn 4 <=> 2
  myServo1.write(pos1);
  delay(1000);
  pos1 = deg1;
  myServo1.write(pos1);
  delay(1000);
  pos2 = deg2;
  myServo2.write(pos2);
  delay(1000);
  servoDetach();
}

// Phân loại rác và điều khiển servo đổ rác
void sortTrash(String type) {
  Serial.print("[ESP32 Controller] Thuc hien phan loai: ");
  Serial.println(type);

  if (type == "paper") {
    Serial.println("[ESP32 Controller] Di chuyen den Ngan 1 (Giay)...");
    ngan1();
  } else if (type == "metal") {
    Serial.println("[ESP32 Controller] Di chuyen den Ngan 2 (Kim loai)...");
    ngan2();
  } else if (type == "plastic") {
    Serial.println("[ESP32 Controller] Di chuyen den Ngan 3 (Nhua)...");
    ngan3();
  } else if (type == "other") {
    Serial.println("[ESP32 Controller] Di chuyen den Ngan 4 (Khac)...");
    ngan4();
  } else {
    Serial.println(
        "[ESP32 Controller] Khong phan loai duoc hoac loi. Bao loi nhay den.");
    for (int i = 0; i < 3; i++) {
      digitalWrite(light1, HIGH);
      digitalWrite(light2, HIGH);
      delay(200);
      digitalWrite(light1, LOW);
      digitalWrite(light2, LOW);
      delay(200);
    }
    updateLEDs(); // Khôi phục trạng thái LED sau khi nhấp nháy báo lỗi
  }
  Serial.println("[ESP32 Controller] Hoan thanh chu trinh phan loai.");
}

// --- CÁC HÀM ĐO ĐẠC CẢM BIẾN SIÊU ÂM ---
float docCamBien() {
  digitalWrite(trig, LOW);
  delayMicroseconds(2);
  digitalWrite(trig, HIGH);
  delayMicroseconds(10);
  digitalWrite(trig, LOW);

  long duration = pulseIn(echo, HIGH, 30000); // timeout 30ms (~5m)
  if (duration == 0)
    return -1.0;
  float distance = duration * 0.034 / 2; // cm

  return distance;
}

float readDistance(int trigPin, int echoPin) {
  digitalWrite(trigPin, LOW);
  delayMicroseconds(2);
  digitalWrite(trigPin, HIGH);
  delayMicroseconds(10);
  digitalWrite(trigPin, LOW);

  long duration = pulseIn(echoPin, HIGH, 30000); // Timeout 30ms (~5m)
  if (duration == 0)
    return -1.0;

  float distance = duration * 0.034 / 2;
  return distance;
}

// Quy đổi khoảng cách sang % đầy của thùng rác (chiều cao thùng ước tính 35cm)
int getBinLevelPercent(float distance) {
  if (distance < 2.0 || distance > 35.0)
    return 0;
  if (distance < 5.0)
    return 100;
  return (int)((35.0 - distance) / 30.0 * 100.0);
}

// Cập nhật trạng thái 2 đèn LED theo mức rác
// light1 sáng khi có ít nhất 1 ngăn đầy, light2 sáng khi tất cả ngăn chưa đầy
void updateLEDs() {
  if (isAnyBinFull) {
    digitalWrite(light1, HIGH); // Đèn báo đầy BẬT
    digitalWrite(light2, LOW);  // Đèn báo bình thường TẮT
  } else {
    digitalWrite(light1, LOW);  // Đèn báo đầy TẮT
    digitalWrite(light2, HIGH); // Đèn báo bình thường BẬT
  }
}

// Đọc mức rác 4 ngăn và gửi dữ liệu sang ESP32-CAM qua Serial2
void checkAndSendBinLevels() {
  float d1 = readDistance(trig1, echo1);
  delay(50);
  float d2 = readDistance(trig2, echo2);
  delay(50);
  float d3 = readDistance(trig3, echo3);
  delay(50);
  float d4 = readDistance(trig4, echo4);
  delay(50);

  int level1 = getBinLevelPercent(d1);
  int level2 = getBinLevelPercent(d2);
  int level3 = getBinLevelPercent(d3);
  int level4 = getBinLevelPercent(d4);

  Serial.printf(
      "[ESP32 Controller] Chi so doc cam bien (Khoang cach / Muc rac):\n");
  Serial.printf("  - Ngan 1 (Giay): %.2f cm -> %d%%\n", d1, level1);
  Serial.printf("  - Ngan 2 (Kim loai): %.2f cm -> %d%%\n", d2, level2);
  Serial.printf("  - Ngan 3 (Nhua): %.2f cm -> %d%%\n", d3, level3);
  Serial.printf("  - Ngan 4 (Khac): %.2f cm -> %d%%\n", d4, level4);

  // Kiểm tra xem có ngăn nào đầy không (khoảng cách hợp lệ từ 2cm đến 18cm)
  isAnyBinFull = (d1 >= 2.0 && d1 < FULL_BIN_THRESHOLD) ||
                 (d2 >= 2.0 && d2 < FULL_BIN_THRESHOLD) ||
                 (d3 >= 2.0 && d3 < FULL_BIN_THRESHOLD) ||
                 (d4 >= 2.0 && d4 < FULL_BIN_THRESHOLD);
  Serial.printf("[ESP32 Controller] Trang thai day: %s\n",
                isAnyBinFull ? "CO" : "KHONG");
  updateLEDs();

  // Gửi thông tin mức rác qua Serial2 sang ESP32-CAM để CAM chuyển tiếp lên
  // Server
  Serial2.printf("BIN:paper=%d,metal=%d,plastic=%d,other=%d\n", level1, level2,
                 level3, level4);
  Serial.println(
      "[ESP32 Controller] Da gui muc rac sang ESP32-CAM qua Serial2.");
}

void setup() {
  Serial.begin(115200);
  Serial.println();
  Serial.println("[ESP32 Controller] Khoi dong...");

  // Khởi tạo Serial2 giao tiếp có dây với ESP32-CAM (chân 16 RX, chân 17 TX)
  Serial2.begin(115200, SERIAL_8N1, 16, 17);
  Serial.println(
      "[ESP32 Controller] Cong Hardware Serial2 (Wired Connection) da bat.");

  // Khởi tạo và đọc cấu hình từ Preferences
  preferences.begin("wifi-config", true);
  trash_threshold = preferences.getInt("trash_threshold", 15);
  preferences.end();
  Serial.printf("[ESP32 Controller] Nguong nhan rac khoi tao: %d cm\n",
                trash_threshold);

  // Khởi tạo chân đèn trợ sáng
  pinMode(light1, OUTPUT);
  pinMode(light2, OUTPUT);
  digitalWrite(light1, LOW);
  digitalWrite(light2, LOW);

  // Khởi tạo cảm biến siêu âm chính
  pinMode(trig, OUTPUT);
  pinMode(echo, INPUT);

  // Khởi tạo cảm biến siêu âm 4 ngăn
  pinMode(trig1, OUTPUT);
  pinMode(echo1, INPUT);
  pinMode(trig2, OUTPUT);
  pinMode(echo2, INPUT);
  pinMode(trig3, OUTPUT);
  pinMode(echo3, INPUT);
  pinMode(trig4, OUTPUT);
  pinMode(echo4, INPUT);

  // Cấu hình Servo: đưa về vị trí ban đầu rồi DETACH ngay
  pos1 = deg1;
  pos2 = deg2;
  servoAttach();
  delay(1000);
  servoDetach(); // ← không cần giữ PWM khi idle

  // Đọc mức rác và cập nhật LED lần đầu khi khởi động
  checkAndSendBinLevels();
}

void loop() {
  // 1. Lắng nghe Serial2 để cập nhật cấu hình từ ESP32-CAM nếu có
  checkIncomingSerial();

  // 2. Kiểm tra cảm biến siêu âm chính phát hiện rác trên khay
  float khoangCach = docCamBien();

  if (khoangCach > 2.0 && khoangCach < trash_threshold) {
    if (!trashDetected) {
      // Chờ và đo lại xem khoảng cách có ổn định không (tránh kích hoạt ảo)
      int stableCount = 0;
      for (int i = 0; i < 3; i++) {
        delay(50);
        float d = docCamBien();
        if (d > 2.0 && d < trash_threshold) {
          stableCount++;
        }
      }

      if (stableCount >= 2) {
        trashDetected = true;
        Serial.println("\n[ESP32 Controller] Phat hien rac tren khay!");

        // Đợi 3 giây trước khi tiến hành chụp ảnh theo yêu cầu người dùng
        delay(3000);

        // Bật đèn trợ sáng chụp ảnh
        digitalWrite(light1, HIGH);
        digitalWrite(light2, HIGH);
        delay(300); // Đợi camera cân bằng ánh sáng

        // Gửi lệnh chụp ảnh qua dây (Serial2) đến ESP32-CAM
        Serial.println(
            "[ESP32 Controller] Gui lenh CAPTURE den ESP32-CAM qua Serial2...");
        Serial2.println("CMD:CAPTURE");

        // Đợi phản hồi RES:<prediction> từ ESP32-CAM qua Serial2 với timeout
        // 12s
        String result = "error";
        unsigned long startWait = millis();
        bool responseReceived = false;
        String serialBuf = "";

        while (millis() - startWait < 12000) { // Đợi tối đa 12 giây
          while (Serial2.available() > 0) {
            char c = (char)Serial2.read();
            if (c == '\n') {
              serialBuf.trim();
              if (serialBuf.startsWith("RES:")) {
                result = serialBuf.substring(4);
                responseReceived = true;
                break;
              } else if (serialBuf.startsWith("CFG:threshold=")) {
                // Nhận cấu hình trong lúc đợi chụp ảnh
                int new_threshold = serialBuf.substring(14).toInt();
                if (new_threshold >= 3 && new_threshold <= 40) {
                  trash_threshold = new_threshold;
                  preferences.begin("wifi-config", false);
                  preferences.putInt("trash_threshold", trash_threshold);
                  preferences.end();
                  Serial.printf("[ESP32 Controller] Cap nhat nguong nhan rac "
                                "moi: %d cm\n",
                                trash_threshold);
                }
              }
              serialBuf = "";
            } else if (c != '\r') {
              serialBuf += c;
            }
          }
          if (responseReceived) {
            break;
          }
          delay(10);
        }

        // Khôi phục trạng thái LED theo mức rác (sau khi bật flash chụp ảnh)
        updateLEDs();

        if (responseReceived && result.length() > 0 &&
            result != "offline_error" && result != "camera_error" &&
            result != "memory_error") {
          Serial.print("[ESP32 Controller] Nhan ket qua phan loai: ");
          Serial.println(result);
          sortTrash(result); // Thực hiện xoay và nghiêng khay đổ rác
        } else {
          Serial.printf("[ESP32 Controller] Loi! Khong nhan duoc ket qua tu "
                        "Camera (Phan hoi: %s)\n",
                        result.c_str());
          sortTrash("error");
        }
      }
    }
  } else {
    // Khay trống
    if (trashDetected) {
      delay(500); // Chờ rác trượt đi hoàn toàn
      trashDetected = false;
      Serial.println("[ESP32 Controller] Khay rac da trong. San sang.");
    }
  }

  // 3. Cập nhật định kỳ lượng rác trong 4 ngăn thùng chứa
  if (millis() - lastBinLevelCheck > binLevelInterval) {
    lastBinLevelCheck = millis();
    checkAndSendBinLevels();
  }

  delay(20);
}
