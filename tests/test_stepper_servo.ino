// 📌 Khai báo chân kết nối giống cấu hình chính
#define PIN_SERVO         2   // Chân tín hiệu Servo SG90 (Nghiêng khay)

// Động cơ bước 28BYJ-48 với ULN2003
#define STEP_IN1         12
#define STEP_IN2         13
#define STEP_IN3         14
#define STEP_IN4         15

const int stepPins[4] = {STEP_IN1, STEP_IN2, STEP_IN3, STEP_IN4};
const int stepSequence[4][4] = {
  {1, 0, 0, 0},
  {0, 1, 0, 0},
  {0, 0, 1, 0},
  {0, 0, 0, 1}
};

void setup() {
  Serial.begin(115200);
  Serial.println("\n[Test Co Khi] Khoi dong test Stepper & Servo...");

  // Cấu hình chân
  pinMode(PIN_SERVO, OUTPUT);
  digitalWrite(PIN_SERVO, LOW);
  
  for (int i = 0; i < 4; i++) {
    pinMode(stepPins[i], OUTPUT);
    digitalWrite(stepPins[i], LOW);
  }
  
  Serial.println("[Test Co Khi] Khoi tao chan OK.");
}

// Hàm xoay động cơ bước
void stepMotor(int steps, bool dir, int delayTimeMs = 3) {
  for (int x = 0; x < steps; x++) {
    int stepNum;
    if (dir) {
      stepNum = x % 4;
    } else {
      stepNum = 3 - (x % 4);
    }
    
    for (int pin = 0; pin < 4; pin++) {
      digitalWrite(stepPins[pin], stepSequence[stepNum][pin]);
    }
    delay(delayTimeMs);
  }
  
  // Tắt motor
  for (int pin = 0; pin < 4; pin++) {
    digitalWrite(stepPins[pin], LOW);
  }
}

// Hàm xoay Servo mềm mại bằng tay
void writeServoAngle(int angle) {
  int pulseWidth = map(angle, 0, 180, 500, 2400);
  for (int i = 0; i < 25; i++) {
    digitalWrite(PIN_SERVO, HIGH);
    delayMicroseconds(pulseWidth);
    digitalWrite(PIN_SERVO, LOW);
    delay(20 - (pulseWidth / 1000));
  }
}

void loop() {
  Serial.println("\n--- Bắt đầu chu trình test thử nghiệm ---");
  
  // 1. Xoay Stepper 90 độ (512 bước) theo chiều CW
  Serial.println("1. Xoay khay 90 do (CW)...");
  stepMotor(512, true);
  delay(1000);
  
  // 2. Nghiêng khay bằng Servo (góc 45 độ)
  Serial.println("2. Nghiêng khay do rac (45 do)...");
  writeServoAngle(45);
  delay(1500);
  
  // 3. Trả khay về thăng bằng (0 độ)
  Serial.println("3. Tra khay ve ngang (0 do)...");
  writeServoAngle(0);
  delay(1000);
  
  // 4. Xoay Stepper ngược lại 90 độ (CCW) về vị trí cũ (HOME)
  Serial.println("4. Quay khay nguoc lai 90 do ve HOME...");
  stepMotor(512, false);
  
  Serial.println("--- Ket thuc test. Doi 8s... ---");
  delay(8000);
}
