# 🗑️ Thiết Kế V2 — Khay Xoay Đơn Giản

> **Phiên bản:** V2 (Đơn giản hóa tối đa)  
> **Nguyên lý:** Khay đặt rác → xoay đến ô đúng → nghiêng đổ → quay về

---

## Nguyên Lý Hoạt Động

```
 1. ĐẶT RÁC lên khay    →  2. AI NHẬN DIỆN (1-2s)
         ↓                            ↓
 4. QUAY VỀ vị trí HOME  ←  3. XOAY + NGHIÊNG đổ rác
```

**Tổng thời gian: ~4-6 giây**

---

## Cấu Trúc Cơ Khí

```
         📷 Camera ESP32-CAM (trên cột, nhìn xuống)
              │  
              │ 12-15cm
              │
    ╔═════════╧═════════╗ ← KHAY 15×15cm (xoay + nghiêng)
    ║     Vùng đặt rác   ║    Có gờ 1cm 3 cạnh, 1 cạnh mở
    ╚═════════╤═════════╝
              │ ← Servo SG90 (nghiêng 0°↔45°)
              │
              │ ← Trục xoay
              │
         ┌────┴────┐ ← Stepper 28BYJ-48 (xoay 0°/120°/240°)
    ─────┼─────────┼───── Nắp thùng
         │    │    │
         │ ╱──┼──╲ │
         │╱ Ô1│Ô2 ╲│ ← 3 ngăn rác (120° mỗi ngăn)
         │    │    │
         │  Ô3│    │
         └────┴────┘ ← Vỏ thùng Ø35-40cm
```

---

## Kích Thước

| Thành phần | Kích thước |
|------------|-----------|
| Thùng tổng thể | Ø 35-40cm × Cao 45cm |
| Khay đặt rác | 15 × 15cm, dày 3mm, gờ 1cm |
| Cột camera | Ø 10mm × cao 15cm |
| 3 ngăn chứa | Chia 120°, cao 35cm |
| Camera→Khay | 12-15cm |

---

## Vật Liệu (Chỉ ~120-200k VNĐ)

| # | Vật liệu | Giá |
|---|----------|-----|
| 1 | Thùng nhựa tròn (mua sẵn) | 40-80k |
| 2 | Mica 3mm (khay + 3 vách ngăn) | 20-30k |
| 3 | Stepper 28BYJ-48 + ULN2003 | 25-35k |
| 4 | Servo SG90 | 15-25k |
| 5 | Thanh nhôm/nhựa (cột camera) | 10-15k |
| 6 | Ốc vít + keo | 10-15k |

### Không cần (tiết kiệm ~150k so với V1):
- ❌ Vòng bi lazy susan
- ❌ Bộ bánh răng lớn
- ❌ Đĩa xoay lớn Ø38cm
- ❌ Cửa sập + bản lề

---

## Kết Nối Điện

```
ESP32-CAM
  ├── GPIO 12-15 → ULN2003 → Stepper (xoay khay)
  ├── GPIO 2     → Servo SG90 (nghiêng khay)
  ├── GPIO 4     → HC-SR04 Trigger
  ├── GPIO 3     → HC-SR04 Echo
  ├── GPIO 1     → LED WS2812B (3 LED RGB)
  ├── 5V / GND   → Nguồn chung
```

**Chỉ cần 7 GPIO → ESP32-CAM đủ dùng, KHÔNG cần Arduino Nano phụ!**

---

## Lắp Ráp (~2 giờ)

1. **Thùng** (30p): Cắt vách ngăn, dán vào thùng tạo 3 ô
2. **Khay** (20p): Cắt mica 15×15, dán gờ 3 cạnh, gắn servo 
3. **Motor** (15p): Gắn stepper giữa nắp, nối trục → servo → khay
4. **Camera** (15p): Gắn cột + ESP32-CAM nhìn xuống + đèn LED
5. **Mạch** (30p): Đấu nối + nạp code + test

---

> Xem file [claude.md](./claude.md) để theo dõi tiến độ tổng thể dự án.
