# Hai mô hình CNN phân loại rác

## Demo trên web

Xem [cách khởi động](../README.md). Trình duyệt gửi một ảnh tại `POST /predict`, trường multipart `image`. Ứng dụng đọc tối đa 12 MiB và kiểm tra kích thước tối đa 30 megapixel. Ảnh không hợp lệ trả HTTP 400, quá giới hạn trả HTTP 413. Các nhãn gồm pin, bìa carton, thủy tinh, kim loại, giấy, nhựa và rác khác. Lớp cuối gộp quần áo, giày, rác sinh học và nhãn `trash`.

```bash
curl -F "image=@photo.jpg" http://localhost:5000/predict
```

`models` chứa hai kết quả, `agreement` cho biết hai nhãn có khớp hay không. Các trường `prediction`, `confidence` và `label_vi` ở cấp ngoài ứng với mô hình chính, chọn theo macro-F1 validation. Điểm softmax thể hiện mức tin cậy của mô hình với từng ảnh. Hai mô hình có thể cùng dự đoán sai, đặc biệt khi vật liệu có hình dạng tương tự.

## Nạp checkpoint trên CPU

Chạy từ thư mục gốc, với ảnh của bạn ở `photo.jpg`. Mỗi file PT chứa đủ trọng số, nhãn và cấu hình. Giữ các file JSON cạnh checkpoint để kiểm tra SHA-256 trước khi nạp.

```python
from PIL import Image
from ai_server.model import TrashClassifier

with Image.open("photo.jpg") as image:
    for name in ("mini_vgg", "shufflenet_v2_x0_5"):
        model = TrashClassifier(name, device="cpu")
        label, confidence, title = model.predict(image)
        print(name, title, f"{confidence:.1%}")
```

`TrashClassifier()` tự chọn [mô hình tốt nhất trên validation](model/scratch/selected.json). Ảnh được xoay theo EXIF, chuyển RGB, thu về 224 × 224 như bước chuẩn bị dữ liệu rồi về 64 × 64 và chuẩn hóa về [-1, 1]. Không cần internet để suy luận sau khi đã cài các gói Python.

## Kiến trúc và quy trình

[Danh mục CNN của TorchVision](https://docs.pytorch.org/vision/stable/models.html) gồm AlexNet, VGG, ResNet, DenseNet, EfficientNet, MobileNet và ShuffleNet. Thí nghiệm dùng đúng hai kiến trúc và khởi tạo ngẫu nhiên toàn bộ trọng số.

| Mô hình | Cách xây dựng | Tham số |
| --- | --- | ---: |
| [ShuffleNetV2 ×0.5](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.shufflenet_v2_x0_5.html) | Gọi hàm có sẵn với `weights=None` và 7 đầu ra | 348.967 |
| [MiniVGG](scratch.py) | Tự xây theo ý tưởng [VGG](https://arxiv.org/abs/1409.1556). Bốn khối có 16, 32, 64 và 96 kênh. Mỗi khối lặp Conv 3×3, BatchNorm và ReLU hai lần rồi MaxPool. Cuối mạng là global average pooling, dropout 0,25 và lớp tuyến tính | 211.607 |

```mermaid
flowchart TD
  A[Ba bộ ảnh] --> B[Gộp ảnh trùng và bỏ nhóm xung đột]
  B --> C[Chia theo từng lớp]
  C --> D[Train · 10.331 ảnh]
  C --> E[Validation · 1.292 ảnh]
  C --> F[Test · 1.294 ảnh]
  D --> G[Cân bằng và tăng cường dữ liệu]
  G --> H[ShuffleNetV2]
  G --> I[MiniVGG]
  H --> J[Chọn checkpoint theo macro-F1]
  I --> J
  E --> J
  J --> K[Đánh giá hai checkpoint đã chọn]
  F --> K
  K --> L[Web và báo cáo]
```

## Tái tạo tập dữ liệu

Tải ba kho ZIP vào thư mục `.training-data` ở gốc repo. Lệnh dưới đây dùng PowerShell.

```powershell
New-Item -ItemType Directory -Force .training-data
curl.exe -fL https://www.kaggle.com/api/v1/datasets/download/karansolanki01/garbage-classification -o .training-data/karan.zip
curl.exe -fL https://www.kaggle.com/api/v1/datasets/download/feyzazkefe/trashnet -o .training-data/trashnet.zip
curl.exe -fL https://www.kaggle.com/api/v1/datasets/download/sumn2u/garbage-classification-v2 -o .training-data/sumn2u.zip
python -m ai_server.train.prepare
```

| Bộ dữ liệu | Số ảnh đầu vào | SHA-256 của ZIP đã dùng |
| --- | ---: | --- |
| [Garbage Classification](https://www.kaggle.com/datasets/karansolanki01/garbage-classification) | 4.133 | `cb69b58bfd3410520faa9609406a3c11ad586810a8230a262f1e1b03ed7e4a9f` |
| [TrashNet](https://www.kaggle.com/datasets/feyzazkefe/trashnet) | 2.527 | `ed00660de036dc65ac34e412f64d3cbed8dae064b145cfcbe86134e000741ae0` |
| [Garbage Dataset V2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2) | 12.259 ảnh trong `original/` | `af6999d71c5bdf64e19030fe4d8a40086d36b2c3abda5d0fc93fc5069967efaf` |

Script gộp tệp trùng SHA-256 và các ảnh có dHash 64 bit cách nhau tối đa 3 bit. Mỗi nhóm đồng nhãn đóng góp một ảnh đại diện. Các nhóm xung đột nhãn chứa tổng cộng 486 ảnh được loại trước khi chia. Phương pháp này có thể bỏ sót ảnh cắt lại hoặc ảnh chụp cùng một vật ở góc khác.

Lần chạy này dùng Python 3.12, Pillow 13.0, PyTorch 2.6.0 CPU và TorchVision 0.21.0. [Manifest mới](model/scratch/dataset.json) có 12.917 ảnh, ít hơn bản thử nghiệm cũ một ảnh thủy tinh ở tập train. Kiểm tra hash manifest khi tái lập vì các phiên bản thư viện xử lý ảnh có thể cho kết quả dHash khác nhau.

| Lớp | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Pin | 677 | 85 | 85 |
| Bìa carton | 1.053 | 132 | 132 |
| Thủy tinh | 1.583 | 198 | 198 |
| Kim loại | 855 | 107 | 107 |
| Giấy | 1.056 | 132 | 132 |
| Nhựa | 1.248 | 156 | 157 |
| Rác khác | 3.859 | 482 | 483 |
| **Tổng** | **10.331** | **1.292** | **1.294** |

Mỗi epoch lấy 1.475 lượt mỗi lớp, tổng 10.325 lượt. Với lớp ít ảnh, thuật toán xáo trộn và dùng hết một vòng trước khi lặp lại. Với lớp nhiều ảnh, nó lấy tập con mới qua từng epoch. Chỉ tập train có lật ngang, thay đổi độ sáng và dịch ảnh với biên phản chiếu. Validation và test giữ nguyên phân bố.

## Huấn luyện lại

Cài các gói huấn luyện trước khi chạy bước chuẩn bị bên trên. Thực hiện ở thư mục gốc. Lệnh so sánh ghi đè checkpoint và báo cáo trong `ai_server/model/scratch/`. Nếu cần giữ kết quả đã có, sao lưu thư mục này trước.

```bash
python -m pip install -r ai_server/requirements-web.txt scikit-learn matplotlib
python -m ai_server.train.prepare
python -m ai_server.train.compare --epochs 12 --batch 128 --lr 0.003 --flip 0.5 --brightness 0.15 --shift 4
```

Dùng AdamW, weight decay 0,001, cosine annealing và cross-entropy. Seed 42 được đặt lại cho mỗi mô hình. `--flip` là xác suất lật ngang, `--brightness` là biên độ tương đối và `--shift` là số pixel dịch tối đa mỗi trục. Xem [các phép biến đổi ảnh](https://docs.pytorch.org/vision/stable/transforms.html) và [cách cài đặt](train/samples.py).

Để huấn luyện riêng, thêm `--model mini_vgg` hoặc `--model shufflenet_v2_x0_5`. Sau khi huấn luyện đủ hai mô hình, dùng `python -m ai_server.train.compare --select`. Lệnh này đối chiếu hash manifest, checksum checkpoint, nhãn, cấu hình và tính lại macro-F1 validation trước khi so sánh. Không dùng điểm test để chọn epoch hoặc kiến trúc. Khởi động lại web sau khi cập nhật model.

## Kết quả thực nghiệm

| Kiến trúc | Macro-F1 validation | Accuracy test | Macro precision | Macro recall | Macro-F1 test |
| --- | ---: | ---: | ---: | ---: | ---: |
| [MiniVGG](model/scratch/mini_vgg.json) | 67,34% | 66,85% | 63,93% | 69,20% | 65,59% |
| [ShuffleNetV2](model/scratch/shufflenet_v2_x0_5.json) | 57,75% | 58,35% | 55,64% | 60,59% | 56,75% |

Cả hai chọn epoch 12. MiniVGG dự đoán đúng 865 ảnh, hơn ShuffleNetV2 110 ảnh trên tập test. Trong 157 ảnh nhựa, MiniVGG nhận đúng 91 ảnh và nhầm 20 ảnh thành thủy tinh. Nên chú ý nhóm này khi thử ảnh mới.

Web giữ nguyên nhãn và báo độ tin cậy thấp khi điểm dưới 60%. Mốc tin cậy cao là ngưỡng nhỏ nhất từ 60% đến 100%, bước 1 điểm phần trăm, có ít nhất 30 ảnh validation đạt ngưỡng với tỷ lệ đúng từ 90%. MiniVGG đạt mốc ở 74% và ShuffleNetV2 ở 85%. Đây là ngưỡng tham khảo trên validation, không bảo đảm độ chính xác cho ảnh ngoài tập dữ liệu.

Khi nạp lại 1.294 ảnh gốc qua `predict` trên CPU hai luồng, ma trận khớp với báo cáo. Trung vị và p95 thời gian dự đoán lần lượt là 3,66 và 9,69 ms cho MiniVGG, 5,67 và 13,25 ms cho ShuffleNetV2. Đo sau giải mã ảnh, chưa tính thời gian truyền HTTP. Các báo cáo ImageNet trước đây thuộc thí nghiệm riêng ở `model/seven_class/`.

[Bảng CSV](model/scratch/comparison.csv) · [Đường học](model/scratch/curves.png) · [Phân bố lớp](model/scratch/balance.png)

![So sánh chỉ số và F1 từng lớp](model/scratch/comparison.png)

![Ma trận nhầm lẫn với nhãn thật theo hàng và dự đoán theo cột](model/scratch/confusion.png)

## Kiểm thử

```bash
python -m pip install pytest httpx scikit-learn
python -m pytest -q tests/test_api.py tests/test_scratch.py
```
