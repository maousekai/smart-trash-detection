# Phân loại rác qua ảnh

Từ thư mục gốc của repo, cài các gói Python và khởi động FastAPI. Máy có thể chạy suy luận bằng CPU hoặc GPU.

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -r ai_server/requirements.txt
python ai_server/app.py
```

Mở [dashboard trên máy](http://localhost:5000), chọn **Tải Ảnh Lên** và gửi ảnh một món rác. Trang hiển thị nhãn tiếng Việt và độ tin cậy. Giới hạn mỗi ảnh là 12 MiB và 30 megapixel. Các nhãn gồm **pin, bìa carton, thủy tinh, kim loại, giấy, nhựa và rác khác**. Lớp cuối gộp quần áo, giày, rác sinh học và nhãn `trash` của dữ liệu nguồn. Điểm tin cậy là xác suất softmax của nhãn dự đoán. Mô hình trả một nhãn cho cả ảnh.

API `POST /predict` nhận ảnh dưới dạng multipart ở trường `image`. Bốn ngăn vật lý của hệ thống vẫn dùng mã servo từ 1 đến 4. Ba nhãn kim loại, giấy và nhựa có mã riêng. Các nhãn còn lại dùng mã 4.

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

Kết quả gồm **10.332 ảnh train, 1.292 ảnh validation và 1.294 ảnh test**, chia theo lớp với seed 42. File `.training-data/manifest.csv` ghi tên nguồn, đường dẫn ảnh trong ZIP, SHA-256, nhãn và tập tương ứng. Số lượng từng lớp nằm trong [thống kê dữ liệu](model/seven_class/dataset.json).

## Huấn luyện và chọn model

```bash
python -m ai_server.train.compare
```

Lệnh tải trọng số ImageNet cho ResNet-18, MobileNetV3-Small và AlexNet từ TorchVision. Mỗi backbone được giữ cố định. Script lấy trung bình đặc trưng của ảnh RGB 224 × 224 và bản lật ngang, sau đó huấn luyện đầu phân loại bảy lớp trong 35 epoch bằng AdamW. Cả ba model dùng cùng manifest. Macro-F1 tính F1 riêng cho từng lớp rồi lấy trung bình để mỗi lớp có trọng số ngang nhau khi chọn checkpoint và kiến trúc.

Để chạy riêng một model, dùng `--model resnet18`, `--model mobilenet_v3_small` hoặc `--model alexnet`. Khi đủ ba kết quả, chạy `python -m ai_server.train.compare --select` để đóng gói model có macro-F1 validation cao nhất. Báo cáo JSON của từng kiến trúc chứa accuracy, macro-F1, precision/recall/F1 từng lớp và ma trận nhầm lẫn trên tập test. Hàng là nhãn thật, cột là nhãn dự đoán theo thứ tự trong trường `labels`.

## Kết quả trên 1.294 ảnh test

| Kiến trúc | Macro-F1 validation | Accuracy test | Macro-F1 test |
| --- | ---: | ---: | ---: |
| [ResNet-18](model/seven_class/resnet18.json) | 92,38% | 93,82% | 92,51% |
| [MobileNetV3-Small](model/seven_class/mobilenet_v3_small.json) | 90,23% | 92,27% | 90,92% |
| [AlexNet](model/seven_class/alexnet.json) | 89,31% | 90,73% | 89,18% |

Dashboard dùng ResNet-18. Repo chứa cả backbone và đầu phân loại nên có thể suy luận ngoại tuyến sau khi cài thư viện. Model dự đoán đúng 1.214 ảnh test. F1 thấp nhất thuộc lớp kim loại (86,38%). Các số liệu trên đo hiệu năng với ảnh từ ba nguồn Kaggle.

## Kết nối ESP32

Dùng `ipconfig` để tìm địa chỉ IPv4 của máy chạy FastAPI. Cập nhật địa chỉ trong `wifi_config.h` của ESP32-CAM và ESP32 Controller. Hai thiết bị và máy chạy server cần kết nối cùng mạng để sử dụng dashboard và API.
