# Huấn luyện và đánh giá hai CNN

[Chạy trên Colab](https://colab.research.google.com/drive/11iBevXaRv599544d8Yd0YLvheReupUFv?usp=sharing) · [Notebook](../SmartTrash.ipynb) · [Checkpoint định kỳ](../colab_checkpoints)

## Dùng lại trọng số

Đặt ảnh trong thư mục gốc với tên `photo.jpg`. Mỗi tệp PT chứa trọng số, nhãn và cấu hình. Các tệp JSON dùng để kiểm tra SHA-256 và nạp chính sách suy luận.

```python
from PIL import Image
from ai_server.model import TrashClassifier

with Image.open("photo.jpg") as image:
    for name in ("resnet18", "mobilenet_v3_small"):
        model = TrashClassifier(name, device="cpu")
        label, confidence, title = model.predict(image)
        print(name, title, f"{confidence:.1%}")
```

`TrashClassifier()` tự chọn [mô hình tốt nhất trên validation](model/colab/selected.json). Ảnh được xoay theo EXIF, chuyển RGB, thu về 224 × 224 như bước chuẩn bị dữ liệu rồi về 64 × 64 và chuẩn hóa về [-1, 1]. Không cần internet để suy luận sau khi đã cài các gói Python.

## Kiến trúc và quy trình

Hai mạng tự xây trong [scratch.py](scratch.py) với trọng số khởi tạo ngẫu nhiên. Các kiến trúc tham khảo gồm [MobileNet](https://arxiv.org/abs/1905.02244), [ResNet](https://arxiv.org/abs/1512.03385) và [các họ CNN khác](https://docs.pytorch.org/vision/stable/models.html).

| Mô hình | Cách xây dựng | Tham số |
| --- | --- | ---: |
| ResNet-18 | Baseline với 8 khối residual chia thành 4 tầng, mỗi tầng 2 khối. Giảm chiều rộng còn 1/4 với 16, 32, 64, 128 kênh và dùng Conv 3×3 thay cho phần đầu 7×7 để giữ chi tiết ảnh nhỏ | 701.079 |
| MobileNetV3-Small | 11 khối residual đảo với tích chập depthwise 3×3 và 5×5. Có 9 khối dùng squeeze-and-excitation. Đầu ra qua 576 kênh, global average pooling, lớp 1.024 nút, Hard-Swish, dropout 0,20 và lớp phân loại | 1.525.031 |

```mermaid
flowchart TD
  A[Ba kho Kaggle] --> B[Gộp ảnh trùng và bỏ nhóm xung đột]
  B --> C[Chia theo lớp]
  C --> D[Train · 10.331 ảnh]
  C --> E[Validation · 1.292 ảnh]
  C --> F[Test · 1.294 ảnh]
  P[Commons · 210 ảnh] --> Q[Tạo 1.260 mẫu]
  Q --> G[Cân bằng · 1.655 lượt mỗi lớp]
  D --> G
  G --> H[MobileNetV3-Small]
  G --> I[ResNet-18]
  H --> J[Chọn checkpoint và cấu hình suy luận]
  I --> J
  E --> J
  J --> K[Đánh giá hai mạng]
  F --> K
  K --> L[Đọc trọng số và dự đoán trên Colab]
```

## Tái tạo dữ liệu

Chạy từ thư mục gốc với Python 3.12. Lần thực nghiệm dùng PyTorch 2.6.0 CPU và Pillow 13.0.0. Các lệnh sau tải ba kho ZIP, xác minh SHA-256, chia tập và bổ sung ảnh đã duyệt trong Git.

```bash
python -m pip install torch numpy Pillow==13.0.0 requests scikit-learn matplotlib
python -m ai_server.train.download
python -m ai_server.train.prepare
python -m ai_server.train.collected
```

| Bộ dữ liệu | Số ảnh đầu vào | SHA-256 của ZIP đã dùng |
| --- | ---: | --- |
| [Garbage Classification](https://www.kaggle.com/datasets/karansolanki01/garbage-classification) | 4.133 | `cb69b58bfd3410520faa9609406a3c11ad586810a8230a262f1e1b03ed7e4a9f` |
| [TrashNet](https://www.kaggle.com/datasets/feyzazkefe/trashnet) | 2.527 | `ed00660de036dc65ac34e412f64d3cbed8dae064b145cfcbe86134e000741ae0` |
| [Garbage Dataset V2](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2) | 12.259 ảnh trong `original/` | `af6999d71c5bdf64e19030fe4d8a40086d36b2c3abda5d0fc93fc5069967efaf` |

Script gộp tệp trùng SHA-256 và các ảnh có dHash 64 bit cách nhau tối đa 3 bit. Mỗi nhóm đồng nhãn đóng góp một ảnh đại diện. Các nhóm xung đột nhãn chứa tổng cộng 486 ảnh được loại trước khi chia. Phương pháp này có thể bỏ sót ảnh cắt lại hoặc ảnh chụp cùng một vật ở góc khác.

[Bộ ảnh Commons](../collected/README.md) gồm 30 ảnh mỗi lớp. Kiểm tra trùng với cả ba nguồn và trong chính bộ ảnh mới trước khi tạo biến thể. Tất cả 1.260 mẫu này nằm trong train. Các số liệu test phản ánh ba kho dữ liệu ban đầu. Ảnh demo được giữ riêng.

| Lớp | Train | Validation | Test |
| --- | ---: | ---: | ---: |
| Pin | 857 | 85 | 85 |
| Bìa carton | 1.233 | 132 | 132 |
| Thủy tinh | 1.763 | 198 | 198 |
| Kim loại | 1.035 | 107 | 107 |
| Giấy | 1.236 | 132 | 132 |
| Nhựa | 1.428 | 156 | 157 |
| Rác khác | 4.039 | 482 | 483 |
| **Tổng** | **11.591** | **1.292** | **1.294** |

Cân bằng bằng cách chọn 1.655 lượt mỗi lớp, tổng 11.585 lượt mỗi epoch. Lớp ít ảnh được xáo trộn hết một vòng trước khi lặp. Lớp đông ảnh được lấy một tập con mới mỗi epoch. [Thống kê và mã SHA-256 của manifest](model/colab/dataset.json) dùng để đối chiếu khi tái tạo dữ liệu.

## Huấn luyện và lưu trạng thái

Lệnh sau huấn luyện cả hai mạng và chạy đánh giá. Dùng thư mục riêng để tránh thay đổi các tệp đã công bố.

```bash
python -m ai_server.train.compare --epochs 20 --batch 128 --lr 0.003 --output .training-data/run
```

Checkpoint ở mỗi epoch chẵn lưu trạng thái mạng, EMA, AdamW, scheduler, lịch sử, bộ sinh số ngẫu nhiên và bản tốt nhất. Tệp tốt nhất được lưu riêng ngay khi macro-F1 validation tăng. Khi train tiếp, giữ nguyên cấu hình và chỉ ra checkpoint cho từng mô hình. Ví dụ chạy tiếp từ epoch 18 đến 20 với các tệp trong Git.

```bash
python -m ai_server.train.compare --model resnet18 --resume colab_checkpoints/resnet18/epoch_18.pt --output .training-data/resumed
python -m ai_server.train.compare --model mobilenet_v3_small --resume colab_checkpoints/mobilenet_v3_small/epoch_18.pt --output .training-data/resumed
python -m ai_server.train.compare --select --output .training-data/resumed
```

| Tham số | Ý nghĩa |
| --- | --- |
| `--degrees 15`, `--zoom 0.12` | Góc xoay từ −15° đến 15° và hệ số lấy mẫu từ 0,88 đến 1,12 |
| `--flip 0.5`, `--shift 4` | Xác suất lật ngang 50% và dịch tối đa 4 pixel mỗi trục |
| `--brightness 0.15` | Hệ số độ sáng ngẫu nhiên từ 0,85 đến 1,15 |
| `--smoothing 0.03` | Trộn 3% phân bố đều vào nhãn khi tính cross-entropy |
| `--ema 0.98` | Lấy trung bình trượt trọng số và thống kê BatchNorm sau mỗi bước tối ưu. Hệ số tăng dần đến 0,98 |

Cả hai mạng đều dùng seed 42, AdamW với weight decay 0,001 và cosine annealing. Các phép biến đổi hình học được gộp vào một lần nội suy song tuyến tính với biên phản chiếu. Xem [cài đặt tăng cường dữ liệu](train/samples.py) và [tài liệu về phép biến đổi ảnh](https://docs.pytorch.org/vision/stable/transforms.html).

### Chọn mô hình và cách dự đoán

1. Sau mỗi epoch, đánh giá trọng số trung bình trên ảnh validation gốc. Giữ checkpoint có macro-F1 cao nhất. Trường `validation_macro_f1` trong checkpoint lưu điểm này.
2. Đối chiếu SHA-256 của manifest và checkpoint, thứ tự nhãn và cấu hình giữa hai lần huấn luyện. Tính lại điểm validation để kiểm tra việc nạp trọng số.
3. Với mỗi mạng, thử một ảnh gốc, hai ảnh gồm bản lật ngang hoặc sáu ảnh gồm thêm các phiên bản xoay ±8° và bản lật của chúng. Lấy trung bình đầu ra trước softmax. Thử ba mức hiệu chỉnh theo tần suất lớp trong train để bù ảnh hưởng của việc lấy mẫu đều. Với lớp `k`, cộng `α × log(n_k / n_trung_bình)` vào điểm của lớp, trong đó α là 0, 0,5 hoặc 1.
4. Chọn cách có accuracy validation cao nhất trong số các cách đạt macro-F1 ít nhất bằng dự đoán một ảnh gốc chưa hiệu chỉnh. Nếu bằng điểm, ưu tiên macro-F1 rồi đến ít lượt xử lý hơn. Trường `validation` trong báo cáo chứa điểm của cấu hình đã chọn, còn `validation_candidates` ghi cả chín kết quả.
5. Chọn mạng chính theo macro-F1 validation sau hiệu chỉnh. Sau khi cố định cả hai cấu hình, đánh giá trên test. Colab dùng đúng các phép biến đổi và hệ số trong báo cáo khi nhận ảnh mới.

## Kết quả thực nghiệm

| Kiến trúc | Macro-F1 validation | Accuracy test | Macro precision | Macro recall | Macro-F1 test |
| --- | ---: | ---: | ---: | ---: | ---: |
| [ResNet-18](model/colab/resnet18.json) | 69,28% | 71,25% | 68,22% | 69,01% | 68,51% |
| [MobileNetV3-Small](model/colab/mobilenet_v3_small.json) | 69,05% | 70,02% | 67,34% | 67,54% | 67,41% |

Chọn **ResNet-18** bằng macro-F1 validation sau hiệu chỉnh. Xem [bảng tổng hợp](model/colab/comparison.csv), [đường học](model/colab/curves.png) và [phân bố lớp](model/colab/balance.png).

![So sánh chỉ số và F1 từng lớp](model/colab/comparison.png)

![Ma trận nhầm lẫn với nhãn thật theo hàng và dự đoán theo cột](model/colab/confusion.png)

## Kiểm thử

```bash
python -m pip install -r ai_server/requirements-web.txt pytest httpx scikit-learn
python -m pytest -q tests/test_api.py tests/test_scratch.py
```

<details>
<summary>Ứng dụng web cũ, tùy chọn</summary>

Chạy `python ai_server/app.py` và mở [localhost:5000](http://localhost:5000) nếu cần kiểm thử giao diện cũ. Notebook Colab hoạt động độc lập.

</details>
