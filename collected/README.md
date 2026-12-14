# Ảnh bổ sung từ Wikimedia Commons

Bộ ảnh được thu thập tự động qua [MediaWiki API](https://commons.wikimedia.org/w/api.php) cho thí nghiệm này. Đây là ảnh của các tác giả trên Commons. Nhóm có thể trình bày quy trình crawl, lọc và gán nhãn. Không tính đây là ảnh nhóm tự chụp.

[Danh sách 210 ảnh](manifest.csv) ghi lớp, chuyên mục gợi ý, tên tác phẩm, tác giả, giấy phép, liên kết giấy phép, trang nguồn, URL tệp ảnh, mã trang và SHA-256. Ảnh lưu nguyên byte bản JPEG thu từ Commons với chiều rộng yêu cầu 500 px. Mỗi ảnh giữ giấy phép riêng ghi trong bảng. Giấy phép mã nguồn không áp dụng cho các ảnh này.

1. Truy vấn ảnh theo chuyên mục, lọc JPEG có thông tin tác giả, chọn các giấy phép CC BY, CC BY-SA, CC0 hoặc ảnh thuộc phạm vi công cộng.
2. Xem ảnh thu nhỏ và bỏ các trường hợp chủ thể không rõ. So SHA-256 và dHash với cả ba kho gốc và các ảnh đã chọn. Loại cặp cách nhau tối đa ba bit. Kiểm tra này có thể bỏ sót ảnh cắt lại hay chụp cùng một vật từ góc khác.
3. Giữ 30 ảnh mỗi lớp. Chỉ thêm vào train sau khi chia dữ liệu gốc. Mỗi ảnh tạo 6 mẫu gồm ảnh gốc, lật ngang, xoay ±12° có cắt mép và hai mức sáng. Tổng cộng 1.260 mẫu, trong đó 1.050 là biến thể. Các phép biến đổi chỉ dùng nội bộ khi train.
4. [Ảnh demo](example.jpg) của [TaurusEmerald](https://commons.wikimedia.org/wiki/File:E-Circuit_AA_Alkaline_Battery.jpg) theo [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) được giữ riêng, ngoài cả ba tập. Xem [thông tin nguồn](example.json).

Chạy tại thư mục gốc với Python và requests.

```bash
python collected/crawl.py
python collected/crawl.py --discover candidates.jsonl
```

Lệnh đầu xác thực các tệp đã có và tải lại ảnh thiếu theo danh sách đã duyệt. Lệnh sau ghi một danh sách ứng viên mới từ các chuyên mục trong bảng. Nội dung Commons có thể thay đổi nên cần duyệt lại trước khi dùng ảnh mới.

[Ảnh demo thứ hai](second.jpg) chụp nhiều viên pin AA, do [Cyberpunk](https://commons.wikimedia.org/wiki/File:Diferentes_Pilhas_AA.JPG) công bố theo [CC0](https://creativecommons.org/publicdomain/zero/1.0/). [Thông tin nguồn](second.json) có mã kiểm tra tệp. Ảnh này cũng nằm ngoài ba tập dữ liệu. Chọn ảnh sau khi đánh giá để minh họa ảnh hưởng của hướng chụp, không dùng để tính lại các chỉ số.
