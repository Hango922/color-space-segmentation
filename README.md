# Phân tích mô hình màu và phân đoạn ảnh RGB/HSV

**Tên repository:** `color-space-segmentation`

Đồ án kết thúc môn Xử lý hình ảnh: xây dựng ứng dụng Python để phân tích các mô hình màu RGB, CMY, CMYK, HSV và so sánh phân đoạn ảnh bằng ngưỡng RGB/HSV. Các công thức xử lý ảnh được cài đặt bằng NumPy; giao diện sử dụng Tkinter và Matplotlib.

## Chức năng

- Chuyển đổi và hiển thị các kênh RGB, CMY, CMYK, HSV.
- Vẽ histogram và thống kê từng kênh màu.
- Phân đoạn theo màu đỏ, xanh lá, xanh dương, vàng hoặc ngưỡng tùy chỉnh.
- So sánh mask RGB/HSV bằng IoU và Dice.
- Khảo sát ảnh hưởng của điều kiện ánh sáng.
- Xử lý tập ảnh và đánh giá Precision, Recall, IoU khi có mask chuẩn (ground truth).
- Lưu, nạp bộ ngưỡng JSON và xuất kết quả.

**Lưu ý về đánh giá:** IoU/Dice giữa hai mask RGB và HSV thể hiện mức độ đồng thuận giữa hai phương pháp. Đánh giá với mask chuẩn được trình bày riêng khi có ground truth.

## Cài đặt và chạy

Cần Python **3.11 trở lên**, có Tkinter. Môi trường đã dùng để kiểm tra dự án là Python 3.14.3 trên Windows.

Mở terminal tại thư mục dự án:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

Ứng dụng có ảnh mẫu tự sinh để chạy thử ngay. Bấm **Chọn ảnh từ máy** để xử lý ảnh riêng. Sau khi cài thư viện, cũng có thể nhấp đúp `Mo_ung_dung.bat`.

Chạy xử lý ảnh qua dòng lệnh, không mở cửa sổ:

```powershell
.\.venv\Scripts\python.exe color_segmentation.py --image "duong-dan-den-anh.jpg" --target red --no-show
```

Thay đường dẫn trong ví dụ bằng ảnh thực tế. Kết quả được lưu trong `output/`.

## Cấu trúc dự án

```text
color-space-segmentation/
├── app.py                    # Giao diện desktop
├── app_services.py           # Cấu hình, tập ảnh và xuất kết quả
├── color_segmentation.py     # Công thức chuyển đổi và phân đoạn
├── tests/                    # Kiểm thử
├── requirements.txt          # Thư viện chạy ứng dụng
├── requirements-dev.txt      # Thư viện kiểm thử
├── Mo_ung_dung.bat           # Mở ứng dụng trên Windows
├── HUONG_DAN.md              # Hướng dẫn và giải thích thuật toán
└── README.md
```

Xem [HUONG_DAN.md](HUONG_DAN.md) để biết cách sử dụng, quy ước dữ liệu và các công thức.

## Kiểm thử

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest tests -q
```

Các kiểm thử giao diện cần môi trường có thể khởi tạo cửa sổ Tkinter.

## Đưa lên GitHub

Tạo repository trống với tên **`color-space-segmentation`** trên tài khoản GitHub của bạn. Phần mô tả có thể dùng:

> Đồ án Xử lý hình ảnh: phân tích RGB, CMY, CMYK, HSV và phân đoạn ảnh theo ngưỡng RGB/HSV bằng Python, NumPy và Tkinter.

Không khởi tạo README, license hoặc `.gitignore` trên GitHub vì thư mục này đã có các tệp cần thiết. Sau đó chạy:

```powershell
git remote add origin https://github.com/TEN_TAI_KHOAN/color-space-segmentation.git
git push -u origin main
```

Thay `TEN_TAI_KHOAN` bằng tên tài khoản của bạn. Các lệnh trên yêu cầu dự án đã có commit đầu tiên và Git đã xác thực với GitHub.

Thư mục `output/`, môi trường Python và cache kiểm thử không được đưa vào Git. Thư mục `Báo cáo/` chứa đề thi, phiếu đánh giá và `PROMPT_NANG_CAP.md` là tài liệu làm việc cục bộ, cũng được loại khỏi repository mặc định.
