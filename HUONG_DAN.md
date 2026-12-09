# Hướng dẫn sử dụng và thuật toán của app phân tích màu

Tài liệu dành cho người sử dụng và thành viên nhóm cần trình bày đồ án. Nội dung đối chiếu với `app.py`, `app_services.py` và `color_segmentation.py` ngày 03/12/2026.

## Mở ứng dụng

Nhấp đúp **Mo_ung_dung.bat** trong thư mục dự án. App khởi động bằng ảnh mẫu gồm bảy màu và gradient sáng.

Bạn cũng có thể mở PowerShell tại thư mục dự án và chạy lệnh sau.

```powershell
python app.py
```

Máy hiện tại đã có thư viện cần thiết. Khi chuyển sang máy khác, cài Python có Tkinter rồi cài thư viện bằng lệnh sau.

```powershell
python -m pip install numpy matplotlib Pillow
```

## Sử dụng

1. Bấm **Chọn ảnh từ máy** để nạp ảnh PNG, JPG, BMP, TIFF hoặc WebP 8-bit.
2. Chọn màu mục tiêu. App tự điền ngưỡng cho đỏ, xanh lá, xanh dương hoặc vàng.
3. Chỉnh ngưỡng rồi bấm **Áp dụng ngưỡng**. RGB dùng 0–255, Hue dùng 0–360°, S/V dùng 0–100%. Khoảng Hue có cận dưới lớn hơn cận trên đi qua 0°, chẳng hạn 340° đến 20°.
4. Xem **Phân đoạn** để đối chiếu ảnh kết quả và mask RGB/HSV. IoU và Dice ở đây đo độ trùng của hai mask.
5. Mở **Kênh màu**, chọn RGB, CMY, CMYK hoặc HSV để xem từng kênh, histogram và thống kê trên ảnh đầy đủ.
6. Mở **Ánh sáng** để so sánh bốn điều kiện sáng với cùng bộ ngưỡng đã áp dụng.
7. Mở **Tập ảnh**, chọn **Thư mục GT…** nếu có mask chuẩn. Sau đó chọn nhiều ảnh bằng Ctrl hoặc Shift. App ghép tên ảnh với mask `<tên_gốc>.png`, hiện tiến độ, kết quả từng ảnh và bảng trung bình. Có thể bấm **Hủy giữa hai ảnh** để giữ phần đã hoàn thành.
8. Nếu có ground truth, dùng **Chọn mask chuẩn (GT)**. Mask cần là ảnh đen/trắng 0/255 cùng kích thước ảnh gốc. App tính thêm Precision, Recall và IoU theo GT cho ảnh hiện tại.
9. Bấm **Lưu kết quả…**, chọn các phạm vi cần xuất và thư mục. Có thể chọn ảnh hiện tại, đủ bốn mô hình màu, ánh sáng và tập ảnh của lần chạy gần nhất. Phân tích kênh và ánh sáng được tính bổ sung dù chưa mở tab. Mỗi lần xuất tạo một thư mục con mới.
10. Khi ô ngưỡng đã sửa, app hiện **Đã sửa ngưỡng, cần áp dụng** và nút **Áp dụng và lưu…**. Nút này áp dụng ngưỡng trước khi xuất ảnh hiện tại. Bộ ngưỡng của tập ảnh vẫn gắn với lần chạy tập ảnh đã hoàn thành.
11. Dùng **Lưu bộ ngưỡng…** để đặt tên và lưu JSON. Dùng **Nạp bộ ngưỡng…** để điền lại các ô, rồi bấm **Áp dụng ngưỡng**.
12. Sau khi xuất, bấm **Mở kết quả** để mở thư mục trong File Explorer.

Thanh cuộn bên trái giúp truy cập đầy đủ các nút trên màn hình thấp. Chọn ảnh mới sẽ bỏ mask chuẩn của ảnh trước.

## Mã nguồn và kiểm thử

- `app.py` chứa giao diện Tkinter và phần điều phối tác vụ nền.
- `app_services.py` kiểm tra cấu hình, ghép GT, xử lý tập ảnh và xuất báo cáo độc lập.
- `color_segmentation.py` chứa công thức NumPy tự viết cho chuyển đổi màu, phân ngưỡng, histogram và đánh giá.
- Tkinter cùng Matplotlib phụ trách giao diện và biểu diễn kết quả. Pillow chỉ đọc ảnh trong `load_image`.
- App thực hiện tính toán trên toàn bộ ảnh. Bản xem trước có thể lấy mẫu bằng slicing để giảm thời gian vẽ.

Chạy bộ kiểm thử theo quy trình ECC `python-testing`.

```powershell
python -m pip install pytest pytest-cov
python -m pytest tests -q --cov=color_segmentation --cov=app --cov=app_services --cov-branch
```

## 1. Kiến trúc và vai trò từng thành phần

| Thành phần | Vai trò |
|---|---|
| `Mo_ung_dung.bat` | Chuyển đến thư mục dự án và chạy `python app.py` |
| `app.py`, lớp `ColorApp` | Tạo cửa sổ, nhận thao tác, quản lý ảnh và ngưỡng, điều phối tác vụ, hiển thị và xuất kết quả |
| `color_segmentation.py` | Đọc và chuẩn hóa ảnh, chuyển đổi màu, phân đoạn, tính thống kê và chỉ số |
| `app_services.py` | Cấu hình JSON, xác thực ngưỡng, ghép GT, thống kê tập ảnh và xuất báo cáo |
| NumPy | Tính toán vector hóa trên mảng ảnh |
| Tkinter/ttk | Nút bấm, ô nhập, bảng, tab, hộp thoại và vòng lặp sự kiện |
| Matplotlib | Vẽ ảnh, histogram, colorbar và lưu hình |
| Pillow | Giải mã file ảnh qua `Image.open` trong `load_image` |
| `threading`, `queue` | Chạy tác vụ tính toán nền và chuyển kết quả về luồng giao diện |
| `multiprocessing` | Chạy xuất báo cáo bằng tiến trình spawn với Figure Agg độc lập |
| `tests/` | Kiểm thử công thức, dữ liệu biên, đọc ảnh, giao diện và xuất file |

Thuật toán phân đoạn dùng ngưỡng màu do người dùng lựa chọn. Mỗi pixel được xét độc lập theo giá trị các kênh. CMY và CMYK phục vụ chuyển đổi và phân tích kênh. RGB và HSV được dùng để tạo mask phân đoạn.

## 2. Quy ước dữ liệu

Gọi chiều cao ảnh là `h`, chiều rộng là `w`, tổng số pixel là `N = h × w`. Ký hiệu `H` trong phần HSV biểu diễn Hue.

| Dữ liệu | Kích thước | Kiểu và miền giá trị |
|---|---|---|
| Ảnh RGB | `(h, w, 3)` | `float32`, mỗi kênh trong `[0,1]` |
| Ảnh CMY | `(h, w, 3)` | `float32`, mỗi kênh trong `[0,1]` |
| Ảnh CMYK | `(h, w, 4)` | `float32`, mỗi kênh trong `[0,1]` |
| Ảnh HSV | `(h, w, 3)` | `float32`, `H ∈ [0,360)`, `S,V ∈ [0,1]` |
| Mask | `(h, w)` | `bool`, `True` cho pixel được chọn |
| Ngưỡng RGB trên giao diện | Hai bộ ba số | Thang `[0,255]` |
| Ngưỡng HSV trên giao diện | Hai bộ ba số | Hue `[0,360]`, S/V `[0,100]` phần trăm |

Trong mask chuẩn, màu trắng biểu diễn vùng mục tiêu và màu đen biểu diễn nền.

### Đọc và chuẩn hóa ảnh

Hàm `load_image` thực hiện các bước sau.

1. Kiểm tra file tồn tại.
2. Dùng `PIL.Image.open` và `np.asarray` để đọc dữ liệu.
3. Với ảnh xám, ghép ba bản sao của kênh xám thành RGB. Với RGBA, lấy ba kênh RGB. Ảnh có bảng màu được tra bằng chỉ số mảng. Ảnh CMYK được chuyển bằng hàm công thức tự viết.
4. Đổi ảnh RGB 8-bit sang `float32` và chia cho 255.
5. Kiểm tra hình dạng, miền giá trị và tính hữu hạn.

Với một giá trị kênh 8-bit `x₈`, giá trị chuẩn hóa là

$$
x = \frac{x_8}{255}.
$$

Hàm `to_uint8` lượng tử hóa ảnh chuẩn hóa bằng

$$
x_8 = \left\lfloor 255\,\operatorname{clip}(x,0,1)+0.5 \right\rfloor.
$$

`clip(x,0,1)` giới hạn giá trị về đoạn `[0,1]`. Giao diện Matplotlib có thể nhận trực tiếp mảng RGB float chuẩn hóa và mask Boolean.

## 3. Thuật toán chuyển đổi mô hình màu

Các công thức trong mục này được áp dụng đồng thời cho toàn bộ pixel bằng phép toán NumPy.

### 3.1. RGB sang CMY và phép ngược

Hàm `rgb_to_cmy` lấy màu bù của từng kênh.

$$
C=1-R,\qquad M=1-G,\qquad Y=1-B.
$$

Hàm `cmy_to_rgb` tính

$$
R=1-C,\qquad G=1-M,\qquad B=1-Y.
$$

Ví dụ, đỏ thuần `(R,G,B)=(1,0,0)` cho `(C,M,Y)=(0,1,1)`.

### 3.2. CMY sang CMYK

Hàm `cmy_to_cmyk` lấy phần chung của ba kênh làm kênh đen.

$$
K=\min(C,M,Y).
$$

Khi `K < 1`, ba kênh còn lại được tính bằng

$$
C'=\frac{C-K}{1-K},\qquad
M'=\frac{M-K}{1-K},\qquad
Y'=\frac{Y-K}{1-K}.
$$

Khi `K = 1`, đặt `C' = M' = Y' = 0`. Đây là trường hợp đen hoàn toàn.

Mã nguồn tạo mẫu số an toàn bằng `np.where` trước khi chia. Cách này bảo đảm nhánh có `K=1` vẫn có mẫu số hợp lệ khi NumPy đánh giá biểu thức.

### 3.3. CMYK sang RGB

Hàm `cmyk_to_rgb` dùng

$$
R=(1-C')(1-K),\qquad
G=(1-M')(1-K),\qquad
B=(1-Y')(1-K).
$$

CMYK trong đồ án sử dụng mô hình số học chuẩn hóa này.

### 3.4. RGB sang HSV

Trong hàm `rgb_to_hsv`, đặt

$$
V=\max(R,G,B),\qquad m=\min(R,G,B),\qquad \Delta=V-m.
$$

Độ bão hòa được tính bằng

$$
S=
\begin{cases}
0 & V=0,\\
\Delta/V & V>0.
\end{cases}
$$

Hue được tính theo kênh lớn nhất.

$$
H=
\begin{cases}
0 & \Delta=0,\\
60\left(\dfrac{G-B}{\Delta}\bmod 6\right) & \Delta>0,\ V=R,\\
60\left(\dfrac{B-R}{\Delta}+2\right) & \Delta>0,\ V=G,\\
60\left(\dfrac{R-G}{\Delta}+4\right) & \Delta>0,\ V=B.
\end{cases}
$$

Kết quả Hue được đưa về `[0,360)` bằng modulo 360. Khi các kênh cùng đạt cực đại, mã nguồn ưu tiên nhánh R rồi G. Khi `Δ=0`, Hue nhận giá trị quy ước bằng 0.

| Màu chuẩn | RGB chuẩn hóa | HSV |
|---|---|---|
| Đỏ | `(1,0,0)` | `(0°,1,1)` |
| Vàng | `(1,1,0)` | `(60°,1,1)` |
| Xanh lá | `(0,1,0)` | `(120°,1,1)` |
| Xanh dương | `(0,0,1)` | `(240°,1,1)` |
| Trắng | `(1,1,1)` | `(0°,0,1)` |
| Đen | `(0,0,0)` | `(0°,0,0)` |

### 3.5. HSV sang RGB

Hàm `hsv_to_rgb` chia vòng Hue thành sáu miền.

$$
u=H/60,\qquad i=\lfloor u\rfloor\bmod 6,\qquad f=u-\lfloor u\rfloor.
$$

Tính ba giá trị trung gian

$$
p=V(1-S),\qquad q=V(1-Sf),\qquad t=V\bigl(1-S(1-f)\bigr).
$$

| Miền `i` | R | G | B |
|---|---|---|---|
| 0 | V | t | p |
| 1 | q | V | p |
| 2 | p | V | t |
| 3 | p | q | V |
| 4 | t | p | V |
| 5 | V | p | q |

Các nhánh được chọn bằng `np.where`. Với `S=0`, kết quả là ảnh xám có `R=G=B=V`.

## 4. Thuật toán phân đoạn theo ngưỡng màu

### 4.1. Phân đoạn RGB

Hàm `segment_by_threshold` chia các ngưỡng RGB nhập từ giao diện cho 255. Với cận dưới `L` và cận trên `U`, mask tại pixel `(x,y)` là

$$
M_{\mathrm{RGB}}=
(L_R\le R\le U_R)
\land(L_G\le G\le U_G)
\land(L_B\le B\le U_B).
$$

Trong mã nguồn, mỗi khoảng được viết bằng hai phép so sánh, kết hợp bằng `&`.

Ví dụ ngưỡng đỏ mặc định chọn các pixel thỏa `150 ≤ R₈ ≤ 255`, `0 ≤ G₈ ≤ 120`, `0 ≤ B₈ ≤ 120`. Pixel `(200,30,40)` được chọn.

### 4.2. Phân đoạn HSV và Hue vòng

Ảnh RGB được chuyển sang HSV bằng `rgb_to_hsv`. Ngưỡng S/V nhập theo phần trăm được chia cho 100.

Với `L_H ≤ U_H`, điều kiện Hue là

$$
M_H=(H\ge L_H)\land(H\le U_H).
$$

Với `L_H > U_H`, khoảng đi qua điểm nối 0°/360°.

$$
M_H=(H\ge L_H)\lor(H\le U_H).
$$

Mask đầy đủ là

$$
M_{\mathrm{HSV}}=
M_H\land(L_S\le S\le U_S)\land(L_V\le V\le U_V).
$$

Ví dụ màu đỏ mặc định có `H ≥ 340°` hoặc `H ≤ 20°`, đồng thời `S ≥ 0.45` và `V ≥ 0.15`. Mã nguồn cũng xét Hue bằng 0 khi cận trên được nhập là 360.

### 4.3. Tạo ảnh kết quả

Hàm `apply_mask` nhân từng kênh RGB với mask mở rộng thành `(h,w,1)`.

$$
I_{\mathrm{out}}(x,y,c)=I_{\mathrm{in}}(x,y,c)\,M(x,y).
$$

Pixel được chọn giữ màu gốc. Pixel có mask bằng `False` nhận giá trị 0 và hiển thị màu đen.

### 4.4. Bộ ngưỡng mặc định

| Màu | RGB từ | RGB đến | HSV từ | HSV đến |
|---|---|---|---|---|
| Đỏ | `(150,0,0)` | `(255,120,120)` | `(340,45,15)` | `(20,100,100)` |
| Xanh lá | `(0,150,0)` | `(120,255,120)` | `(75,40,15)` | `(165,100,100)` |
| Xanh dương | `(0,0,120)` | `(120,150,255)` | `(190,40,15)` | `(260,100,100)` |
| Vàng | `(150,150,0)` | `(255,255,140)` | `(40,40,15)` | `(75,100,100)` |

Các bộ ngưỡng là điểm khởi đầu để điều chỉnh trên ảnh thực tế. Ánh sáng, nền và màu của đối tượng ảnh hưởng đến giá trị phù hợp.

## 5. Thống kê và histogram

### 5.1. Thống kê kênh

Với `N` giá trị kênh `x₁,…,xₙ`, hàm `channel_stats` trả về giá trị nhỏ nhất, lớn nhất, trung bình và độ lệch chuẩn tổng thể.

$$
x_{\min}=\min_i x_i,\qquad x_{\max}=\max_i x_i,
$$

$$
\mu=\frac{1}{N}\sum_{i=1}^{N}x_i,\qquad
\sigma=\sqrt{\frac{1}{N}\sum_{i=1}^{N}(x_i-\mu)^2}.
$$

Mã nguồn sử dụng các phép rút gọn NumPy được phép gồm `np.min`, `np.max`, `np.mean`, `np.std`. Kênh H có đơn vị độ. Các kênh còn lại dùng thang chuẩn hóa `[0,1]`.

### 5.2. Histogram tự chia bin

Hàm `channel_histogram` mặc định sử dụng `B=256` bin trên khoảng `[a,b]`.

Mỗi giá trị `x` được gán vào bin

$$
j=\operatorname{clip}\left(
\left\lfloor\frac{x-a}{b-a}B\right\rfloor,\ 0,\ B-1
\right).
$$

Tâm bin thứ `j` là

$$
c_j=a+\left(j+\frac12\right)\frac{b-a}{B}.
$$

`np.bincount` đếm số pixel trong từng bin. Giá trị tại biên trên được đưa vào bin cuối. Tổng số đếm của các bin bằng `N`. Với Hue, khoảng histogram là `[0,360]`. Với các kênh còn lại, khoảng là `[0,1]`.

## 6. Công thức đánh giá phân đoạn

### 6.1. Số pixel và tỷ lệ diện tích

$$
n_M=\sum_{x,y}M(x,y),\qquad
A_M=100\,\frac{n_M}{N}.
$$

Mask Boolean được cộng như các giá trị 0 và 1.

### 6.2. IoU và Dice giữa RGB và HSV

Gọi `A` là vùng mask RGB và `B` là vùng mask HSV.

$$
\operatorname{IoU}(A,B)=\frac{|A\cap B|}{|A\cup B|},
$$

$$
\operatorname{Dice}(A,B)=\frac{2|A\cap B|}{|A|+|B|}.
$$

Mã nguồn tính giao bằng `&`, hợp bằng `|`, rồi dùng `np.sum`. Khi cả hai mask rỗng, app quy ước IoU và Dice cùng bằng 1.

Ví dụ `|A|=6`, `|B|=8`, `|A∩B|=4` cho `|A∪B|=10`, IoU bằng `0.4` và Dice xấp xỉ `0.5714`.

Các cột **IoU RGB–HSV** và **Dice RGB–HSV** biểu diễn mức đồng thuận giữa hai cách phân đoạn. Độ chính xác theo vùng mục tiêu được đánh giá bằng các cột GT khi có mask chuẩn.

### 6.3. Đánh giá theo ground truth

Gọi `P` là mask dự đoán và `G` là mask chuẩn.

$$
TP=|P\cap G|,\qquad FP=|P\setminus G|,\qquad FN=|G\setminus P|.
$$

$$
\operatorname{Precision}=\frac{TP}{TP+FP},\qquad
\operatorname{Recall}=\frac{TP}{TP+FN},\qquad
\operatorname{IoU}_{GT}=\frac{TP}{TP+FP+FN}.
$$

Precision thể hiện tỷ lệ pixel đúng trong vùng dự đoán. Recall thể hiện tỷ lệ vùng mục tiêu được phát hiện.

Quy ước biên trong `_measure` được áp dụng như sau.

| Tình huống | Precision | Recall | IoU GT |
|---|---|---|---|
| Dự đoán và GT đều rỗng | 1 | 1 | 1 |
| Dự đoán rỗng, GT có vùng mục tiêu | 0 | 0 | 0 |
| Dự đoán có vùng, GT rỗng | 0 | 1 | 0 |

Ví dụ `TP=5`, `FP=1`, `FN=2` cho Precision xấp xỉ `0.8333`, Recall xấp xỉ `0.7143` và IoU GT bằng `0.625`.

## 7. Mô phỏng thay đổi ánh sáng

Tab **Ánh sáng** tạo bốn biến thể từ cùng ảnh RGB.

Với hệ số `α ∈ {0.4,1.0,1.6}`, ảnh biến đổi là

$$
I_\alpha=\operatorname{clip}(\alpha I,0,1).
$$

Biến thể bóng đổ giữ nguyên nửa trên và nhân nửa dưới với 0.4. Hàng bắt đầu bóng đổ là `h // 2` theo chỉ số mảng.

Mỗi biến thể được phân đoạn bằng cùng bộ ngưỡng đã áp dụng cho ảnh hiện tại. Nếu có mask chuẩn, mã nguồn dùng cùng mask đó vì phép biến đổi giữ nguyên vị trí các pixel.

Ví dụ đã chạy với ảnh mẫu 420 × 160 và ngưỡng đỏ mặc định cho kết quả sau.

| Điều kiện | RGB pixel | HSV pixel |
|---|---|---|
| Ảnh gốc | 7.020 | 9.300 |
| Độ sáng ×0.4 | 0 | 8.100 |
| Độ sáng ×1.6 | 8.160 | 9.600 |
| Bóng nửa dưới ×0.4 | 4.800 | 8.100 |

Khi nhân độ sáng với 0.4, giá trị R của đỏ thuần chỉ đạt 102 trên thang 255, thấp hơn cận R mặc định bằng 150. Mask RGB vì vậy rỗng ở ví dụ này. HSV vẫn chọn được các pixel có Hue, S và V nằm trong khoảng đã đặt.

Hue thường giữ nguyên khi các kênh cùng nhân với một hệ số dương và chưa bị cắt ngưỡng. Phép `clip`, vùng tối và ngưỡng S/V vẫn có thể làm thay đổi kết quả HSV. Khi `S=0`, app đặt Hue bằng 0 theo quy ước. Vì vậy cần kết hợp cả S và V khi chọn màu.

## 8. Luồng chạy và cơ chế giao diện

### 8.1. Luồng khởi động

```text
Mo_ung_dung.bat
    ↓
python app.py
    ↓
main() → verify_constraints()
    ↓
Tạo Tk → tạo ColorApp
    ↓
Sinh ảnh mẫu → điền ngưỡng đỏ → phân đoạn
    ↓
root.mainloop() tiếp nhận thao tác
```

`verify_constraints()` quét mã nguồn `color_segmentation.py` bằng AST. Các kiểm thử trong `tests/test_desktop_app.py` còn kiểm tra những thuộc tính xử lý ảnh bị cấm trong `app.py` và `app_services.py`.

### 8.2. Luồng chọn ảnh và áp dụng ngưỡng

```mermaid
flowchart TD
    A["Chọn ảnh hoặc bấm Áp dụng ngưỡng"] --> B["Đọc các ô ngưỡng"]
    B --> C{"Dữ liệu nhập là số?"}
    C -->|Sai| E["Hiển thị thông báo lỗi"]
    C -->|Đúng| D["Bắt đầu tác vụ nền"]
    D --> F["Đọc ảnh nếu là đường dẫn"]
    F --> G["Kiểm tra ảnh và mask chuẩn"]
    G --> H["Phân đoạn RGB và HSV"]
    H --> I["Tính pixel, diện tích, IoU, Dice và GT"]
    I --> J["Đưa kết quả vào queue"]
    J --> K["Luồng Tk nhận kết quả bằng after"]
    K --> L["Cập nhật trạng thái, ảnh và bảng"]
    D -->|Tác vụ gặp lỗi| E
```

`_run` đánh dấu app đang bận, khóa các nút và ô nhập đã đăng ký, chạy thanh tiến trình và khởi tạo một luồng nền. Luồng nền thực hiện tính toán, rồi gửi dữ liệu hoặc lỗi vào `queue.Queue`.

`_poll` được lên lịch khoảng 60 ms một lần bằng `root.after`. Nó đọc queue và cập nhật widget trên luồng Tk. Thời gian thực tế còn phụ thuộc vòng lặp sự kiện và thời gian vẽ.

Khi xử lý thành công, app lưu `applied_thresholds` và `applied_target` cùng kết quả. Callback theo dõi ô nhập so sánh chúng với trạng thái hiện tại để báo cần áp dụng. Sau khi nạp JSON, trạng thái chờ áp dụng được đặt rõ ràng. Nếu nhập liệu hoặc tác vụ thất bại, kết quả thành công trước đó tiếp tục được hiển thị.

### 8.3. Luồng phân tích kênh và ánh sáng

- Tab **Kênh màu** tính dữ liệu theo mô hình được chọn, lưu vào `channel_cache`, sau đó vẽ ảnh kênh, histogram và bảng thống kê.
- Khi mở lại mô hình đã phân tích cho lần xử lý hiện tại, app dùng dữ liệu trong cache.
- Tab **Ánh sáng** tạo bốn biến thể và tính kết quả khi cần. Danh sách `lighting_rows` giữ chỉ số của lần chạy đó.
- Khi xử lý lại ảnh thành công, app xóa cache kênh và kết quả ánh sáng để tính lại theo trạng thái mới.
- Bản xem trước dùng bước lấy mẫu `ceil(max(h,w)/1200)`, tối thiểu bằng 1. Số liệu thống kê và phân đoạn được tính trên ảnh đầy đủ.

### 8.4. Luồng so sánh tập ảnh

1. Người dùng chọn thư mục GT tùy chọn và nhiều đường dẫn ảnh.
2. App kiểm tra ngưỡng và ghép ảnh với GT theo tên gốc. Các ảnh cùng tên gốc từ nhiều thư mục được đánh dấu ghép nhập nhằng.
3. Bảng hiển thị danh sách ghép trước khi chạy. Luồng nền đọc và xử lý từng ảnh, gửi tên ảnh và tiến độ về queue.
4. Với GT hợp lệ, app tính Precision, Recall và IoU GT. Nếu GT thiếu hoặc lỗi, ảnh vẫn có các chỉ số phân đoạn RGB/HSV và thông báo tương ứng.
5. Giao diện cập nhật từng hàng ngay khi có kết quả. Sau khi hoàn thành hoặc hủy, app tổng hợp trung bình và số ảnh hợp lệ cho mỗi chỉ số.
6. Nút hủy đặt `threading.Event`. Tác vụ kiểm tra cờ trước ảnh kế tiếp và giữ những hàng đã hoàn thành.

Tập ảnh có bộ ngưỡng riêng được lưu cùng lần chạy. Để tính lại với ngưỡng hoặc thư mục GT mới, chọn lại tập ảnh. Mỗi hàng có đường dẫn nguồn, GT, trạng thái và ID xuất riêng. Chế độ dòng lệnh trong module lõi cũng có tham số `--ground-truth-folder`.

Với chỉ số `q`, gọi `Vq` là tập ảnh đã xử lý thành công và có giá trị hợp lệ của chỉ số đó.

$$
n_q=|V_q|,\qquad \overline{q}=\frac{1}{n_q}\sum_{i\in V_q}q_i.
$$

Ví dụ hai ảnh có IoU GT bằng 0.6 và 0.9 cho trung bình 0.75 và số ảnh bằng 2. Ảnh thiếu GT được bỏ khỏi mẫu số IoU GT. Khi tập hợp rỗng, chỉ số đó được bỏ khỏi bảng tổng hợp.

```mermaid
flowchart TD
    A["Chọn tập ảnh và thư mục GT"] --> B["Ghép tên và kiểm tra ngưỡng"]
    B --> C{"Có cờ hủy?"}
    C -->|Có| D["Giữ kết quả đã hoàn thành"]
    C -->|Chưa| E["Đọc ảnh và kiểm tra GT"]
    E --> F["Tính mask và chỉ số"]
    F --> G["Gửi hàng kết quả và tiến độ"]
    G --> H{"Còn ảnh?"}
    H -->|Có| C
    H -->|Hết| I["Tổng hợp theo chỉ số"]
    D --> I
```

### 8.5. Luồng xuất kết quả

Nút **Lưu kết quả…** xuất trạng thái đã tính thành công. Khi có ngưỡng chờ áp dụng, nút **Áp dụng và lưu…** xử lý ảnh thành công rồi mới bắt đầu xuất.

App tạo snapshot của ảnh trong bộ nhớ, GT, kết quả và ngưỡng đã áp dụng. Tiến trình spawn nhận snapshot và dựng các Figure Agg riêng để xuất. Queue chuyển tiến độ về Tk. Các Figure đang gắn vào canvas được quản lý trên luồng giao diện.

Ảnh tập dữ liệu được đọc lại theo đường dẫn khi xuất để tiết kiệm bộ nhớ. SHA-256 được kiểm tra khi đọc và khi xuất để phát hiện nguồn đã thay đổi. Nếu nguồn đã đổi, chạy lại tập ảnh trước khi xuất.

`manifest.json` ghi trạng thái `in_progress`, `complete`, `failed` hoặc `cancelled`. Trường hợp lỗi có đường dẫn thư mục xuất dở và nội dung lỗi. Mở thư mục đó để kiểm tra những file đã được ghi.

| File | Nội dung và điều kiện tạo |
|---|---|
| `so_sanh.png` | Lưới ảnh gốc, kết quả RGB/HSV và mask |
| `anh_goc.png`, `mask_chuan.png` | Ảnh nguồn trong bộ nhớ và GT nếu có, khi chọn xuất ảnh hiện tại |
| `mask_RGB.png`, `mask_HSV.png` | Mask đúng kích thước ảnh đầu vào |
| `ket_qua_RGB.png`, `ket_qua_HSV.png` | Ảnh phân đoạn giữ màu gốc, nền đen |
| `chi_so.csv` | Chỉ số ảnh hiện tại, có thêm cột GT khi được cung cấp |
| `nguong.json` | Tên ảnh, màu mục tiêu, ngưỡng và dữ liệu lần chạy tập ảnh được chọn xuất |
| `manifest.json` | Trạng thái, thời gian UTC, đường dẫn nguồn, kích thước, hash dữ liệu, đơn vị, quy ước chỉ số và danh sách file |
| `channels/<mô hình>_channels.png` | Ảnh từng kênh và colorbar cho RGB, CMY, CMYK, HSV |
| `channels/<mô hình>_histograms.png` | Histogram của từng kênh |
| `channels/<mô hình>_statistics.csv` | Min, max, mean, std và thang đo |
| `channels/<mô hình>_histograms.csv` | Tâm bin và số pixel từng bin |
| `anh_sang.png`, `anh_sang.csv` | Hình và chỉ số bốn điều kiện sáng khi chọn phạm vi ánh sáng |
| `tap_anh.csv`, `ghep_gt.csv`, `tong_hop.csv` | Chỉ số từng ảnh, danh sách ghép và trạng thái, trung bình cùng số mẫu |
| `dataset/<ID_ảnh>/` | Ảnh gốc, GT hợp lệ, mask, ảnh phân đoạn và chỉ số của từng ảnh thành công |

CSV dùng UTF-8 có BOM để hỗ trợ tiếng Việt khi mở bằng Excel.

```mermaid
flowchart TD
    A["Bấm Lưu hoặc Áp dụng và lưu"] --> B["Chọn phạm vi và thư mục"]
    B --> C{"Ngưỡng cần áp dụng?"}
    C -->|Có| D["Xử lý ảnh thành công"]
    C -->|Đã áp dụng| E["Tạo snapshot"]
    D --> E
    E --> F["Tiến trình spawn xuất báo cáo"]
    F --> G["Queue cập nhật tiến độ"]
    F --> H["Ghi manifest và file đầu ra"]
    H --> I["Mở thư mục kết quả"]
```

### 8.6. Cấu hình và đóng ứng dụng

Preset JSON phiên bản 1 chứa `schema_version`, `name`, `target`, `units`, `thresholds`. App kiểm tra đủ trường, kiểu dữ liệu, phiên bản, đơn vị và ngưỡng trước khi thay các ô nhập. Tệp cấu hình được ghi qua file tạm cùng thư mục rồi thay thế nguyên tử.

Khi đóng cửa sổ, app đặt cờ hủy, ngừng callback `after` và hủy widget. Luồng tập ảnh dừng ở ranh giới ảnh tiếp theo. Tiến trình xuất đang chạy nhận cờ hủy. Nếu tiến trình chính kết thúc ngay, báo cáo xuất dở có thể còn trạng thái `in_progress`, cần kiểm tra `manifest.json`.

### 8.7. Ánh xạ hàm và thuật toán

| Chức năng | Hàm | File |
|---|---|---|
| Chuẩn hóa ảnh, lượng tử hóa | `load_image`, `to_uint8` | `color_segmentation.py` |
| Chuyển đổi mô hình màu | `rgb_to_cmy`, `cmy_to_rgb`, `cmy_to_cmyk`, `cmyk_to_rgb`, `rgb_to_hsv`, `hsv_to_rgb` | `color_segmentation.py` |
| Thống kê và histogram | `channel_stats`, `channel_histogram` | `color_segmentation.py` |
| Phân đoạn và đánh giá | `segment_by_threshold`, `apply_mask`, `compute_iou`, `compute_dice`, `_measure` | `color_segmentation.py` |
| Cấu hình | `validate_thresholds`, `save_preset`, `load_preset` | `app_services.py` |
| Ghép và đánh giá tập ảnh | `pair_dataset`, `process_dataset`, `summarize_dataset` | `app_services.py` |
| Báo cáo | `make_snapshot`, `export_report`, `export_worker`, `save_exact_image` | `app_services.py` |
| Điều phối giao diện | `_run`, `_poll`, `_receive`, `_process`, `_start_export` | `app.py` |

## 9. Kiểm tra tính đúng và xử lý lỗi

### Kiểm tra chuyển đổi khứ hồi

`sanity_check` kiểm tra các chuỗi sau trên màu chuẩn và ảnh ngẫu nhiên.

```text
RGB → CMY → RGB
RGB → CMY → CMYK → RGB
RGB → HSV → RGB
```

Mỗi giá trị đầu ra được so sánh với đầu vào bằng sai số tuyệt đối cho phép `10⁻⁵`, với `rtol=0`. Hàm cũng đối chiếu Hue của các màu chuẩn.

Có thể chạy riêng phép kiểm tra và bộ quét ràng buộc bằng lệnh sau.

```powershell
python -X utf8 -c "import color_segmentation as c; c.verify_constraints(); c.sanity_check()"
```

### Các lỗi thường gặp

| Hiện tượng | Cách xử lý |
|---|---|
| Nhập chữ hoặc bỏ trống ô ngưỡng | Nhập lại giá trị số rồi áp dụng |
| Cận dưới lớn hơn cận trên ở R/G/B/S/V | Đổi lại hai cận theo thứ tự tăng |
| Ngưỡng vượt miền | Dùng RGB 0–255, H 0–360 và S/V 0–100 |
| GT sai kích thước hoặc chứa màu xám trung gian | Chuẩn bị mask 0/255 cùng chiều cao và chiều rộng ảnh |
| Ảnh 16-bit bị từ chối | Chuẩn bị bản 8-bit theo quy ước của đồ án |
| Mask rỗng | Kiểm tra lại màu mục tiêu, ngưỡng và độ sáng đối tượng |
| Nút phía dưới nằm ngoài vùng xem | Dùng thanh cuộn bên trái |
| Thiếu NumPy, Matplotlib hoặc Pillow | Chạy lệnh cài thư viện ở phần đầu tài liệu |

## 10. Gợi ý trình bày khi bảo vệ

1. Giới thiệu bài toán và quy ước ảnh RGB float32.
2. Mở ảnh mẫu, chọn đỏ và giải thích khoảng Hue vòng.
3. Chỉ vào mask RGB/HSV, giải thích số pixel và độ trùng IoU/Dice.
4. Mở RGB, CMY, CMYK, HSV trong tab kênh màu, trình bày công thức và histogram.
5. Chuyển sang ánh sáng, dùng số pixel của từng điều kiện để giải thích tác động của ngưỡng.
6. Nạp ảnh thực tế và mask chuẩn, diễn giải Precision, Recall, IoU GT.
7. Chạy tập ảnh, lưu kết quả và mở bảng CSV để đối chiếu.

Các công thức chuyển đổi có độ phức tạp tuyến tính theo số pixel. Phân ngưỡng và tính chỉ số cũng có độ phức tạp `O(N)`. Histogram với `B` bin có độ phức tạp `O(N+B)`. Bộ nhớ tăng theo kích thước các mảng ảnh, mask và mô hình màu đang lưu trong cache.
