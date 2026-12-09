"""Phân tích màu và phân đoạn thủ công bằng NumPy.

Ảnh RGB/CMY/CMYK dùng float32 trong [0, 1]. HSV dùng H trong [0, 360),
S/V trong [0, 1]. Chỉ đọc ảnh bằng Pillow, chỉ vẽ/lưu hình bằng Matplotlib.
"""

import argparse
import ast
import glob
import os
import sys

import numpy as np
import matplotlib

HEADLESS = (
    "--no-show" in sys.argv
    or os.environ.get("COLOR_SEGMENTATION_HEADLESS") == "1"
    or (sys.platform != "win32" and sys.platform != "darwin"
        and not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"))
)
if HEADLESS:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUTPUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
TARGET_COLORS = {
    "red": {"RGB": ((150, 0, 0), (255, 120, 120)),
            "HSV": ((340, 45, 15), (20, 100, 100))},
    "green": {"RGB": ((0, 150, 0), (120, 255, 120)),
              "HSV": ((75, 40, 15), (165, 100, 100))},
    "blue": {"RGB": ((0, 0, 120), (120, 150, 255)),
             "HSV": ((190, 40, 15), (260, 100, 100))},
    "yellow": {"RGB": ((150, 150, 0), (255, 255, 140)),
               "HSV": ((40, 40, 15), (75, 100, 100))},
}
CHANNELS = {"RGB": ("R", "G", "B"), "CMY": ("C", "M", "Y"),
            "CMYK": ("C", "M", "Y", "K"), "HSV": ("H", "S", "V")}
ImageSource = str | np.ndarray


# 1. I/O và tiện ích
def _validate(image: np.ndarray, space: str = "RGB") -> np.ndarray:
    """Kiểm tra ảnh không rỗng, đúng shape/miền, rồi trả về float32."""
    if space not in CHANNELS:
        raise ValueError(f"Không hỗ trợ không gian màu {space!r}.")
    if not isinstance(image, np.ndarray):
        raise TypeError("Ảnh phải là mảng NumPy.")
    if (image.ndim != 3 or image.shape[2] != len(CHANNELS[space])
            or image.shape[0] == 0 or image.shape[1] == 0):
        raise ValueError(f"Ảnh {space} phải có shape (H, W, {len(CHANNELS[space])}).")
    if image.dtype.kind not in "uif":
        raise TypeError("Ảnh phải chứa số thực hoặc số nguyên.")
    # So sánh miền cũng loại NaN/Inf. Kiểm tra trước khi ép kiểu để tránh tràn.
    valid = (image >= 0) & (image <= 1)
    if space == "HSV":
        valid[..., 0] = (image[..., 0] >= 0) & (image[..., 0] < 360)
    if not bool(np.min(valid)):
        raise ValueError(f"Giá trị {space} ngoài miền hoặc chứa NaN/Inf.")
    result = image.astype(np.float32)
    if space == "HSV":
        result[..., 0] = np.mod(result[..., 0], 360)
    return result


def load_image(path: str) -> np.ndarray:
    """Đọc ảnh 8-bit, trả RGB float32 (H,W,3) trong [0,1].

    Pillow đọc được đường dẫn Unicode và cung cấp đúng thứ tự RGB.
    Tự nhân kênh xám, bỏ alpha và tra bảng màu bằng NumPy, không gọi convert.
    Duy nhất hàm này được import Pillow, gọi Image.open và np.asarray.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Không tìm thấy ảnh: {path}")
    from PIL import Image
    try:
        with Image.open(path) as opened:
            mode = opened.mode
            raw = np.asarray(opened)
            if mode == "1":
                raw = raw.astype(np.uint8) * 255
            if raw.dtype != np.uint8:
                raise ValueError("Cần ảnh 8-bit để chuẩn hóa theo đúng quy ước chia 255.")
            if mode == "P":
                palette = opened.palette
                if palette is None or palette.mode not in ("RGB", "RGBA"):
                    raise ValueError("Ảnh chỉ số cần bảng màu RGB hoặc RGBA.")
                stride = len(palette.mode)
                data = palette.palette
                if len(data) == 0 or len(data) % stride != 0:
                    raise ValueError("Bảng màu không hợp lệ.")
                table = np.zeros((len(data) // stride, 3), dtype=np.float32)
                for channel in range(3):  # Chỉ lặp ba kênh của bảng màu.
                    table[:, channel] = list(data[channel::stride])
                if int(np.max(raw)) >= table.shape[0]:
                    raise ValueError("Chỉ số pixel vượt ngoài bảng màu.")
                raw = table[raw]
            elif mode == "CMYK":
                return cmyk_to_rgb(raw.astype(np.float32) / 255.0)
            elif mode in ("1", "L", "LA"):
                gray = raw[..., 0] if mode == "LA" else raw
                raw = np.stack((gray, gray, gray), axis=-1)
            elif mode in ("RGB", "RGBA"):
                raw = raw[..., :3]
            else:
                raise ValueError(f"Chế độ ảnh không được hỗ trợ: {mode}")
    except OSError as error:
        raise ValueError(f"Không đọc được ảnh: {path}") from error
    return _validate(raw.astype(np.float32) / 255.0)


def to_uint8(image: np.ndarray) -> np.ndarray:
    """Đổi ảnh chuẩn hóa thành uint8 để hiển thị, q=floor(255*clip(x)+0.5)."""
    image = _validate(image)
    return np.floor(np.clip(image, 0, 1) * 255.0 + 0.5).astype(np.uint8)


def _source(source: ImageSource) -> np.ndarray:
    """Nhận đường dẫn ảnh hoặc mảng RGB chuẩn hóa cho demo trong bộ nhớ."""
    return load_image(source) if isinstance(source, str) else _validate(source)


def _stem(source: ImageSource) -> str:
    """Tên gọn để lưu hình, hỗ trợ cả đường dẫn Windows và ảnh tổng hợp."""
    return os.path.splitext(os.path.basename(source))[0] if isinstance(source, str) else "demo"


def synthetic_image() -> np.ndarray:
    """Tạo bảy khối màu cùng gradient sáng bằng broadcasting, không lặp pixel."""
    image = np.zeros((160, 420, 3), dtype=np.float32)
    ramp = np.zeros((80, 1, 1), dtype=np.float32)
    ramp[:, 0, 0] = range(80)
    ramp = 0.1 + 0.9 * ramp / 79.0
    colors = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1),
              (0, 0, 0), (0.5, 0.5, 0.5), (1, 1, 0))
    for index, color in enumerate(colors):  # Lặp bảy khối, không lặp pixel.
        image[:, index * 60:(index + 1) * 60] = color
    image[80:] = image[80:] * ramp
    return image


def _grid(titles: list[str], rows: int, cols: int,
          histogram: bool = False) -> tuple:
    """Tạo lưới bằng subplots, truyền nhãn qua subplot_kw để chỉ dùng API vẽ."""
    figure, axes = None, []
    for index, title in enumerate(titles):
        row, col = divmod(index, cols)
        geometry = {"left": (col + 0.16) / cols, "right": (col + 0.94) / cols,
                    "bottom": 1 - (row + 0.80) / rows, "top": 1 - (row + 0.16) / rows}
        labels = {"title": title}
        if histogram:
            labels.update({"xlabel": "Giá trị kênh", "ylabel": "Số pixel"})
        else:
            labels.update({"xticks": [], "yticks": []})
        if figure is None:
            figure, axis = plt.subplots(
                num=f"Phân tích màu {rows}x{cols}", clear=True, figsize=(4.2 * cols, 3.5 * rows),
                subplot_kw=labels, gridspec_kw=geometry,
            )
        else:
            axis = figure.subplots(subplot_kw=labels, gridspec_kw=geometry)
        axes.append(axis)
    return figure, axes


def _save_show(filename: str) -> None:
    """Luôn lưu hình trước khi hiển thị, chạy Agg khi không có màn hình."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    path = os.path.join(OUTPUT_DIR, filename)
    plt.savefig(path, dpi=120)
    print(f"Đã lưu {path}")
    if not HEADLESS:
        plt.show()


# 2. Chuyển đổi màu bằng công thức thủ công
def rgb_to_cmy(img_rgb: np.ndarray) -> np.ndarray:
    """RGB (H,W,3) [0,1] -> CMY float32, (C,M,Y)=(1-R,1-G,1-B)."""
    return 1.0 - _validate(img_rgb)  # Màu bù của từng kênh RGB.


def cmy_to_rgb(img_cmy: np.ndarray) -> np.ndarray:
    """CMY (H,W,3) [0,1] -> RGB float32, (R,G,B)=(1-C,1-M,1-Y)."""
    return 1.0 - _validate(img_cmy, "CMY")


def cmy_to_cmyk(img_cmy: np.ndarray) -> np.ndarray:
    """CMY (H,W,3) -> CMYK (H,W,4) float32 trong [0,1].

    K=min(C,M,Y), C'=(C-K)/(1-K), tương tự M',Y'. K=1 cho C'=M'=Y'=0.
    """
    cmy = _validate(img_cmy, "CMY")
    black = np.min(cmy, axis=-1)
    denominator = np.where(black < 1, 1.0 - black, 1.0)
    # Thay mẫu bằng 1 trước phép chia vì np.where đánh giá cả hai nhánh.
    chroma = np.where((black < 1)[..., None],
                      (cmy - black[..., None]) / denominator[..., None], 0.0)
    return np.stack((chroma[..., 0], chroma[..., 1], chroma[..., 2], black), axis=-1)


def cmyk_to_rgb(img_cmyk: np.ndarray) -> np.ndarray:
    """CMYK (H,W,4) [0,1] -> RGB float32, R=(1-C')(1-K), tương tự G,B."""
    cmyk = _validate(img_cmyk, "CMYK")
    return (1.0 - cmyk[..., :3]) * (1.0 - cmyk[..., 3, None])


def rgb_to_hsv(img_rgb: np.ndarray) -> np.ndarray:
    """RGB (H,W,3) [0,1] -> HSV float32, H [0,360), S/V [0,1].

    V=max, delta=max-min, S=delta/max. Hue tùy kênh cực đại R/G/B lần lượt
    bằng 60*((G-B)/delta mod 6), 60*((B-R)/delta+2), 60*((R-G)/delta+4).
    delta=0 cho H=0, max=0 cho S=0.
    """
    rgb = _validate(img_rgb)
    red, green, blue = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    maximum, minimum = np.max(rgb, axis=-1), np.min(rgb, axis=-1)
    delta = maximum - minimum
    safe_delta = np.where(delta > 0, delta, 1.0)
    saturation = delta / np.where(maximum > 0, maximum, 1.0)
    h_red = np.mod((green - blue) / safe_delta, 6.0)
    h_green = (blue - red) / safe_delta + 2.0
    h_blue = (red - green) / safe_delta + 4.0
    # Ưu tiên R rồi G khi các kênh đồng hạng cực đại.
    hue = np.where(maximum == red, h_red, np.where(maximum == green, h_green, h_blue))
    hue = np.where(delta > 0, np.mod(hue * 60.0, 360.0), 0.0)
    return np.stack((hue, saturation, maximum), axis=-1).astype(np.float32)


def hsv_to_rgb(img_hsv: np.ndarray) -> np.ndarray:
    """HSV (H,W,3) H [0,360), S/V [0,1] -> RGB float32 [0,1].

    i=floor(H/60) mod 6, f=H/60-floor(H/60).
    p=V(1-S), q=V(1-S*f), t=V(1-S*(1-f)), chọn bộ RGB theo sáu sextant.
    """
    hsv = _validate(img_hsv, "HSV")
    hue, saturation, value = hsv[..., 0] / 60.0, hsv[..., 1], hsv[..., 2]
    sector = np.mod(np.floor(hue), 6)
    fraction = hue - np.floor(hue)
    p = value * (1.0 - saturation)
    q = value * (1.0 - saturation * fraction)
    t = value * (1.0 - saturation * (1.0 - fraction))
    red = np.where((sector == 0) | (sector == 5), value,
                   np.where(sector == 1, q, np.where(sector == 4, t, p)))
    green = np.where((sector == 1) | (sector == 2), value,
                     np.where(sector == 0, t, np.where(sector == 3, q, p)))
    blue = np.where((sector == 3) | (sector == 4), value,
                    np.where(sector == 2, t, np.where(sector == 5, q, p)))
    return np.stack((red, green, blue), axis=-1).astype(np.float32)


def sanity_check() -> None:
    """Kiểm tra màu chuẩn và ảnh ngẫu nhiên, round-trip với atol=1e-5."""
    standards = np.zeros((1, 7, 3), dtype=np.float32)
    standards[0] = ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1),
                    (0, 0, 0), (0.5, 0.5, 0.5), (1, 1, 0))
    np.random.seed(42)
    samples = (standards, np.random.random((32, 40, 3)).astype(np.float32))
    for image in samples:
        results = {"CMY": cmy_to_rgb(rgb_to_cmy(image)),
                   "CMYK": cmyk_to_rgb(cmy_to_cmyk(rgb_to_cmy(image))),
                   "HSV": hsv_to_rgb(rgb_to_hsv(image))}
        for space, result in results.items():
            assert np.allclose(image, result, atol=1e-5, rtol=0), space
            error = result - image
            print(f"Round-trip {space:<4} sai số max = {np.max(np.maximum(error, -error)):.3e}")
    expected = np.zeros((7,), dtype=np.float32)
    expected[:] = (0, 120, 240, 0, 0, 0, 60)
    assert np.allclose(rgb_to_hsv(standards)[0, :, 0], expected, atol=1e-5, rtol=0)
    print("PASS: màu chuẩn, Hue chuẩn và ba phép round-trip.")


# 3. Hiển thị và phân tích kênh
def channel_stats(channel: np.ndarray) -> dict:
    """Trả min/max/mean/std (độ lệch chuẩn tổng thể) của một kênh số hữu hạn."""
    if not isinstance(channel, np.ndarray) or channel.ndim != 2 or channel.size == 0:
        raise ValueError("Kênh phải là mảng 2D không rỗng.")
    if not bool(np.min((channel > -float("inf")) & (channel < float("inf")))):
        raise ValueError("Kênh chứa NaN/Inf.")
    values = channel.astype(np.float32)
    return {"min": float(np.min(values)), "max": float(np.max(values)),
            "mean": float(np.mean(values)), "std": float(np.std(values))}


def channel_histogram(channel: np.ndarray, bins: int = 256,
                      value_range: tuple = (0.0, 1.0)) -> tuple:
    """Trả (tâm bin, số pixel), chỉ dùng floor/clip/bincount để đếm.

    Bin cuối chứa cả biên trên. Hue nên dùng value_range=(0,360).
    """
    channel_stats(channel)
    low, high = value_range
    if not isinstance(bins, int) or bins <= 0 or not low < high:
        raise ValueError("Cần bins nguyên dương và low < high.")
    if not bool(np.min((channel >= low) & (channel <= high))):
        raise ValueError("Kênh ngoài miền histogram.")
    indices = np.floor((channel.astype(np.float32) - low) * bins / (high - low))
    indices = np.clip(indices, 0, bins - 1).astype(np.int64)
    counts = np.bincount(indices.ravel(), minlength=bins)
    centers = [(index + 0.5) * (high - low) / bins + low for index in range(bins)]
    return centers, counts


def display_channels(image: np.ndarray, title: str, space: str) -> None:
    """Nhận ảnh đã ở space, vẽ RGB tái dựng và từng kênh xám có thang màu."""
    image = _validate(image, space)
    inverse = {"RGB": lambda x: x, "CMY": cmy_to_rgb,
               "CMYK": cmyk_to_rgb, "HSV": hsv_to_rgb}
    names = CHANNELS[space]
    figure, axes = _grid([f"{title}\nẢnh RGB"] + list(names), 1, len(names) + 1)
    axes[0].imshow(to_uint8(inverse[space](image)))
    for index, name in enumerate(names):
        high = 360.0 if space == "HSV" and index == 0 else 1.0
        artist = axes[index + 1].imshow(image[..., index], cmap="gray", vmin=0, vmax=high)
        figure.colorbar(artist, ax=axes[index + 1], label=f"{name}: 0–{high:g}")
    _save_show(f"{title}_{space}_channels.png")


def analyze_channels(image: np.ndarray, space: str, title: str = "image") -> None:
    """In thống kê và vẽ histogram từng kênh của ảnh đã ở không gian space."""
    image = _validate(image, space)
    names = CHANNELS[space]
    _, axes = _grid([f"{space} — {name}" for name in names], 1, len(names), True)
    print(f"\n{title} — {space}\n{'Kênh':<8}{'Min':>12}{'Max':>12}{'Mean':>12}{'Std':>12}")
    for index, name in enumerate(names):
        stats = channel_stats(image[..., index])
        print(f"{name:<8}" + "".join(f"{stats[key]:>12.4f}" for key in ("min", "max", "mean", "std")))
        high = 360.0 if space == "HSV" and index == 0 else 1.0
        centers, counts = channel_histogram(image[..., index], value_range=(0, high))
        axes[index].bar(centers, counts, width=high / 256.0, color="gray")
    if space == "HSV":
        print("Mean/std của H là thống kê tuyến tính, cần xem histogram khi màu đi qua 0°/360°.")
    _save_show(f"{title}_{space}_histogram.png")


# 4. Phân đoạn theo ngưỡng
def _validate_mask(mask: np.ndarray, shape: tuple) -> None:
    """Mask phải là bool 2D, cùng kích thước không gian với ảnh hoặc mask kia."""
    if (not isinstance(mask, np.ndarray) or mask.dtype != np.bool_
            or mask.ndim != 2 or mask.shape != shape or mask.size == 0):
        raise ValueError("Mask phải là bool 2D không rỗng và có kích thước phù hợp.")


def apply_mask(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Trả RGB float32, giữ pixel mask=True và đặt nền bằng 0 nhờ np.where."""
    image = _validate(image)
    _validate_mask(mask, image.shape[:2])
    return np.where(mask[..., None], image, 0.0).astype(np.float32)


def segment_by_threshold(image: np.ndarray, lower_bound: tuple, upper_bound: tuple,
                         color_space: str = "RGB") -> tuple:
    """Trả (ảnh RGB nền đen float32, mask bool) từ ảnh RGB [0,1].

    Ngưỡng RGB dùng 0–255 và được chia 255. Ngưỡng HSV dùng H 0–360 độ,
    S/V 0–100% và S/V được chia 100. lower_H > upper_H tạo khoảng Hue vòng.
    Biên H=360 là điểm cuối thang, tương đương 0 khi xét biên vòng.
    """
    image = _validate(image)
    if color_space not in ("RGB", "HSV"):
        raise ValueError("Phân đoạn chỉ hỗ trợ RGB hoặc HSV.")
    if len(lower_bound) != 3 or len(upper_bound) != 3:
        raise ValueError("Mỗi ngưỡng phải có đúng ba thành phần.")
    # Kiểm tra giá trị gốc trước khi làm tròn về float32.
    bounds = np.zeros((2, 3), dtype=np.float64)
    bounds[0], bounds[1] = lower_bound, upper_bound
    limits = (255, 255, 255) if color_space == "RGB" else (360, 100, 100)
    for index, limit in enumerate(limits):
        if not bool(np.min((bounds[:, index] >= 0) & (bounds[:, index] <= limit))):
            raise ValueError(f"Ngưỡng kênh {index} phải trong [0,{limit}], không NaN/Inf.")
        if bounds[0, index] > bounds[1, index] and not (color_space == "HSV" and index == 0):
            raise ValueError(f"lower > upper ở kênh {index}.")
    bounds = bounds.astype(np.float32)
    if color_space == "RGB":
        values, bounds = image, bounds / 255.0
    else:
        values = rgb_to_hsv(image)
        bounds[:, 1:] = bounds[:, 1:] / 100.0
    lower, upper = bounds[0], bounds[1]
    first = (values[..., 0] >= lower[0]) & (values[..., 0] <= upper[0])
    if color_space == "HSV":
        # Hue là vòng tròn: màu đỏ nằm ở cả phía 340° và phía 20°.
        if lower[0] > upper[0]:
            first = (values[..., 0] >= lower[0]) | (values[..., 0] <= upper[0])
        if upper[0] == 360:
            first = first | (values[..., 0] == 0)
    mask = (first & (values[..., 1] >= lower[1]) & (values[..., 1] <= upper[1])
            & (values[..., 2] >= lower[2]) & (values[..., 2] <= upper[2]))
    return apply_mask(image, mask), mask


# 5. So sánh và đánh giá
def _pair(first: np.ndarray, second: np.ndarray) -> None:
    """Kiểm tra hai mask để tránh broadcasting làm sai số đếm."""
    if not isinstance(first, np.ndarray):
        raise TypeError("Mask phải là mảng NumPy.")
    _validate_mask(first, first.shape)
    _validate_mask(second, first.shape)


def compute_iou(first: np.ndarray, second: np.ndarray) -> float:
    """IoU=|A∩B|/|A∪B|, quy ước cả hai mask rỗng cho điểm 1."""
    _pair(first, second)
    intersection, union = int(np.sum(first & second)), int(np.sum(first | second))
    return intersection / union if union else 1.0


def compute_dice(first: np.ndarray, second: np.ndarray) -> float:
    """Dice=2|A∩B|/(|A|+|B|), quy ước cả hai mask rỗng cho điểm 1."""
    _pair(first, second)
    total = int(np.sum(first)) + int(np.sum(second))
    return 2.0 * int(np.sum(first & second)) / total if total else 1.0


def _ground_truth(source: ImageSource | None, shape: tuple) -> np.ndarray | None:
    """Đọc GT đen/trắng 0/255 hoặc nhận bool 2D, kiểm tra cùng kích thước."""
    if source is None:
        return None
    if isinstance(source, str):
        image = load_image(source)
        if not bool(np.min((image == 0) | (image == 1))):
            raise ValueError("GT phải là ảnh nhị phân đen/trắng 0/255.")
        if not bool(np.min((image[..., 0] == image[..., 1]) & (image[..., 1] == image[..., 2]))):
            raise ValueError("Ba kênh của GT phải giống nhau.")
        source = image[..., 0] >= 0.5
    _validate_mask(source, shape)
    return source


def _measure(image: np.ndarray, target: str, name: str,
             truth: np.ndarray | None = None, thresholds: dict | None = None) -> tuple:
    """Chạy cùng ảnh, cùng màu mục tiêu rồi tự đếm và tính chỉ số."""
    if target not in TARGET_COLORS:
        raise ValueError(f"Màu mục tiêu phải thuộc {tuple(TARGET_COLORS)}.")
    thresholds = TARGET_COLORS[target] if thresholds is None else thresholds
    segmented, masks = {}, {}
    for space in ("RGB", "HSV"):
        lower, upper = thresholds[space]
        segmented[space], masks[space] = segment_by_threshold(image, lower, upper, space)
    row = {"name": name, "iou": compute_iou(masks["RGB"], masks["HSV"]),
           "dice": compute_dice(masks["RGB"], masks["HSV"])}
    for space, mask in masks.items():
        row[space] = int(np.sum(mask))
        row[space + "_percent"] = 100.0 * row[space] / mask.size
        if truth is not None:
            _pair(mask, truth)
            true_positive = int(np.sum(mask & truth))
            predicted, actual = row[space], int(np.sum(truth))
            # Không dự đoán dương: precision=1 khi GT cũng rỗng, ngược lại 0.
            row[space + "_precision"] = true_positive / predicted if predicted else float(actual == 0)
            row[space + "_recall"] = true_positive / actual if actual else 1.0
            row[space + "_gt_iou"] = compute_iou(mask, truth)
    return row, segmented, masks


def _table(rows: list[dict]) -> None:
    """In số pixel, tỷ lệ diện tích, độ trùng RGB/HSV, thêm chỉ số GT nếu có."""
    print(f"\n{'Ảnh / điều kiện':<24}{'RGB px':>10}{'RGB %':>9}{'HSV px':>10}"
          f"{'HSV %':>9}{'IoU R/H':>11}{'Dice R/H':>12}")
    for row in rows:
        print(f"{row['name'][:23]:<24}{row['RGB']:>10}{row['RGB_percent']:>9.2f}"
              f"{row['HSV']:>10}{row['HSV_percent']:>9.2f}{row['iou']:>11.4f}{row['dice']:>12.4f}")
    evaluated = [row for row in rows if "RGB_precision" in row]
    if evaluated:
        print(f"\n{'Ảnh / điều kiện':<24}{'Mô hình':<8}{'Precision':>12}{'Recall':>12}{'IoU GT':>12}")
        for row in evaluated:
            for space in ("RGB", "HSV"):
                print(f"{row['name'][:23]:<24}{space:<8}{row[space + '_precision']:>12.4f}"
                      f"{row[space + '_recall']:>12.4f}{row[space + '_gt_iou']:>12.4f}")


def _remarks(image: np.ndarray, row: dict, target: str) -> None:
    """Nhận xét bám số liệu, phân biệt mức đồng thuận và độ đúng theo GT."""
    hsv = rgb_to_hsv(image)
    uncertain = (hsv[..., 1] < 0.15) | (hsv[..., 2] < 0.15)
    print(f"\nNhận xét {row['name']} / {target}: RGB chọn {row['RGB']} pixel "
          f"({row['RGB_percent']:.2f}%), HSV chọn {row['HSV']} pixel ({row['HSV_percent']:.2f}%).")
    print(f"IoU={row['iou']:.4f}, Dice={row['dice']:.4f} đo mức đồng thuận giữa hai mask.")
    if "RGB_gt_iou" in row:
        print(f"So với GT, IoU RGB={row['RGB_gt_iou']:.4f}, HSV={row['HSV_gt_iou']:.4f}.")
    else:
        print("Chưa có GT để kết luận phương pháp nào phân đoạn chính xác hơn.")
    # RGB dễ thực hiện nhưng giới hạn độc lập bỏ qua quan hệ giữa ba kênh,
    # cùng thay đổi theo ánh sáng. HSV biểu diễn màu bằng H trực quan hơn.
    # S/V thấp ở gần đen/trắng/xám làm H kém tin cậy. Đỏ cần khoảng Hue vòng.
    print(f"Ảnh có {int(np.sum(uncertain))} pixel S<0.15 hoặc V<0.15 "
          f"({100.0 * float(np.mean(uncertain)):.2f}%); Hue ở vùng này kém tin cậy.")
    print(f"RGB dùng hộp ngưỡng {TARGET_COLORS[target]['RGB']}, dễ cài đặt nhưng các kênh "
          "cùng phụ thuộc ánh sáng và hộp ngưỡng chưa mô tả quan hệ giữa R, G, B.")
    print(f"HSV dùng {TARGET_COLORS[target]['HSV']}, Hue trực quan cho màu mục tiêu; "
          "ngưỡng S/V vẫn quyết định loại vùng ít bão hòa hoặc quá tối.")
    if target == "red":
        print("Đỏ dùng H>=340 hoặc H<=20 vì Hue nối qua 0°/360°.")


def _comparison_plot(images: list[np.ndarray], results: list[tuple],
                     names: list[str], filename: str) -> None:
    """Vẽ lưới gốc, mask RGB, ảnh RGB, mask HSV, ảnh HSV cho mỗi điều kiện."""
    titles = [f"{name}\n{label}" for name in names
              for label in ("Ảnh gốc", "Mask RGB", "Kết quả RGB", "Mask HSV", "Kết quả HSV")]
    _, axes = _grid(titles, len(images), 5)
    for index, (image, result) in enumerate(zip(images, results)):
        _, segmented, masks = result
        panels = (image, masks["RGB"], segmented["RGB"], masks["HSV"], segmented["HSV"])
        for column, panel in enumerate(panels):
            axis = axes[index * 5 + column]
            if column in (1, 3):
                axis.imshow(panel, cmap="gray", vmin=0, vmax=1)
            else:
                axis.imshow(to_uint8(panel))
    _save_show(filename)


def compare_segmentation(image_path: ImageSource, target: str = "red",
                         ground_truth: ImageSource | None = None,
                         output_name: str | None = None) -> dict:
    """Chạy chuyển đổi, phân tích, phân đoạn và đánh giá cho một ảnh RGB."""
    image, name = _source(image_path), output_name or _stem(image_path)
    truth = _ground_truth(ground_truth, image.shape[:2])
    cmy = rgb_to_cmy(image)
    spaces = {"RGB": image, "CMY": cmy, "CMYK": cmy_to_cmyk(cmy), "HSV": rgb_to_hsv(image)}
    for space, converted in spaces.items():
        display_channels(converted, name, space)
        analyze_channels(converted, space, name)
    result = _measure(image, target, name, truth)
    _comparison_plot([image], [result], [name], f"{name}_{target}_comparison.png")
    _table([result[0]])
    _remarks(image, result[0], target)
    return result[0]


def _dataset_paths(folder_or_list: str | list[str]) -> list[str]:
    """Lấy danh sách ảnh trong thư mục hoặc danh sách đường dẫn do người dùng cấp."""
    if isinstance(folder_or_list, str):
        candidates = glob.glob(os.path.join(folder_or_list, "*"))
    else:
        candidates = folder_or_list
    extensions = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
    return sorted(path for path in candidates
                  if os.path.isfile(path) and os.path.splitext(path)[1].lower() in extensions)


def compare_on_dataset(folder_or_list: str | list[str], target: str = "red",
                       ground_truth_folder: str | None = None) -> list[dict]:
    """Chạy từng ảnh và in bảng tổng hợp; GT là <tên_ảnh>.png trong thư mục GT."""
    paths = _dataset_paths(folder_or_list)
    if not paths:
        print("Không tìm thấy tập ảnh, dùng ảnh tổng hợp.")
        return [compare_segmentation(synthetic_image(), target)]
    rows = []
    for index, path in enumerate(paths):
        truth = None
        if ground_truth_folder is not None:
            truth = os.path.join(ground_truth_folder, _stem(path) + ".png")
        rows.append(compare_segmentation(path, target, truth, f"{index + 1:03d}_{_stem(path)}"))
    print("\nBẢNG TỔNG HỢP TẬP ẢNH")
    _table(rows)
    print(f"Trung bình theo ảnh: IoU={sum(row['iou'] for row in rows) / len(rows):.4f}, "
          f"Dice={sum(row['dice'] for row in rows) / len(rows):.4f}.")
    return rows


def compare_under_lighting(image_path: ImageSource, target: str = "red",
                           ground_truth: ImageSource | None = None) -> list[dict]:
    """So sánh ×0.4/×1.0/×1.6 và bóng nửa dưới ×0.4, giữ nguyên mọi ngưỡng."""
    image, name = _source(image_path), _stem(image_path)
    truth = _ground_truth(ground_truth, image.shape[:2])
    images = [np.clip(image * factor, 0, 1) for factor in (0.4, 1.0, 1.6)]
    shadow = image * 1.0
    shadow[image.shape[0] // 2:, :] *= 0.4
    images.append(shadow)
    names = ["Sáng ×0.4", "Sáng ×1.0", "Sáng ×1.6", "Bóng nửa dưới"]
    results = [_measure(changed, target, label, truth) for changed, label in zip(images, names)]
    rows = [result[0] for result in results]
    _comparison_plot(images, results, names, f"{name}_{target}_lighting.png")
    _table(rows)
    print("\nĐộ ổn định so với mask ở độ sáng ×1.0")
    for index, result in enumerate(results):
        rgb_iou = compute_iou(result[2]["RGB"], results[1][2]["RGB"])
        hsv_iou = compute_iou(result[2]["HSV"], results[1][2]["HSV"])
        print(f"{names[index]:<20} IoU RGB={rgb_iou:.4f}, HSV={hsv_iou:.4f}.")
    for space in ("RGB", "HSV"):
        counts = [row[space] for row in rows]
        print(f"{space}: số pixel từ {min(counts)} đến {max(counts)}, "
              f"biên độ {max(counts) - min(counts)} với cùng ngưỡng.")
    # Nhân đều ba kênh giữ H/S khi không clipping, trong khi V thay đổi.
    # Clipping ở ×1.6 có thể đổi cả H/S, nên HSV cũng có thể mất ổn định.
    print("Nhân sáng đều giữ H/S khi chưa clipping, còn RGB và V thay đổi. "
          "Clipping ở ×1.6 có thể đổi cả H/S. Các IoU phía trên đo ổn định với "
          "mask ban đầu; độ chính xác được đánh giá riêng khi có GT.")
    return rows


# 6. Kiểm tra AST và điểm vào chương trình
def verify_constraints() -> None:
    """Quét Import, ImportFrom, Attribute, Call trong chính mã nguồn, báo dòng vi phạm."""
    with open(__file__, "r", encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=__file__)
    aliases, parents, errors = {}, {}, []
    allowed_imports = {"argparse", "ast", "glob", "os", "sys", "typing",
                       "numpy", "matplotlib", "matplotlib.pyplot", "cv2", "PIL", "PIL.Image"}
    banned_attributes = {
        "cvtColor", "inRange", "threshold", "adaptiveThreshold", "calcHist",
        "bitwise_and", "bitwise_or", "morphologyEx", "rgb2hsv", "hsv2rgb",
        "convert", "ImageCms", "meanStdDev", "normalize", "minMaxLoc",
        "rgb_to_hsv", "hsv_to_rgb",
    }
    numpy_calls = {"minimum", "maximum", "where", "clip", "floor", "mod", "stack",
                   "zeros", "ones", "sum", "mean", "std", "min", "max", "bincount", "allclose"}
    numpy_attributes = numpy_calls | {
        "ndarray", "float32", "float64", "uint8", "int64", "bool_", "random", "asarray",
    }
    plot_calls = {"subplots", "imshow", "bar", "plot", "colorbar", "savefig", "show"}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                if isinstance(node, ast.Import):
                    full = alias.name if alias.asname else alias.name.split(".")[0]
                else:
                    full = f"{node.module}.{alias.name}"
                aliases[alias.asname or alias.name.split(".")[0]] = full
            module = node.module if isinstance(node, ast.ImportFrom) else None
            imports = [module] if module else [alias.name for alias in node.names]
            for imported in imports:
                if imported not in allowed_imports:
                    errors.append((node.lineno, f"Import ngoài danh sách: {imported}"))

    def full_name(node: ast.AST) -> str:
        """Giải tên thuộc tính và alias import, ví dụ np.mean -> numpy.mean."""
        if isinstance(node, ast.Name):
            return aliases.get(node.id, node.id)
        if isinstance(node, ast.Attribute):
            return full_name(node.value) + "." + node.attr
        return ""

    def inside_loader(node: ast.AST) -> bool:
        """Kiểm tra tổ tiên AST để giới hạn import/đọc ảnh vào load_image."""
        current = parents.get(node)
        while current is not None:
            if isinstance(current, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return current.name == "load_image"
            current = parents.get(current)
        return False

    def check_reference(name: str, node: ast.AST) -> None:
        """Kiểm tra cả tham chiếu hàm để phát hiện import và gán bí danh gián tiếp."""
        if name.startswith("numpy.") and not name.startswith("numpy.random."):
            if name.split(".", 1)[1] not in numpy_attributes:
                errors.append((node.lineno, f"NumPy ngoài danh sách: {name}"))
            if name == "numpy.asarray" and not inside_loader(node):
                errors.append((node.lineno, "np.asarray chỉ được dùng trong load_image"))
        if name.startswith("matplotlib."):
            valid = name in ("matplotlib.pyplot", "matplotlib.use") or (
                name.startswith("matplotlib.pyplot.") and name.split(".")[-1] in plot_calls)
            if not valid:
                errors.append((node.lineno, f"Matplotlib ngoài phần vẽ: {name}"))
        if name.startswith("cv2.") and (name != "cv2.imread" or not inside_loader(node)):
            errors.append((node.lineno, f"OpenCV ngoài phần đọc ảnh: {name}"))
        if name.startswith("PIL."):
            if name not in ("PIL.Image", "PIL.Image.open") or not inside_loader(node):
                errors.append((node.lineno, f"Pillow ngoài phần đọc ảnh: {name}"))

    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            imported_modules = ([node.module] if isinstance(node, ast.ImportFrom)
                                else [alias.name for alias in node.names])
            if any(module in ("cv2", "PIL", "PIL.Image") for module in imported_modules):
                if not inside_loader(node):
                    errors.append((node.lineno, "Thư viện đọc ảnh chỉ được import trong load_image"))
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    check_reference(f"{node.module}.{alias.name}", node)
        if isinstance(node, ast.Attribute):
            name = full_name(node)
            check_reference(name, node)
            if (node.attr in banned_attributes or node.attr.startswith("COLOR_")
                    or name.startswith("matplotlib.colors")):
                errors.append((node.lineno, f"Thuộc tính bị cấm: {name}"))
        if isinstance(node, ast.Call):
            name = full_name(node.func)
            if name.startswith("cv2.") and (name != "cv2.imread" or not inside_loader(node)):
                errors.append((node.lineno, f"Lời gọi OpenCV không hợp lệ: {name}"))
            if (name.startswith("numpy.") and not name.startswith("numpy.random.")
                    and name.split(".", 1)[1] not in numpy_calls
                    and not (name == "numpy.asarray" and inside_loader(node))):
                errors.append((node.lineno, f"NumPy ngoài danh sách: {name}"))
            if name.startswith("matplotlib."):
                valid = name == "matplotlib.use" or (
                    name.startswith("matplotlib.pyplot.") and name.split(".")[-1] in plot_calls)
                if not valid:
                    errors.append((node.lineno, f"Matplotlib ngoài phần vẽ: {name}"))
    if errors:
        for line, message in sorted(set(errors)):
            print(f"LỖI dòng {line}: {message}")
        raise RuntimeError("Mã nguồn vi phạm ràng buộc.")
    print("PASS: không dùng hàm bị cấm")


def main() -> None:
    """Đọc tham số, kiểm tra AST và công thức, chạy ảnh hoặc tập ảnh, thử ánh sáng."""
    # Giữ tiếng Việt khi terminal hoặc tác vụ tự động chuyển hướng stdout/stderr.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--image", default="sample.jpg", help="Ảnh RGB 8-bit, mặc định sample.jpg")
    sources.add_argument("--folder", help="Thư mục chứa tập ảnh")
    parser.add_argument("--target", choices=tuple(TARGET_COLORS), default="red")
    parser.add_argument("--ground-truth", help="Mask chuẩn đen/trắng 0/255 của --image")
    parser.add_argument("--ground-truth-folder", help="GT cho tập ảnh, cùng tên gốc và đuôi .png")
    parser.add_argument("--no-show", action="store_true", help="Dùng Agg, chỉ lưu hình")
    args = parser.parse_args()
    verify_constraints()
    sanity_check()
    if args.folder:
        if args.ground_truth:
            parser.error("--ground-truth dùng với --image; tập ảnh dùng --ground-truth-folder.")
        compare_on_dataset(args.folder, args.target, args.ground_truth_folder)
        paths = _dataset_paths(args.folder)
        source = paths[0] if paths else synthetic_image()
        truth = (os.path.join(args.ground_truth_folder, _stem(source) + ".png")
                 if paths and args.ground_truth_folder else None)
    else:
        if args.ground_truth_folder:
            parser.error("--ground-truth-folder cần --folder.")
        source = args.image
        if not os.path.isfile(source):
            if args.ground_truth:
                parser.error("Ảnh đầu vào không tồn tại để ghép với ground truth.")
            print(f"Không tìm thấy {source}; dùng ảnh tổng hợp các khối màu và gradient.")
            source = synthetic_image()
        truth = args.ground_truth
        compare_segmentation(source, args.target, truth)
    compare_under_lighting(source, args.target, truth)
    print(f"\nHoàn tất. Hình kết quả được lưu tại {OUTPUT_DIR}")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, TypeError, FileNotFoundError, RuntimeError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        sys.exit(1)
