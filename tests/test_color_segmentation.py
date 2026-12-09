"""Kiểm thử theo ECC python-testing, dùng kết quả tính tay và ảnh PNG tự mã hóa.

pytest và các thư viện tạo fixture chỉ phục vụ kiểm thử. Thuật toán trong
color_segmentation.py vẫn tuân theo danh sách thư viện của đề bài.
"""

import os
import runpy
import struct
import subprocess
import sys
import types
import zlib
from pathlib import Path

import numpy as np
import pytest

os.environ["COLOR_SEGMENTATION_HEADLESS"] = "1"
import color_segmentation as app


SOURCE = Path(app.__file__).resolve()


def array(values, shape, dtype=np.float32):
    result = np.zeros(shape, dtype=dtype)
    result[:] = values
    return result


def write_png(path, channels, pixels, width=2, height=2, bit_depth=8, palette=None):
    """Mã hóa fixture PNG lossless, không dùng thư viện chuyển đổi màu."""
    def chunk(kind, data):
        return (
            struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data))
        )

    stride = (width * channels * bit_depth + 7) // 8
    scanlines = b"".join(
        b"\0" + bytes(pixels[row * stride:(row + 1) * stride])
        for row in range(height)
    )
    color_type = 3 if palette is not None else {1: 0, 2: 4, 3: 2, 4: 6}[channels]
    header = struct.pack(">IIBBBBB", width, height, bit_depth, color_type, 0, 0, 0)
    palette_chunk = chunk(b"PLTE", bytes(palette)) if palette is not None else b""
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + palette_chunk
        + chunk(b"IDAT", zlib.compress(scanlines)) + chunk(b"IEND", b"")
    )
    return str(path)


@pytest.fixture(autouse=True)
def isolate_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "OUTPUT_DIR", str(tmp_path / "output"))
    monkeypatch.setattr(app, "HEADLESS", True)
    yield
    app.plt.close("all")


@pytest.fixture
def colors():
    return array(
        [[(1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 1, 1),
          (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 0, 0), (0.5, 0.5, 0.5)]],
        (1, 9, 3),
    )


@pytest.fixture
def image_files(tmp_path):
    images, masks = tmp_path / "images", tmp_path / "masks"
    images.mkdir()
    masks.mkdir()
    image = write_png(images / "colors.png", 3, [255, 0, 0, 0, 0, 255, 0, 255, 0, 255, 255, 0])
    truth = write_png(masks / "colors.png", 1, [255, 0, 0, 0])
    return image, truth, str(images), str(masks)


def test_known_color_conversions(colors):
    expected_hsv = array(
        [[(0, 1, 1), (60, 1, 1), (120, 1, 1), (180, 1, 1),
          (240, 1, 1), (300, 1, 1), (0, 0, 1), (0, 0, 0), (0, 0, 0.5)]],
        colors.shape,
    )
    assert np.allclose(app.rgb_to_hsv(colors), expected_hsv, atol=1e-5, rtol=0)
    assert np.allclose(app.hsv_to_rgb(expected_hsv), colors, atol=1e-5, rtol=0)
    cmy = app.rgb_to_cmy(colors)
    assert np.allclose(cmy, 1 - colors, rtol=0, atol=0)
    cmyk = app.cmy_to_cmyk(cmy)
    assert cmyk[0, 7].tolist() == [0, 0, 0, 1]
    assert cmyk[0, 8].tolist() == [0, 0, 0, 0.5]
    assert np.allclose(app.cmy_to_rgb(cmy), colors, atol=1e-5, rtol=0)
    assert np.allclose(app.cmyk_to_rgb(cmyk), colors, atol=1e-5, rtol=0)


@pytest.mark.parametrize("seed", [0, 42, 1234])
def test_random_round_trips_preserve_values_and_dtype(seed):
    np.random.seed(seed)
    image = np.random.random((17, 23, 3)).astype(np.float32)
    results = [
        app.cmy_to_rgb(app.rgb_to_cmy(image)),
        app.cmyk_to_rgb(app.cmy_to_cmyk(app.rgb_to_cmy(image))),
        app.hsv_to_rgb(app.rgb_to_hsv(image)),
    ]
    for result in results:
        assert result.dtype == np.float32
        assert np.allclose(result, image, atol=1e-5, rtol=0)
        assert bool(np.min((result >= 0) & (result <= 1)))


@pytest.mark.parametrize("space,channels", [("RGB", 3), ("CMY", 3), ("CMYK", 4), ("HSV", 3)])
def test_validation_rejects_out_of_range_values(space, channels):
    image = np.zeros((1, 2, channels), dtype=np.float32)
    for invalid in [-1, float("nan"), float("inf"), -float("inf")]:
        image[0, 0, -1] = invalid
        with pytest.raises(ValueError, match="ngoài miền"):
            app._validate(image, space)


@pytest.mark.parametrize("image,space,error", [
    ([], "RGB", TypeError),
    (np.zeros((2, 3)), "RGB", ValueError),
    (np.zeros((0, 2, 3)), "RGB", ValueError),
    (np.zeros((2, 2, 4)), "RGB", ValueError),
    (np.zeros((1, 1, 3), dtype=complex), "RGB", TypeError),
    (np.zeros((1, 1, 3)), "XYZ", ValueError),
])
def test_image_validation_errors(image, space, error):
    with pytest.raises(error):
        app._validate(image, space)


def test_hue_upper_limit_is_exclusive():
    hsv = array([[[360, 1, 1]]], (1, 1, 3))
    with pytest.raises(ValueError, match="ngoài miền"):
        app.hsv_to_rgb(hsv)


def test_uint8_rounding():
    image = array([[[0, 0.5, 1]]], (1, 1, 3))
    output = app.to_uint8(image)
    assert output.dtype == np.uint8
    assert output.tolist() == [[[0, 128, 255]]]


@pytest.mark.parametrize("channels,pixels,expected", [
    (1, [0, 255, 128, 64], [[[0, 0, 0], [1, 1, 1]], [[128/255]*3, [64/255]*3]]),
    (3, [255, 0, 0, 0, 0, 255, 0, 255, 0, 255, 255, 255],
     [[[1, 0, 0], [0, 0, 1]], [[0, 1, 0], [1, 1, 1]]]),
    (4, [255, 0, 0, 0, 0, 0, 255, 255, 0, 255, 0, 100, 255, 255, 255, 255],
     [[[1, 0, 0], [0, 0, 1]], [[0, 1, 0], [1, 1, 1]]]),
])
def test_load_image_gray_rgb_rgba(tmp_path, channels, pixels, expected):
    filename = write_png(tmp_path / "ảnh tiếng Việt.png", channels, pixels)
    image = app.load_image(filename)
    assert image.dtype == np.float32
    assert np.allclose(image, expected, atol=1e-7, rtol=0)


def test_load_missing_or_corrupted_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Không tìm"):
        app.load_image(str(tmp_path / "missing.png"))
    path = tmp_path / "corrupt.png"
    path.write_text("not an image", encoding="utf-8")
    with pytest.raises(ValueError, match="Không đọc"):
        app.load_image(str(path))


def mock_opened_image(monkeypatch, raw, mode, palette=None):
    class OpenedImage:
        def __init__(self):
            self.mode = mode
            self.palette = palette
            self.__array_interface__ = raw.__array_interface__

        def __enter__(self):
            return self

        def __exit__(self, *arguments):
            return False

    monkeypatch.setattr("PIL.Image.open", lambda *args: OpenedImage())


@pytest.mark.parametrize("raw,mode,message", [
    (np.zeros((1, 1), dtype=np.uint16), "I;16", "8-bit"),
    (np.zeros((1, 1, 2), dtype=np.uint8), "RGB", "shape"),
    (np.zeros((1, 1, 3), dtype=np.uint8), "YCbCr", "Chế độ"),
])
def test_decoder_outputs_are_validated(tmp_path, monkeypatch, raw, mode, message):
    path = tmp_path / "fixture.png"
    path.touch()
    mock_opened_image(monkeypatch, raw, mode)
    with pytest.raises(ValueError, match=message):
        app.load_image(str(path))


def test_load_gray_alpha_and_palette_png(tmp_path):
    gray_alpha = write_png(tmp_path / "xám alpha.png", 2, [255, 0, 128, 255, 0, 100, 255, 255])
    expected = array([[[1]*3, [128/255]*3], [[0]*3, [1]*3]], (2, 2, 3))
    assert np.allclose(app.load_image(gray_alpha), expected, atol=1e-7, rtol=0)
    palette = write_png(tmp_path / "bảng màu.png", 1, [0, 1, 1, 0],
                        palette=[255, 0, 0, 0, 0, 255])
    assert app.load_image(palette).tolist() == [
        [[1, 0, 0], [0, 0, 1]], [[0, 0, 1], [1, 0, 0]],
    ]


def test_load_one_bit_and_reject_real_sixteen_bit_png(tmp_path):
    binary = write_png(tmp_path / "nhị phân.png", 1, [128], width=2, height=1, bit_depth=1)
    assert app.load_image(binary).tolist() == [[[1, 1, 1], [0, 0, 0]]]
    high_depth = write_png(tmp_path / "16bit.png", 1, [0, 0, 255, 255, 1, 0, 0, 128], bit_depth=16)
    with pytest.raises(ValueError, match="8-bit"):
        app.load_image(high_depth)


def test_load_cmyk_with_manual_conversion(tmp_path, monkeypatch):
    path = tmp_path / "fixture.jpg"
    path.touch()
    raw = array([[[0, 255, 255, 0], [0, 0, 0, 255]]], (1, 2, 4), np.uint8)
    mock_opened_image(monkeypatch, raw, "CMYK")
    assert app.load_image(str(path)).tolist() == [[[1, 0, 0], [0, 0, 0]]]


@pytest.mark.parametrize("palette", [
    None,
    types.SimpleNamespace(mode="L", palette=bytes([0])),
    types.SimpleNamespace(mode="RGB", palette=b""),
    types.SimpleNamespace(mode="RGB", palette=bytes([0, 0])),
    types.SimpleNamespace(mode="RGB", palette=bytes([0, 0, 0])),
])
def test_invalid_palette_is_rejected(tmp_path, monkeypatch, palette):
    path = tmp_path / "fixture.png"
    path.touch()
    mock_opened_image(monkeypatch, array([[1]], (1, 1), np.uint8), "P", palette)
    with pytest.raises(ValueError, match="bảng màu|Bảng màu"):
        app.load_image(str(path))


@pytest.mark.parametrize("target,index", [("red", 0), ("yellow", 1), ("green", 2), ("blue", 4)])
@pytest.mark.parametrize("space", ["RGB", "HSV"])
def test_target_selects_correct_standard_color(colors, target, index, space):
    lower, upper = app.TARGET_COLORS[target][space]
    segmented, mask = app.segment_by_threshold(colors, lower, upper, space)
    assert mask.dtype == bool
    assert int(np.sum(mask)) == 1
    assert bool(mask[0, index])
    assert segmented[0, index].tolist() == colors[0, index].tolist()
    assert np.allclose(segmented[~mask], 0, atol=0, rtol=0)


@pytest.mark.parametrize("lower,upper,expected", [
    (340, 20, [True, True, False, False, True]),
    (0, 360, [True, True, True, True, True]),
    (360, 360, [True, False, False, False, False]),
    (340, 360, [True, False, False, False, True]),
    (360, 20, [True, True, False, False, False]),
    (60, 120, [False, False, True, True, False]),
])
def test_hue_wrap_and_inclusive_endpoints(lower, upper, expected):
    hsv = array([[(0, 1, 1), (10, 1, 1), (60, 1, 1), (120, 1, 1), (350, 1, 1)]], (1, 5, 3))
    _, mask = app.segment_by_threshold(app.hsv_to_rgb(hsv), (lower, 0, 0), (upper, 100, 100), "HSV")
    assert mask.tolist() == [expected]


def test_rgb_threshold_includes_both_endpoints():
    image = array([[[10, 20, 30], [30, 40, 50], [31, 40, 50]]], (1, 3, 3)) / 255
    _, mask = app.segment_by_threshold(image, (10, 20, 30), (30, 40, 50))
    assert mask.tolist() == [[True, True, False]]


@pytest.mark.parametrize("lower,upper,space", [
    ((0, 0), (255, 255, 255), "RGB"),
    ((0, 0, 0), (255, 255, 255), "CMY"),
    ((1, 0, 0), (0, 255, 255), "RGB"),
    ((340, 80, 0), (20, 30, 100), "HSV"),
    ((0, 0, 0), (255.000001, 255, 255), "RGB"),
    ((0, 0, 0), (360.000001, 100, 100), "HSV"),
    ((0.000000001, 0, 0), (-0.000000001, 255, 255), "RGB"),
    ((0, 0, 0), (float("nan"), 255, 255), "RGB"),
    ((0, 0, 0), (float("inf"), 255, 255), "RGB"),
])
def test_invalid_thresholds_are_rejected_before_rounding(lower, upper, space):
    with pytest.raises(ValueError):
        app.segment_by_threshold(np.zeros((1, 1, 3), dtype=np.float32), lower, upper, space)


@pytest.mark.parametrize("first,second,iou,dice", [
    ([1, 1, 0, 0], [1, 0, 1, 0], 1/3, 0.5),
    ([1, 0, 0, 0], [0, 1, 0, 0], 0, 0),
    ([1, 1, 0, 0], [1, 1, 0, 0], 1, 1),
    ([0, 0, 0, 0], [0, 0, 0, 0], 1, 1),
    ([0, 0, 0, 0], [1, 0, 0, 0], 0, 0),
])
def test_known_iou_and_dice(first, second, iou, dice):
    a, b = array([first], (1, 4), bool), array([second], (1, 4), bool)
    assert app.compute_iou(a, b) == pytest.approx(iou)
    assert app.compute_dice(a, b) == pytest.approx(dice)


@pytest.mark.parametrize("mask", [
    np.zeros((1, 1)), np.zeros((1, 2), dtype=bool), np.zeros((0, 1), dtype=bool),
])
def test_apply_mask_rejects_invalid_masks(mask):
    with pytest.raises(ValueError, match="Mask"):
        app.apply_mask(np.zeros((1, 1, 3), dtype=np.float32), mask)


def test_metrics_reject_list_and_mismatched_shapes():
    with pytest.raises(TypeError, match="Mask"):
        app.compute_iou([], np.zeros((1, 1), dtype=bool))
    with pytest.raises(ValueError, match="Mask"):
        app.compute_dice(np.zeros((1, 2), dtype=bool), np.zeros((2, 1), dtype=bool))


def test_channel_stats_and_histogram_known_values():
    channel = array([[0, 0, 1, 1]], (1, 4))
    assert app.channel_stats(channel) == {"min": 0, "max": 1, "mean": 0.5, "std": 0.5}
    centers, counts = app.channel_histogram(channel, bins=2)
    assert centers == [0.25, 0.75]
    assert counts.tolist() == [2, 2]
    hue = array([[0, 60, 120, 180, 240, 300, 359]], (1, 7))
    assert app.channel_histogram(hue, bins=6, value_range=(0, 360))[1].tolist() == [1, 1, 1, 1, 1, 2]


@pytest.mark.parametrize("channel", [[], np.zeros((0, 2)), np.zeros((1, 2, 3)),
                                     array([[float("nan")]], (1, 1))])
def test_invalid_channel_stats(channel):
    with pytest.raises(ValueError):
        app.channel_stats(channel)


@pytest.mark.parametrize("bins,limits", [(0, (0, 1)), (1.5, (0, 1)), (2, (1, 0)), (2, (0.2, 1))])
def test_invalid_histogram_arguments(bins, limits):
    with pytest.raises(ValueError):
        app.channel_histogram(np.zeros((1, 1), dtype=np.float32), bins, limits)


@pytest.mark.parametrize("pixels,actual,precision,recall,iou", [
    ([1, 1, 0, 0], [1, 0, 1, 0], 0.5, 0.5, 1/3),
    ([0, 0, 0, 0], [0, 0, 0, 0], 1, 1, 1),
    ([0, 0, 0, 0], [1, 0, 0, 0], 0, 0, 0),
    ([1, 0, 0, 0], [0, 0, 0, 0], 0, 1, 0),
])
def test_ground_truth_metrics(pixels, actual, precision, recall, iou):
    image = np.zeros((1, 4, 3), dtype=np.float32)
    image[0, :, 0] = pixels
    truth = array([actual], (1, 4), bool)
    row, _, _ = app._measure(image, "red", "known", truth)
    for space in ("RGB", "HSV"):
        assert row[space + "_precision"] == pytest.approx(precision)
        assert row[space + "_recall"] == pytest.approx(recall)
        assert row[space + "_gt_iou"] == pytest.approx(iou)


def test_invalid_target(colors):
    with pytest.raises(ValueError, match="Màu mục tiêu"):
        app._measure(colors, "purple", "invalid")


@pytest.mark.parametrize("channels,pixels", [
    (1, [0, 128, 255, 0]),
    (3, [255, 0, 0, 0, 0, 0, 255, 255, 255, 0, 0, 0]),
])
def test_invalid_ground_truth_file(tmp_path, channels, pixels):
    path = write_png(tmp_path / "invalid.png", channels, pixels)
    with pytest.raises(ValueError):
        app._ground_truth(path, (2, 2))


@pytest.mark.parametrize("snippet", [
    "import colorsys", "import scipy", "import sklearn", "import skimage", "import kornia", "import colour",
    "import matplotlib.colors",
    "from matplotlib import colors",
    "from numpy import histogram",
    "import numpy as np\nhist = np.histogram\nhist(x)",
    "import numpy as np\nnp.histogram(x)",
    "import matplotlib.pyplot as plt\nplt.hist(x)",
    "def load_image():\n    from cv2 import cvtColor",
    "import cv2",
    "def load_image():\n    import cv2\n    cv2.cvtColor(x, 0)",
    "def load_image():\n    import cv2\n    cv2.mean(x)",
    "def load_image():\n    import cv2\n    return cv2.COLOR_BGR2HSV",
    "from matplotlib.colors import rgb_to_hsv as convert\nconvert(x)",
    "def load_image():\n    from cv2 import imread\nimread('outside.png')",
    "from PIL import Image",
    "def load_image():\n    from PIL import Image\n    Image.open('x.png').convert('RGB')",
    "import numpy as np\nnp.asarray(x)",
])
def test_ast_rejects_forbidden_imports_calls_and_aliases(tmp_path, monkeypatch, snippet):
    source = tmp_path / "forbidden.py"
    source.write_text(snippet, encoding="utf-8")
    monkeypatch.setattr(app, "__file__", str(source))
    with pytest.raises(RuntimeError, match="vi phạm"):
        app.verify_constraints()


def test_ast_accepts_program_and_sanity_check(capsys):
    app.verify_constraints()
    app.sanity_check()
    output = capsys.readouterr().out
    assert "PASS: không dùng hàm bị cấm" in output
    assert "PASS: màu chuẩn" in output


def test_single_image_full_pipeline_saves_expected_figures(image_files):
    image, truth, _, _ = image_files
    row = app.compare_segmentation(image, "red", truth)
    assert row["RGB"] == row["HSV"] == 1
    assert row["RGB_gt_iou"] == row["HSV_gt_iou"] == 1
    files = list(Path(app.OUTPUT_DIR).glob("*.png"))
    assert len(files) == 9
    assert all(path.stat().st_size > 100 for path in files)


def test_dataset_same_stem_images_get_distinct_output_names(image_files, tmp_path):
    image, _, _, mask_folder = image_files
    other = tmp_path / "other"
    other.mkdir()
    duplicate = other / "colors.png"
    duplicate.write_bytes(Path(image).read_bytes())
    rows = app.compare_on_dataset([image, str(duplicate)], "red", mask_folder)
    assert len(rows) == 2
    assert all(row["RGB_gt_iou"] == 1 for row in rows)
    for index in (1, 2):
        assert (Path(app.OUTPUT_DIR) / f"{index:03d}_colors_red_comparison.png").is_file()


def test_lighting_keeps_thresholds_and_correct_canvas(colors):
    before = repr(app.TARGET_COLORS)
    rows = app.compare_under_lighting(colors, "red")
    assert repr(app.TARGET_COLORS) == before
    assert len(rows) == 4
    assert rows[0]["RGB"] == 0 and rows[0]["HSV"] == 1
    path = Path(app.OUTPUT_DIR) / "demo_red_lighting.png"
    assert struct.unpack(">II", path.read_bytes()[16:24]) == (2520, 1680)


def test_save_precedes_show(monkeypatch):
    events = []
    monkeypatch.setattr(app, "HEADLESS", False)
    monkeypatch.setattr(app.plt, "savefig", lambda *args, **kwargs: events.append("save"))
    monkeypatch.setattr(app.plt, "show", lambda: events.append("show"))
    app._save_show("example.png")
    assert events == ["save", "show"]


@pytest.mark.parametrize("mode", ["image", "folder", "missing_image", "missing_folder"])
def test_main_normal_entry_points(image_files, tmp_path, monkeypatch, capsys, mode):
    image, truth, image_folder, mask_folder = image_files
    arguments = {
        "image": ["--image", image, "--ground-truth", truth],
        "folder": ["--folder", image_folder, "--ground-truth-folder", mask_folder],
        "missing_image": ["--image", str(tmp_path / "missing.png")],
        "missing_folder": ["--folder", str(tmp_path / "missing")],
    }
    monkeypatch.setattr(sys, "argv", [str(SOURCE), "--no-show"] + arguments[mode])
    app.main()
    output = capsys.readouterr().out
    assert "Hoàn tất" in output
    assert "PASS: không dùng hàm bị cấm" in output
    assert list(Path(app.OUTPUT_DIR).glob("*_lighting.png"))


@pytest.mark.parametrize("arguments", [
    ["--folder", "images", "--ground-truth", "mask.png"],
    ["--ground-truth-folder", "masks"],
    ["--image", "missing.png", "--ground-truth", "mask.png"],
    ["--target", "purple"],
])
def test_main_invalid_arguments_exit_cleanly(monkeypatch, arguments):
    monkeypatch.setattr(sys, "argv", [str(SOURCE)] + arguments)
    with pytest.raises(SystemExit) as error:
        app.main()
    assert error.value.code == 2


def test_script_error_handler(monkeypatch, tmp_path, capsys):
    invalid = tmp_path / "broken.png"
    invalid.write_text("bad data", encoding="utf-8")
    monkeypatch.setattr(sys, "argv", [str(SOURCE), "--image", str(invalid), "--no-show"])
    with pytest.raises(SystemExit) as error:
        runpy.run_path(str(SOURCE), run_name="__main__")
    assert error.value.code == 1
    assert "LỖI:" in capsys.readouterr().err


def test_cli_prints_vietnamese_when_output_is_redirected(tmp_path):
    script = tmp_path / "color_segmentation.py"
    script.write_bytes(SOURCE.read_bytes())
    environment = dict(os.environ, PYTHONIOENCODING="cp1252")
    result = subprocess.run(
        [sys.executable, str(script), "--no-show"],
        cwd=tmp_path, env=environment, capture_output=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr.decode("utf-8", errors="replace")
    assert "PASS: không dùng hàm bị cấm" in result.stdout.decode("utf-8")
    assert "Hoàn tất" in result.stdout.decode("utf-8")
    assert len(list((tmp_path / "output").glob("*.png"))) == 10
