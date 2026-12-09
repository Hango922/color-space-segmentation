"""Cấu hình, tập ảnh và xuất báo cáo dùng chung cho app.

Thuật toán ảnh được gọi từ color_segmentation. Báo cáo sử dụng Figure Agg
độc lập và chạy trong tiến trình riêng khi được gọi từ giao diện.
"""

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

import color_segmentation as core


UNITS = {"RGB": ["0-255"] * 3, "HSV": ["degrees 0-360", "percent 0-100", "percent 0-100"]}
METRICS = ("RGB", "RGB_percent", "HSV", "HSV_percent", "iou", "dice",
           "RGB_precision", "RGB_recall", "RGB_gt_iou",
           "HSV_precision", "HSV_recall", "HSV_gt_iou")
GT_LABELS = {"not_provided": "Chưa chọn GT", "matched": "Chờ kiểm tra GT",
             "valid": "GT hợp lệ", "missing": "Thiếu GT",
             "ambiguous": "Tên gốc trùng, ghép GT nhập nhằng", "invalid": "GT lỗi"}


def validate_thresholds(bounds: dict, allow_text: bool = False) -> dict:
    """Kiểm tra cấu trúc và từng kênh, trả tuple số thực để dùng với lõi."""
    if not isinstance(bounds, dict) or set(bounds) != {"RGB", "HSV"}:
        raise ValueError("Cấu hình ngưỡng phải có đúng RGB và HSV.")
    result = {}
    for space, limits in (("RGB", (255, 255, 255)), ("HSV", (360, 100, 100))):
        parts = bounds[space]
        if not isinstance(parts, (list, tuple)) or len(parts) != 2:
            raise ValueError(f"{space} cần hai bộ cận Từ và Đến.")
        converted = []
        for part_index, part in enumerate(parts):
            if not isinstance(part, (list, tuple)) or len(part) != 3:
                raise ValueError(f"{space} cần đúng 3 kênh ở mỗi cận.")
            values = []
            for channel, (raw, limit) in enumerate(zip(part, limits)):
                label = f"{space} kênh {space[channel]}, cận {('Từ', 'Đến')[part_index]}"
                valid_type = type(raw) in (int, float) or (allow_text and isinstance(raw, str))
                try:
                    value = float(raw) if valid_type else float("nan")
                except (ValueError, OverflowError):
                    value = float("nan")
                if not math.isfinite(value) or not 0 <= value <= limit:
                    raise ValueError(f"{label} nhận {raw!r}. Cần số hữu hạn trong [0, {limit}].")
                values.append(value)
            converted.append(tuple(values))
        for channel in range(3):
            if converted[0][channel] > converted[1][channel] and (space, channel) != ("HSV", 0):
                raise ValueError(
                    f"{space} kênh {space[channel]} có Từ={converted[0][channel]} "
                    f"> Đến={converted[1][channel]}. Miền [0, {limits[channel]}], Từ ≤ Đến.")
        result[space] = tuple(converted)
    return result


def write_json(path: Path, data: dict) -> None:
    """Ghi JSON bằng file tạm cùng thư mục rồi thay thế nguyên tử."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=f".{path.name}.", suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_preset(path: Path, name: str, target: str, thresholds: dict) -> None:
    """Lưu preset phiên bản 1 sau khi kiểm tra toàn bộ dữ liệu."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Tên bộ ngưỡng cần có nội dung.")
    if target not in core.TARGET_COLORS:
        raise ValueError("Màu mục tiêu không hợp lệ.")
    write_json(Path(path), {"schema_version": 1, "name": name.strip(), "target": target,
                           "units": UNITS, "thresholds": validate_thresholds(thresholds)})


def load_preset(path: Path) -> dict:
    """Đọc cấu hình với kiểm tra schema, đơn vị và miền từng kênh."""
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    required = {"schema_version", "name", "target", "units", "thresholds"}
    if not isinstance(data, dict) or set(data) != required:
        raise ValueError("JSON cần đủ schema_version, name, target, units và thresholds.")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("Phiên bản cấu hình chưa được hỗ trợ. Cần schema_version bằng 1.")
    if not isinstance(data["name"], str) or not data["name"].strip():
        raise ValueError("Tên cấu hình phải là chuỗi có nội dung.")
    if not isinstance(data["target"], str) or data["target"] not in core.TARGET_COLORS:
        raise ValueError("Màu mục tiêu trong cấu hình không hợp lệ.")
    if data["units"] != UNITS:
        raise ValueError("Đơn vị cấu hình phải là RGB 0–255, H 0–360°, S/V 0–100%.")
    data["thresholds"] = validate_thresholds(data["thresholds"])
    return data


def pair_dataset(paths, truth_folder=None) -> list[dict]:
    """Ghép theo tên gốc, phát hiện các tên nhập nhằng và tạo ID xuất duy nhất."""
    unique = list(dict.fromkeys(os.path.normcase(os.path.abspath(path)) for path in paths))
    counts = {}
    for path in unique:
        stem = Path(path).stem.casefold()
        counts[stem] = counts.get(stem, 0) + 1
    pairs = []
    for index, path in enumerate(unique, 1):
        source = Path(path)
        truth = Path(truth_folder) / f"{source.stem}.png" if truth_folder else None
        status = "not_provided"
        if truth is not None:
            status = "matched" if truth.is_file() else "missing"
            if counts[source.stem.casefold()] > 1:
                status = "ambiguous"
        safe_name = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", source.stem)[:80].rstrip(". ")
        pairs.append({"path": str(source), "name": source.name,
                      "gt_path": str(truth) if truth else None, "gt_status": status,
                      "export_id": f"{index:04d}_{safe_name}", "state": "pending"})
    return pairs


def file_hash(path: str) -> str:
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_stable_image(path: str, expected_hash=None, *, mask_shape=None) -> tuple:
    """Phát hiện file bị thay đổi khi đọc hoặc sau lần phân tích."""
    before = file_hash(path)
    if expected_hash is not None and before != expected_hash:
        raise ValueError(f"Ảnh nguồn đã thay đổi, hãy chạy lại tập ảnh trước khi xuất — {path}")
    image = core.load_image(path) if mask_shape is None else core._ground_truth(path, mask_shape)
    if file_hash(path) != before:
        raise ValueError(f"File thay đổi trong lúc đọc — {path}")
    return image, before


def summarize_dataset(rows: list[dict]) -> dict:
    """Trung bình theo ảnh trên các hàng có chỉ số, ghi rõ mẫu số từng cột."""
    summary = {}
    for key in METRICS:
        values = [row[key] for row in rows if key in row]
        if values:
            summary[key] = {"mean": sum(values) / len(values), "count": len(values)}
    return summary


def process_dataset(pairs, target, thresholds, emit=None, cancel=None) -> dict:
    """Phân đoạn từng ảnh, đánh giá các GT hợp lệ và hỗ trợ hủy giữa hai ảnh."""
    thresholds = validate_thresholds(thresholds)
    rows, errors, records = [], [], []
    for index, original in enumerate(pairs):
        if cancel is not None and cancel.is_set():
            break
        record = dict(original)
        if emit:
            emit("progress", (index, len(pairs), f"Đang xử lý {record['name']}"))
        try:
            image, digest = read_stable_image(record["path"])
            record["source_sha256"] = digest
            truth = None
            if record["gt_status"] == "matched":
                try:
                    truth, gt_digest = read_stable_image(record["gt_path"], mask_shape=image.shape[:2])
                    record["gt_status"], record["gt_sha256"] = "valid", gt_digest
                except (OSError, ValueError) as error:
                    record["gt_status"], record["gt_error"] = "invalid", str(error)
            if record["gt_status"] in ("missing", "ambiguous", "invalid"):
                errors.append(f"{record['path']} — {GT_LABELS[record['gt_status']]} — {record.get('gt_error', record['gt_path'])}")
            row, _, _ = core._measure(image, target, record["name"], truth, thresholds)
            record["state"] = "complete"
            row.update(record)
            rows.append(row)
        except (OSError, ValueError) as error:
            record["state"], record["error"] = "failed", str(error)
            errors.append(f"{record['path']} — {error}")
            row = record
        records.append(record)
        if emit:
            emit("row", row)
            emit("progress", (index + 1, len(pairs), f"Đã xử lý {index + 1}/{len(pairs)} ảnh"))
    cancelled = len(records) < len(pairs)
    records.extend(dict(pair, state="cancelled") for pair in pairs[len(records):])
    return {"rows": rows, "errors": errors, "records": records,
            "summary": summarize_dataset(rows), "cancelled": cancelled,
            "target": target, "thresholds": thresholds}


def channel_data(image, space):
    conversions = {"RGB": lambda: image, "CMY": lambda: core.rgb_to_cmy(image),
                   "CMYK": lambda: core.cmy_to_cmyk(core.rgb_to_cmy(image)),
                   "HSV": lambda: core.rgb_to_hsv(image)}
    converted = conversions[space]()
    stats, histograms = [], []
    for index, label in enumerate(core.CHANNELS[space]):
        maximum = 360 if space == "HSV" and index == 0 else 1
        channel = converted[..., index]
        stats.append({"channel": label, "low": 0, "high": maximum, **core.channel_stats(channel)})
        histograms.append(core.channel_histogram(channel, value_range=(0, maximum)))
    return converted, stats, histograms


def lighting_data(image, truth, target, thresholds):
    shadow = image.copy()
    shadow[image.shape[0] // 2:] *= 0.4
    variants = [("Sáng ×0.4", np.clip(image * 0.4, 0, 1)), ("Gốc ×1.0", image),
                ("Sáng ×1.6", np.clip(image * 1.6, 0, 1)), ("Bóng nửa dưới ×0.4", shadow)]
    return [(name, variant, core._measure(variant, target, name, truth, thresholds))
            for name, variant in variants]


def make_snapshot(image, name, source_path, truth, truth_path, target, thresholds, result,
                  dataset=None) -> dict:
    """Ảnh trong bộ nhớ cùng ngưỡng đã áp dụng là nguồn của báo cáo."""
    return {"image": image, "name": name, "source_path": source_path, "truth": truth,
            "truth_path": truth_path, "target": target, "thresholds": validate_thresholds(thresholds),
            "result": result, "dataset": dataset}


def write_csv(path, rows, fields=None) -> None:
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _figure(width=12, height=4):
    figure = Figure(figsize=(width, height), dpi=100, layout="constrained")
    FigureCanvasAgg(figure)
    return figure


def _panel(axis, image, title):
    axis.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    axis.set_title(title, fontsize=10)
    axis.set_axis_off()


def save_exact_image(path, image) -> None:
    """Xuất PNG ở đúng kích thước, lượng tử RGB bằng công thức lõi."""
    height, width = image.shape[:2]
    pixels = core.to_uint8(image) if image.ndim == 3 else image.astype(np.uint8) * 255
    # Một đơn vị figure ứng với một pixel, tránh sai số làm tròn kích thước.
    figure = Figure(figsize=(width, height), dpi=1)
    FigureCanvasAgg(figure)
    axis = figure.add_axes((0, 0, 1, 1))
    axis.imshow(pixels, cmap="gray", vmin=0, vmax=255, interpolation="nearest", aspect="auto")
    axis.set_axis_off()
    figure.savefig(path, dpi=1)
    figure.clear()


def _export_current(folder, image, truth, result):
    row, segmented, masks = result
    save_exact_image(folder / "anh_goc.png", image)
    if truth is not None:
        save_exact_image(folder / "mask_chuan.png", truth)
    figure = _figure(15, 4)
    axes = figure.subplots(1, 5)
    panels = [(image, "Ảnh gốc"), (masks["RGB"], "Mask RGB"), (segmented["RGB"], "Kết quả RGB"),
              (masks["HSV"], "Mask HSV"), (segmented["HSV"], "Kết quả HSV")]
    for axis, (panel, title) in zip(axes, panels):
        _panel(axis, panel, title)
    figure.savefig(folder / "so_sanh.png", dpi=120)
    figure.clear()
    for space in ("RGB", "HSV"):
        save_exact_image(folder / f"mask_{space}.png", masks[space])
        save_exact_image(folder / f"ket_qua_{space}.png", segmented[space])
    write_csv(folder / "chi_so.csv", [row])


def _export_channels(folder, image, space):
    folder.mkdir(exist_ok=True)
    converted, stats, histograms = channel_data(image, space)
    count = len(stats)
    figure = _figure(3.4 * count, 4)
    axes = figure.subplots(1, count)
    for index, axis in enumerate(axes):
        artist = axis.imshow(converted[..., index], cmap="gray", vmin=0, vmax=stats[index]["high"])
        axis.set_title(stats[index]["channel"])
        axis.set_xticks([])
        axis.set_yticks([])
        figure.colorbar(artist, ax=axis, shrink=0.65)
    figure.savefig(folder / f"{space}_channels.png", dpi=120)
    figure.clear()
    axes = figure.subplots(1, count)
    histogram_rows = []
    for index, axis in enumerate(axes):
        centers, counts = histograms[index]
        axis.bar(centers, counts, width=stats[index]["high"] / 256, color="#087f8c")
        axis.set_title(stats[index]["channel"])
        axis.set_xlabel("Giá trị")
        histogram_rows.extend({"channel": stats[index]["channel"], "center": center, "count": int(amount)}
                              for center, amount in zip(centers, counts))
    axes[0].set_ylabel("Số pixel")
    figure.savefig(folder / f"{space}_histograms.png", dpi=120)
    figure.clear()
    write_csv(folder / f"{space}_statistics.csv", stats)
    write_csv(folder / f"{space}_histograms.csv", histogram_rows)


def _export_lighting(folder, snapshot):
    data = lighting_data(snapshot["image"], snapshot["truth"], snapshot["target"], snapshot["thresholds"])
    figure = _figure(12, 12)
    axes = figure.subplots(4, 3)
    for index, (name, image, result) in enumerate(data):
        for axis, (panel, title) in zip(axes[index], ((image, name), (result[1]["RGB"], "RGB"),
                                                     (result[1]["HSV"], "HSV"))):
            _panel(axis, panel, title)
    figure.savefig(folder / "anh_sang.png", dpi=120)
    figure.clear()
    write_csv(folder / "anh_sang.csv", [result[0] for _, _, result in data])


def export_report(parent, snapshot, options, emit=None, cancel=None) -> Path:
    """Xuất báo cáo độc lập với tab đang mở, đánh dấu rõ khi xuất dở."""
    if not any(options.get(key) for key in ("current", "channels", "lighting", "dataset")):
        raise ValueError("Chọn ít nhất một phạm vi xuất.")
    folder = Path(tempfile.mkdtemp(prefix="ket_qua_", dir=parent))
    image = snapshot["image"]
    dataset = snapshot.get("dataset")
    manifest = {"schema_version": 1, "status": "in_progress",
                "created_at_utc": datetime.now(timezone.utc).isoformat(), "options": options,
                "image": {"name": snapshot["name"], "path": snapshot["source_path"],
                          "width": image.shape[1], "height": image.shape[0],
                          "rgb_float32_sha256": hashlib.sha256(image.tobytes()).hexdigest()},
                "truth": {"path": snapshot["truth_path"], "provided": snapshot["truth"] is not None},
                "target": snapshot["target"], "thresholds": snapshot["thresholds"], "units": UNITS,
                "metric_conventions": {"empty_pair_iou_dice": 1,
                                       "empty_prediction_precision": "1 if GT empty, otherwise 0",
                                       "empty_gt_recall": 1, "dataset_mean": "arithmetic mean per valid image"},
                "dataset": dataset if options.get("dataset") else None}
    tasks = []
    if options.get("current"):
        tasks.append(("Ảnh hiện tại", lambda: _export_current(folder, image, snapshot["truth"], snapshot["result"])))
    if options.get("channels"):
        for space in core.CHANNELS:
            tasks.append((f"Kênh {space}", lambda space=space: _export_channels(folder / "channels", image, space)))
    if options.get("lighting"):
        tasks.append(("Ánh sáng", lambda: _export_lighting(folder, snapshot)))
    if options.get("dataset") and dataset:
        def dataset_tables():
            write_csv(folder / "tap_anh.csv", dataset["rows"],
                      list(dict.fromkeys(["name", "path", "gt_path", "gt_status"] +
                                         [key for row in dataset["rows"] for key in row])))
            write_csv(folder / "ghep_gt.csv", dataset["records"])
            write_csv(folder / "tong_hop.csv",
                      [{"metric": key, **value} for key, value in dataset["summary"].items()],
                      ["metric", "mean", "count"])
        tasks.append(("Bảng tập ảnh", dataset_tables))
        for row in dataset["rows"]:
            def export_item(row=row):
                loaded, _ = read_stable_image(row["path"], row["source_sha256"])
                truth = None
                if row["gt_status"] == "valid":
                    truth, _ = read_stable_image(row["gt_path"], row["gt_sha256"], mask_shape=loaded.shape[:2])
                result = core._measure(loaded, dataset["target"], row["name"], truth, dataset["thresholds"])
                destination = folder / "dataset" / row["export_id"]
                destination.mkdir(parents=True)
                _export_current(destination, loaded, truth, result)
            tasks.append((row["name"], export_item))
    try:
        write_json(folder / "manifest.json", manifest)
        write_json(folder / "nguong.json", {"image": snapshot["name"], "target": snapshot["target"],
                                          "thresholds": snapshot["thresholds"], "units": UNITS,
                                          "dataset": dataset})
        for index, (label, task) in enumerate(tasks):
            if cancel is not None and cancel.is_set():
                manifest["status"] = "cancelled"
                break
            if emit:
                emit("progress", (index, len(tasks), f"Đang xuất {label}"))
            task()
            if emit:
                emit("progress", (index + 1, len(tasks), f"Đã xuất {label}"))
        else:
            manifest["status"] = "complete"
        manifest["files"] = [str(path.relative_to(folder)) for path in folder.rglob("*") if path.is_file()]
        write_json(folder / "manifest.json", manifest)
    except Exception as error:
        manifest["status"], manifest["error"] = "failed", str(error)
        try:
            write_json(folder / "manifest.json", manifest)
        except OSError:
            pass
        raise OSError(f"Xuất báo cáo thất bại. Thư mục xuất dở {folder}. Chi tiết {error}") from error
    return folder


def export_worker(parent, snapshot, options, messages, cancel):
    """Entry point tiến trình spawn, chỉ gửi dữ liệu nhỏ về tiến trình Tk."""
    def emit(kind, payload):
        messages.put((kind, payload))
    try:
        folder = export_report(parent, snapshot, options, emit, cancel)
    except Exception as error:
        emit("error", str(error))
    else:
        emit("done", str(folder))
