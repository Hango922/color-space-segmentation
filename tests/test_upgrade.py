"""Các yêu cầu nâng cấp được kiểm tra trước khi triển khai."""

import json
import queue
import threading

import numpy as np
import pytest

import app_services as service
import color_segmentation as core
from test_color_segmentation import write_png


@pytest.mark.parametrize("target", core.TARGET_COLORS)
def test_preset_round_trip(tmp_path, target):
    path = tmp_path / "ngưỡng.json"
    service.save_preset(path, "Màu của tôi", target, core.TARGET_COLORS[target])
    config = service.load_preset(path)
    assert config["thresholds"] == core.TARGET_COLORS[target]
    assert config["target"] == target
    assert config["name"] == "Màu của tôi"


@pytest.mark.parametrize("bad", ["", "abc", "nan", "inf", "-1", "256"])
def test_invalid_threshold_names_channel(bad):
    bounds = {key: [list(part) for part in value] for key, value in core.TARGET_COLORS["red"].items()}
    bounds["RGB"][0][0] = bad
    with pytest.raises(ValueError, match="RGB.*R"):
        service.validate_thresholds(bounds, allow_text=True)


def test_dataset_ground_truth_and_cancel(tmp_path):
    gt = tmp_path / "gt"
    gt.mkdir()
    paths = [write_png(tmp_path / f"ảnh{i}.png", 3, [255, 0, 0] * 4) for i in range(3)]
    write_png(gt / "ảnh0.png", 1, [255] * 4)
    write_png(gt / "ảnh1.png", 1, [128] * 4)
    pairs = service.pair_dataset(paths, str(gt))
    data = service.process_dataset(pairs, "red", core.TARGET_COLORS["red"])
    assert len(data["rows"]) == 3
    assert len(data["errors"]) == 2
    assert data["summary"]["RGB_gt_iou"] == {"mean": 1.0, "count": 1}
    assert data["summary"]["iou"]["count"] == 3
    stop = threading.Event()

    def progress(kind, value):
        if kind == "row":
            stop.set()

    partial = service.process_dataset(pairs, "red", core.TARGET_COLORS["red"], progress, stop)
    assert partial["cancelled"]
    assert len(partial["rows"]) == 1


def test_ambiguous_stems_and_output_names(tmp_path):
    paths = []
    for sub in ("a", "b"):
        directory = tmp_path / sub
        directory.mkdir()
        paths.append(write_png(directory / "ảnh.png", 3, [255, 0, 0] * 4))
    pairs = service.pair_dataset(paths, str(tmp_path))
    assert all(pair["gt_status"] == "ambiguous" for pair in pairs)
    assert pairs[0]["export_id"] != pairs[1]["export_id"]


def test_export_without_visiting_tabs(tmp_path):
    image = core.synthetic_image()
    thresholds = core.TARGET_COLORS["red"]
    result = core._measure(image, "red", "demo", thresholds=thresholds)
    snapshot = service.make_snapshot(image, "demo", None, None, None, "red", thresholds, result)
    folder = service.export_report(tmp_path, snapshot, {"current": True, "channels": True, "lighting": True, "dataset": False})
    for space in core.CHANNELS:
        assert (folder / "channels" / f"{space}_statistics.csv").exists()
        assert (folder / "channels" / f"{space}_histograms.png").exists()
    mask = core.load_image(str(folder / "mask_RGB.png"))[..., 0] > 0
    assert bool(np.min(mask == result[2]["RGB"]))
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["status"] == "complete"
    assert manifest["image"]["width"] == 420


@pytest.mark.parametrize("change", [
    {"schema_version": 2}, {"schema_version": True}, {"name": ""},
    {"name": 12}, {"target": "purple"}, {"target": []}, {"units": {}},
    {"thresholds": {}}, {"thresholds": {"RGB": [], "HSV": []}},
])
def test_bad_preset_schema(tmp_path, change):
    path = tmp_path / "config.json"
    service.save_preset(path, "test", "red", core.TARGET_COLORS["red"])
    data = json.loads(path.read_text(encoding="utf-8"))
    data.update(change)
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError):
        service.load_preset(path)


@pytest.mark.parametrize("data", ["{", "[]", "{}", '{"schema_version": 1}'])
def test_malformed_config(tmp_path, data):
    path = tmp_path / "bad.json"
    path.write_text(data)
    with pytest.raises(ValueError):
        service.load_preset(path)


@pytest.mark.parametrize("name,target", [("", "red"), ("test", "pink")])
def test_save_preset_invalid_name_target(tmp_path, name, target):
    with pytest.raises(ValueError):
        service.save_preset(tmp_path / "bad.json", name, target, core.TARGET_COLORS["red"])


def test_threshold_schema_and_order():
    for bad in (None, [], {}, {"RGB": []}, {"RGB": [[], []], "HSV": [[], []]}):
        with pytest.raises(ValueError):
            service.validate_thresholds(bad)
    data = {"RGB": ((False, 0, 0), (255, 255, 255)), "HSV": ((340, 90, 0), (20, 10, 100))}
    with pytest.raises(ValueError, match="RGB.*R"):
        service.validate_thresholds(data)
    data["RGB"] = ((0, 0, 0), (255, 255, 255))
    with pytest.raises(ValueError, match="HSV.*S"):
        service.validate_thresholds(data)
    data["HSV"] = ((340, 0, 0), (20, 100, 100))
    assert service.validate_thresholds(data)["HSV"][0][0] == 340
    data["RGB"] = ((10 ** 1000, 0, 0), (255, 255, 255))
    with pytest.raises(ValueError):
        service.validate_thresholds(data)


def test_atomic_preset_failure_preserves_previous(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text("old")
    def fail(*args):
        raise PermissionError("locked")
    monkeypatch.setattr(service.os, "replace", fail)
    with pytest.raises(PermissionError):
        service.save_preset(path, "test", "red", core.TARGET_COLORS["red"])
    assert path.read_text() == "old"
    assert list(tmp_path.glob("*.tmp")) == []


def test_all_failed_dataset_and_cancel_before_first(tmp_path):
    broken = tmp_path / "broken.png"
    broken.write_bytes(b"invalid")
    pairs = service.pair_dataset([str(broken)] * 2)
    assert len(pairs) == 1
    data = service.process_dataset(pairs, "red", core.TARGET_COLORS["red"])
    assert data["rows"] == []
    assert data["summary"] == {}
    assert data["records"][0]["state"] == "failed"
    assert not data["cancelled"]
    event = threading.Event()
    event.set()
    data = service.process_dataset(pairs, "red", core.TARGET_COLORS["red"], cancel=event)
    assert data["cancelled"]
    assert data["records"][0]["state"] == "cancelled"


def test_wrong_gt_size_keeps_image_result(tmp_path):
    gt = tmp_path / "gt"
    gt.mkdir()
    image = write_png(tmp_path / "source.png", 3, [255, 0, 0] * 4)
    write_png(gt / "source.png", 1, [255], width=1, height=1)
    data = service.process_dataset(service.pair_dataset([image], str(gt)), "red", core.TARGET_COLORS["red"])
    assert data["rows"][0]["RGB"] == 4
    assert data["rows"][0]["gt_status"] == "invalid"
    assert "RGB_gt_iou" not in data["summary"]


@pytest.mark.parametrize("width,height", [(1, 1), (3, 7), (29, 57), (101, 67), (127, 83)])
def test_exact_export_odd_sizes_and_pixel_values(tmp_path, width, height):
    image = np.zeros((height, width, 3), dtype=np.float32)
    image[:] = (0.5, 0.25, 1)
    image[::2, ::2] = (1, 0, 0)
    path = tmp_path / "image.png"
    service.save_exact_image(path, image)
    actual = core.to_uint8(core.load_image(str(path)))
    assert actual.shape == image.shape
    assert bool(np.min(actual == core.to_uint8(image)))
    for mask in (image[..., 1] == 0, np.zeros((height, width), dtype=bool), np.ones((height, width), dtype=bool)):
        service.save_exact_image(path, mask)
        actual = core.load_image(str(path))
        assert bool(np.min(actual[..., 0] == mask))


def small_snapshot():
    image = np.zeros((2, 2, 3), dtype=np.float32)
    image[..., 0] = 1
    truth = np.ones((2, 2), dtype=bool)
    bounds = core.TARGET_COLORS["red"]
    result = core._measure(image, "red", "sample", truth, bounds)
    return service.make_snapshot(image, "sample", "source.png", truth, "truth.png", "red", bounds, result)


def test_export_truth_and_dataset_mapping(tmp_path):
    gt = tmp_path / "gt"
    gt.mkdir()
    image = write_png(tmp_path / "source.png", 3, [255, 0, 0] * 4)
    write_png(gt / "source.png", 1, [255] * 4)
    data = service.process_dataset(service.pair_dataset([image], str(gt)), "red", core.TARGET_COLORS["red"])
    snapshot = small_snapshot()
    snapshot["dataset"] = data
    folder = service.export_report(tmp_path, snapshot, {"current": True, "dataset": True})
    assert (folder / "mask_chuan.png").exists()
    assert (folder / "tong_hop.csv").exists()
    assert (folder / "ghep_gt.csv").exists()
    assert (folder / "dataset" / data["rows"][0]["export_id"] / "mask_chuan.png").exists()
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["dataset"]["records"][0]["gt_sha256"]


def test_export_cancel_and_empty_scope(tmp_path):
    with pytest.raises(ValueError, match="phạm vi"):
        service.export_report(tmp_path, small_snapshot(), {})
    event = threading.Event()
    event.set()
    folder = service.export_report(tmp_path, small_snapshot(), {"current": True}, cancel=event)
    assert json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["status"] == "cancelled"


def test_export_failure_manifest(tmp_path, monkeypatch):
    def fail(*args):
        raise PermissionError("disk full")
    monkeypatch.setattr(service, "save_exact_image", fail)
    with pytest.raises(OSError, match="disk full"):
        service.export_report(tmp_path, small_snapshot(), {"current": True})
    folder = next(tmp_path.glob("ket_qua_*"))
    assert json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["status"] == "failed"


def test_source_changed_after_dataset(tmp_path):
    path = write_png(tmp_path / "source.png", 3, [255, 0, 0] * 4)
    data = service.process_dataset(service.pair_dataset([path]), "red", core.TARGET_COLORS["red"])
    write_png(tmp_path / "source.png", 3, [0, 255, 0] * 4)
    snapshot = small_snapshot()
    snapshot["dataset"] = data
    with pytest.raises(OSError, match="đã thay đổi"):
        service.export_report(tmp_path, snapshot, {"dataset": True})


def test_source_changed_during_read(tmp_path, monkeypatch):
    path = write_png(tmp_path / "source.png", 3, [255, 0, 0] * 4)
    hashes = iter(["before", "after"])
    monkeypatch.setattr(service, "file_hash", lambda path: next(hashes))
    with pytest.raises(ValueError, match="trong lúc đọc"):
        service.read_stable_image(path)


def test_export_worker_failure_and_success(tmp_path):
    messages = queue.Queue()
    service.export_worker(tmp_path, small_snapshot(), {}, messages, threading.Event())
    assert messages.get()[0] == "error"
    service.export_worker(tmp_path, small_snapshot(), {"current": True}, messages, threading.Event())
    events = []
    while not messages.empty():
        events.append(messages.get())
    assert events[-1][0] == "done"
    assert events[0][0] == "progress"
