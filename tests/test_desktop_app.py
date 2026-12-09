"""Kiểm thử app Tkinter qua các thao tác và dữ liệu thực."""

import time
import gc
import tkinter as tk

import numpy as np
import pytest

import app as desktop
import color_segmentation as core


@pytest.fixture(scope="module")
def tk_host():
    root = tk.Tk()
    root.withdraw()
    yield root
    root.destroy()


@pytest.fixture
def window(tk_host):
    root = tk.Toplevel(tk_host)
    root.withdraw()
    ui = desktop.ColorApp(root)
    yield ui
    ui.close()
    tk_host.update()
    gc.collect()


def finish(ui):
    deadline = time.monotonic() + 90
    while ui.busy and time.monotonic() < deadline:
        ui.root.update()
        time.sleep(0.02)
    ui.root.update()
    assert not ui.busy


def test_custom_thresholds_reuse_core():
    image = core.synthetic_image()
    thresholds = {"RGB": ((0, 0, 0), (255, 255, 255)),
                  "HSV": ((0, 0, 0), (360, 100, 100))}
    row, _, masks = core._measure(image, "red", "custom", thresholds=thresholds)
    assert row["RGB"] == image.shape[0] * image.shape[1]
    assert row["iou"] == 1
    assert bool(np.min(masks["HSV"]))


def test_startup_preset_and_custom_apply(window):
    finish(window)
    assert window.result[0]["RGB"] == 7020
    window.target.set("Xanh lá")
    window.reset_thresholds()
    finish(window)
    assert window.read_thresholds() == core.TARGET_COLORS["green"]
    for value in window.bounds["RGB"][0]:
        value.set("0")
    for value in window.bounds["RGB"][1]:
        value.set("255")
    window.apply()
    finish(window)
    assert window.result[0]["RGB"] == 67200


@pytest.mark.parametrize("space", ["RGB", "CMY", "CMYK", "HSV"])
def test_channel_views(window, space):
    finish(window)
    window.space.set(space)
    window.tabs.select(window.channel_tab)
    window.refresh_view()
    finish(window)
    assert len(window.channel_table.get_children()) == len(core.CHANNELS[space])
    assert len(window.figures["channels"].axes) >= len(core.CHANNELS[space]) * 2


def test_lighting_and_export(window, tmp_path):
    finish(window)
    window.tabs.select(window.lighting_tab)
    window.refresh_view()
    finish(window)
    assert len(window.lighting_rows) == 4
    assert window.lighting_rows[0]["RGB"] == 0
    folder = window.export(str(tmp_path))
    assert (folder / "mask_RGB.png").is_file()
    assert (folder / "ket_qua_HSV.png").is_file()
    assert (folder / "chi_so.csv").is_file()
    assert (folder / "nguong.json").is_file()
    assert (folder / "anh_sang.png").is_file()
    mask = core.load_image(str(folder / "mask_RGB.png"))[..., 0] >= 0.5
    assert mask.shape == window.result[2]["RGB"].shape
    assert bool(np.min(mask == window.result[2]["RGB"]))


def test_invalid_threshold_keeps_previous_result(window, monkeypatch):
    finish(window)
    previous = window.result
    errors = []
    monkeypatch.setattr(desktop.messagebox, "showerror", lambda *args, **kw: errors.append(args))
    window.bounds["RGB"][0][0].set("abc")
    window.apply()
    assert errors
    assert window.result is previous
    window.bounds["RGB"][0][0].set("300")
    window.apply()
    finish(window)
    assert len(errors) == 2
    assert window.result is previous


def test_image_ground_truth_and_dataset(window, tmp_path, monkeypatch):
    from test_color_segmentation import write_png
    finish(window)
    path = write_png(tmp_path / "ảnh đỏ.png", 3, [255, 0, 0] * 4)
    truth = write_png(tmp_path / "chuẩn.png", 1, [255] * 4)
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **kw: path)
    window.choose_image()
    finish(window)
    assert window.result[0]["RGB"] == 4
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **kw: truth)
    window.choose_truth()
    finish(window)
    assert window.result[0]["RGB_gt_iou"] == 1
    window.clear_truth()
    finish(window)
    assert "RGB_gt_iou" not in window.result[0]
    bad = tmp_path / "hỏng.png"
    bad.write_text("bad")
    monkeypatch.setattr(desktop.filedialog, "askopenfilenames", lambda **kw: (path, str(bad)))
    window.choose_dataset()
    finish(window)
    assert len(window.dataset_rows) == 1
    assert len(window.dataset_errors) == 1
    window.demo()
    finish(window)
    assert window.image.shape == (160, 420, 3)


def test_cancel_save_and_export_channels_dataset(window, tmp_path, monkeypatch):
    from test_color_segmentation import write_png
    finish(window)
    previous = window.result
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **kw: "")
    monkeypatch.setattr(desktop.filedialog, "askopenfilenames", lambda **kw: ())
    window.choose_image()
    window.choose_truth()
    window.choose_dataset()
    assert window.result is previous
    window.tabs.select(window.channel_tab)
    window.refresh_view()
    finish(window)
    path = write_png(tmp_path / "image.png", 3, [255, 0, 0] * 4)
    monkeypatch.setattr(desktop.filedialog, "askopenfilenames", lambda **kw: (path,))
    window.choose_dataset()
    finish(window)
    monkeypatch.setattr(desktop.filedialog, "askdirectory", lambda **kw: str(tmp_path))
    monkeypatch.setattr(window, "ask_export_options", lambda: {
        "current": True, "channels": True, "lighting": False, "dataset": True})
    messages = []
    monkeypatch.setattr(desktop.messagebox, "showinfo", lambda *args, **kw: messages.append(args))
    window.save()
    finish(window)
    assert messages
    folders = list(tmp_path.glob("ket_qua_*"))
    assert len(folders) == 1
    assert (folders[0] / "channels" / "CMYK_channels.png").is_file()
    assert (folders[0] / "tap_anh.csv").is_file()
    monkeypatch.setattr(desktop.filedialog, "askdirectory", lambda **kw: "")
    window.save()
    assert len(messages) == 1


def test_ground_truth_mismatch_and_dataset_invalid_threshold(window, tmp_path, monkeypatch):
    from test_color_segmentation import write_png
    finish(window)
    errors = []
    monkeypatch.setattr(desktop.messagebox, "showerror", lambda *args, **kw: errors.append(args))
    truth = write_png(tmp_path / "truth.png", 1, [255] * 4)
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **kw: truth)
    previous = window.result
    window.choose_truth()
    finish(window)
    assert errors
    assert window.result is previous
    monkeypatch.setattr(desktop.filedialog, "askopenfilenames", lambda **kw: (truth,))
    window.bounds["HSV"][1][1].set("oops")
    window.choose_dataset()
    assert len(errors) == 2
    window.bounds["HSV"][1][1].set("-1")
    window.choose_dataset()
    finish(window)
    assert len(errors) == 3
    assert not window.dataset_rows


def test_gui_only_calls_allowed_image_operations():
    import ast
    from pathlib import Path
    forbidden = {"cvtColor", "inRange", "threshold", "adaptiveThreshold", "convert",
                 "bitwise_and", "bitwise_or", "morphologyEx", "calcHist", "histogram",
                 "rgb2hsv", "hsv2rgb", "asarray"}
    for source in (desktop.__file__, desktop.service.__file__):
        tree = ast.parse(Path(source).read_text(encoding="utf-8"))
        assert not [node.attr for node in ast.walk(tree)
                    if isinstance(node, ast.Attribute) and node.attr in forbidden]


def test_dirty_apply_save_and_metadata(window, tmp_path, monkeypatch):
    import json
    finish(window)
    assert not window.is_dirty()
    window.bounds["RGB"][0][0].set("200")
    assert window.is_dirty()
    assert "cần áp dụng" in window.threshold_status.get()
    assert window.save_button.cget("text") == "Áp dụng và lưu…"
    monkeypatch.setattr(window, "ask_export_options", lambda: {"current": True})
    monkeypatch.setattr(desktop.filedialog, "askdirectory", lambda **kw: str(tmp_path))
    monkeypatch.setattr(desktop.messagebox, "showinfo", lambda *args, **kw: None)
    window.save()
    finish(window)
    assert not window.is_dirty()
    assert window.applied_thresholds["RGB"][0][0] == 200
    data = json.loads((window.last_export / "manifest.json").read_text(encoding="utf-8"))
    assert data["thresholds"]["RGB"][0][0] == 200
    assert data["status"] == "complete"
    opened = []
    monkeypatch.setattr(desktop.os, "startfile", lambda path: opened.append(path))
    window.open_results()
    assert opened == [str(window.last_export)]


def test_preset_gui_roundtrip_and_errors(window, tmp_path, monkeypatch):
    finish(window)
    path = tmp_path / "cấu hình.json"
    monkeypatch.setattr(desktop.simpledialog, "askstring", lambda *args, **kw: "Cấu hình đỏ")
    monkeypatch.setattr(desktop.filedialog, "asksaveasfilename", lambda **kw: str(path))
    window.save_preset()
    assert path.exists()
    window.bounds["RGB"][0][0].set("180")
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **kw: str(path))
    window.load_preset()
    assert window.read_thresholds()["RGB"][0][0] == 150
    assert window.is_dirty()
    window.apply()
    finish(window)
    assert not window.is_dirty()
    path.write_text("{}")
    errors = []
    monkeypatch.setattr(desktop.messagebox, "showerror", lambda *args, **kw: errors.append(args))
    window.load_preset()
    assert errors
    window.bounds["HSV"][0][1].set("NaN")
    window.save_preset()
    assert len(errors) == 2
    monkeypatch.setattr(desktop.filedialog, "askopenfilename", lambda **kw: "")
    window.load_preset()


def test_dataset_gt_progress_and_cancel(window, tmp_path, monkeypatch):
    from test_color_segmentation import write_png
    finish(window)
    truth = tmp_path / "gt"
    truth.mkdir()
    paths = [write_png(tmp_path / f"image{i}.png", 3, [255, 0, 0] * 4) for i in range(3)]
    for index in range(3):
        write_png(truth / f"image{index}.png", 1, [255] * 4)
    monkeypatch.setattr(desktop.filedialog, "askdirectory", lambda **kw: str(truth))
    window.choose_dataset_truth()
    monkeypatch.setattr(desktop.filedialog, "askopenfilenames", lambda **kw: paths)
    window.choose_dataset()
    finish(window)
    assert window.dataset_data["summary"]["RGB_gt_iou"]["count"] == 3
    assert len(window.dataset_summary.get_children()) == 12
    assert all(row["gt_status"] == "valid" for row in window.dataset_rows)
    window.clear_dataset_truth()
    assert window.dataset_gt_folder is None
    window.choose_dataset()
    window.cancel_dataset()
    finish(window)
    assert window.dataset_data["cancelled"]
    assert any(record["state"] == "cancelled" for record in window.dataset_data["records"])
    window.choose_dataset()
    finish(window)
    assert not window.dataset_data["cancelled"]
    assert len(window.dataset_rows) == 3


def test_close_during_job_and_switch_tabs(window):
    import threading
    finish(window)
    release = threading.Event()
    called = []
    window._run("wait", lambda: release.wait(2), lambda value: called.append(value))
    window.tabs.select(window.channel_tab)
    window.root.update()
    window.refresh_view()
    window.close()
    release.set()
    assert window.closed
    assert window.cancel_event.is_set()
    window._receive("done", 1)
    assert called == []


def test_export_error_and_open_folder_error(window, tmp_path, monkeypatch):
    finish(window)
    errors, messages = [], []
    monkeypatch.setattr(desktop.messagebox, "showerror", lambda *args, **kw: errors.append(args))
    monkeypatch.setattr(desktop.messagebox, "showinfo", lambda *args, **kw: messages.append(args))
    window.open_results()
    assert messages
    window.last_export = tmp_path
    def fail(path):
        raise OSError("missing")
    monkeypatch.setattr(desktop.os, "startfile", fail)
    window.open_results()
    assert errors
    monkeypatch.setattr(window, "ask_export_options", lambda: None)
    window.save()
    assert not window.busy
    window._start_export(str(tmp_path / "missing"), {"current": True})
    finish(window)
    assert len(errors) == 2


@pytest.mark.parametrize("width,height,scaling", [(1366, 768, 1.25), (1920, 1080, 1.5)])
def test_layout_requested_sizes(window, width, height, scaling):
    finish(window)
    previous = window.root.tk.call("tk", "scaling")
    window.root.tk.call("tk", "scaling", scaling)
    window.root.geometry(f"{width}x{height}")
    window.root.update_idletasks()
    assert window.tabs.winfo_width() > 500
    assert window.save_button.winfo_width() > 50
    window.root.tk.call("tk", "scaling", previous)


def test_export_options_dialog(window, monkeypatch):
    finish(window)
    errors = []
    monkeypatch.setattr(desktop.messagebox, "showerror", lambda *args, **kw: errors.append(args))

    def choose():
        dialog = next(child for child in window.root.winfo_children() if isinstance(child, tk.Toplevel))
        panel = dialog.winfo_children()[0]
        checks = [child for child in panel.winfo_children() if isinstance(child, desktop.ttk.Checkbutton)]
        buttons = [child for child in panel.winfo_children() if isinstance(child, desktop.ttk.Button)]
        for check in checks[:3]:
            check.invoke()
        buttons[0].invoke()
        assert errors
        checks[0].invoke()
        buttons[0].invoke()

    window.root.after(50, choose)
    options = window.ask_export_options()
    assert options == {"current": True, "channels": False, "lighting": False, "dataset": False}


def test_export_options_cancel(window):
    finish(window)
    def cancel():
        dialog = next(child for child in window.root.winfo_children() if isinstance(child, tk.Toplevel))
        dialog.destroy()
    window.root.after(50, cancel)
    assert window.ask_export_options() is None


def test_process_launch_failure_restores_controls(window, tmp_path, monkeypatch):
    finish(window)
    errors = []
    monkeypatch.setattr(desktop.messagebox, "showerror", lambda *args, **kw: errors.append(args))
    import multiprocessing.process
    def fail(process):
        raise OSError("spawn failed")
    monkeypatch.setattr(multiprocessing.process.BaseProcess, "start", fail)
    window._start_export(str(tmp_path), {"current": True})
    assert errors
    assert not window.busy
    assert window.export_messages is None


def test_main_entrypoint(monkeypatch):
    # Đóng root và lịch poll sau khi xác nhận kết quả khởi động.
    original = desktop.ColorApp
    instances = []
    def create(root):
        ui = original(root)
        finish(ui)
        instances.append(ui)
        ui.close()
    monkeypatch.setattr(desktop, "ColorApp", create)
    monkeypatch.setattr(desktop.tk.Tk, "mainloop", lambda root: None)
    desktop.main()
    assert instances[0].closed
