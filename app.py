"""Giao diện desktop cho bài tập mô hình màu.

Tkinter và Matplotlib chỉ xây dựng giao diện, vẽ và lưu hình.
Mọi phép xử lý ảnh gọi công thức NumPy trong color_segmentation.py.
"""

import multiprocessing
import os
from pathlib import Path
import queue
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import color_segmentation as core
import app_services as service


TARGETS = {"Đỏ": "red", "Xanh lá": "green", "Xanh dương": "blue", "Vàng": "yellow"}
IMAGE_TYPES = [("Ảnh", "*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp"), ("Tất cả", "*.*")]
TABLE_COLUMNS = ("name", "RGB", "RGB_percent", "HSV", "HSV_percent", "iou", "dice")
TABLE_LABELS = ("Ảnh / điều kiện", "RGB pixel", "RGB %", "HSV pixel", "HSV %", "IoU RGB–HSV", "Dice RGB–HSV")
DATASET_COLUMNS = ("name", "gt_path", "gt_status", "state") + TABLE_COLUMNS[1:] + service.METRICS[6:]
DATASET_LABELS = ("Ảnh", "Mask chuẩn", "Tình trạng GT", "Xử lý") + TABLE_LABELS[1:] + (
    "Precision RGB GT", "Recall RGB GT", "IoU RGB GT", "Precision HSV GT", "Recall HSV GT", "IoU HSV GT")


class ColorApp:
    """Điều phối tác vụ nền và hiển thị kết quả trên luồng Tk."""

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        root.title("Phân tích màu • RGB / CMY / CMYK / HSV")
        width = min(1380, root.winfo_screenwidth() - 60)
        height = min(900, root.winfo_screenheight() - 90)
        root.geometry(f"{width}x{height}+20+20")
        root.minsize(min(1100, width), min(700, height))
        root.configure(bg="#eef2f6")
        self.busy = False
        self.closed = False
        self.messages = queue.Queue()
        self.cancel_event = threading.Event()
        self.job_done = None
        self.export_process = None
        self.export_messages = None
        self.export_cancel = None
        self.export_exit_checks = 0
        self.last_export = None
        self.controls = []
        self.image = core.synthetic_image()
        self.name = "Ảnh mẫu · 7 màu và gradient"
        self.truth = None
        self.image_path = None
        self.truth_path = None
        self.result = None
        self.applied_thresholds = None
        self.applied_target = "red"
        self.channel_cache = {}
        self.lighting_rows = []
        self.dataset_rows = []
        self.dataset_errors = []
        self.dataset_thresholds = None
        self.dataset_data = None
        self.dataset_pairs = []
        self.dataset_gt_folder = None
        self.loading_config = False
        self.force_pending = False
        self.figures = {}
        self.canvases = {}
        self.bounds = {}
        self.target = tk.StringVar(value="Đỏ")
        self.space = tk.StringVar(value="RGB")
        self.status = tk.StringVar(value="Đang chuẩn bị ảnh mẫu…")
        self.source_label = tk.StringVar(value=self.name)
        self.truth_label = tk.StringVar(value="Chọn mask chuẩn đen/trắng cùng kích thước ảnh.")
        self.summary = tk.StringVar()
        self.threshold_status = tk.StringVar(value="Đang chuẩn bị ngưỡng…")
        self.dataset_gt_label = tk.StringVar(value="Chưa chọn thư mục mask chuẩn")
        self._style()
        self._build()
        for bounds in self.bounds.values():
            for part in bounds:
                for value in part:
                    value.trace_add("write", self._threshold_changed)
        self.target.trace_add("write", self._threshold_changed)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.poll_id = root.after(60, self._poll)
        self.reset_thresholds()

    def _style(self) -> None:
        style = ttk.Style(self.root)
        style.theme_use("clam")
        style.configure(".", font=("Segoe UI", 10), foreground="#183047")
        style.configure("TFrame", background="#eef2f6")
        style.configure("TLabel", background="#eef2f6")
        style.configure("Title.TLabel", font=("Segoe UI", 22, "bold"))
        style.configure("Section.TLabel", font=("Segoe UI", 11, "bold"))
        style.configure("TButton", padding=(12, 8))
        style.configure("Accent.TButton", background="#087f8c", foreground="white")
        style.map("Accent.TButton", background=[("active", "#096975"), ("disabled", "#9cabb5")])
        style.configure("TNotebook.Tab", padding=(16, 10))
        style.configure("Treeview", rowheight=29, background="white", fieldbackground="white")
        style.configure("Treeview.Heading", font=("Segoe UI", 9, "bold"), padding=6)

    def _button(self, parent, text, command, accent=False):
        button = ttk.Button(parent, text=text, command=command,
                            style="Accent.TButton" if accent else "TButton")
        self.controls.append((button, "normal"))
        return button

    def _combo(self, parent, variable, values, command):
        combo = ttk.Combobox(parent, textvariable=variable, values=values, state="readonly")
        combo.bind("<<ComboboxSelected>>", command)
        self.controls.append((combo, "readonly"))
        return combo

    def _build(self) -> None:
        header = ttk.Frame(self.root, padding=(24, 18, 24, 12))
        header.pack(fill="x")
        ttk.Label(header, text="Phân tích màu", style="Title.TLabel").pack(side="left")
        ttk.Label(header, text="RGB  /  CMY  /  CMYK  /  HSV",
                  foreground="#52677e").pack(side="left", padx=24, pady=(8, 0))
        self.save_button = self._button(header, "Lưu kết quả", self.save, True)
        self.save_button.pack(side="right")
        self.open_button = self._button(header, "Mở kết quả", self.open_results)
        self.open_button.pack(side="right", padx=5)
        body = ttk.Frame(self.root, padding=(20, 0, 20, 10))
        body.pack(fill="both", expand=True)
        sidebar_host = ttk.Frame(body, width=280, padding=(0, 8, 12, 0))
        sidebar_host.pack(side="left", fill="y")
        sidebar_host.pack_propagate(False)
        sidebar_canvas = tk.Canvas(sidebar_host, bg="#eef2f6", highlightthickness=0, width=245)
        sidebar_scroll = ttk.Scrollbar(sidebar_host, command=sidebar_canvas.yview)
        sidebar_scroll.pack(side="right", fill="y")
        sidebar_canvas.pack(side="left", fill="both", expand=True)
        sidebar_canvas.configure(yscrollcommand=sidebar_scroll.set)
        sidebar = ttk.Frame(sidebar_canvas)
        sidebar_id = sidebar_canvas.create_window((0, 0), window=sidebar, anchor="nw")
        sidebar.bind("<Configure>", lambda event: sidebar_canvas.configure(scrollregion=sidebar_canvas.bbox("all")))
        sidebar_canvas.bind("<Configure>", lambda event: sidebar_canvas.itemconfigure(sidebar_id, width=event.width))
        self._button(sidebar, "Chọn ảnh từ máy", self.choose_image, True).pack(fill="x")
        self._button(sidebar, "Dùng ảnh mẫu", self.demo).pack(fill="x", pady=(6, 10))
        ttk.Label(sidebar, textvariable=self.source_label, wraplength=242,
                  foreground="#52677e").pack(fill="x", pady=(0, 12))
        ttk.Label(sidebar, text="Màu mục tiêu", style="Section.TLabel").pack(anchor="w")
        self._combo(sidebar, self.target, list(TARGETS),
                    lambda event: self.reset_thresholds()).pack(fill="x", pady=(5, 8))
        for space, labels, limits in (
            ("RGB", ("R", "G", "B"), (255, 255, 255)),
            ("HSV", ("H°", "S%", "V%"), (360, 100, 100)),
        ):
            frame = ttk.LabelFrame(sidebar, text=f"Ngưỡng {space}", padding=9)
            frame.pack(fill="x", pady=5)
            ttk.Label(frame, text="Kênh").grid(row=0, column=0, padx=4)
            ttk.Label(frame, text="Từ").grid(row=0, column=1)
            ttk.Label(frame, text="Đến").grid(row=0, column=2)
            lower = [tk.StringVar() for _ in range(3)]
            upper = [tk.StringVar() for _ in range(3)]
            self.bounds[space] = (lower, upper)
            for index, label in enumerate(labels):
                ttk.Label(frame, text=label).grid(row=index + 1, column=0, padx=4, pady=5)
                for column, values in enumerate((lower, upper), 1):
                    entry = ttk.Spinbox(frame, textvariable=values[index], from_=0,
                                        to=limits[index], width=7, increment=1)
                    entry.grid(row=index + 1, column=column, padx=3, pady=5)
                    entry.bind("<Return>", lambda event: self.apply())
                    self.controls.append((entry, "normal"))
        ttk.Label(sidebar, text="Hue đi qua 0° khi Từ > Đến.\nVí dụ màu đỏ từ 340° đến 20°.",
                  wraplength=240, foreground="#52677e").pack(fill="x", pady=7)
        self._button(sidebar, "Áp dụng ngưỡng", self.apply, True).pack(fill="x", pady=3)
        self._button(sidebar, "Khôi phục ngưỡng màu", self.reset_thresholds).pack(fill="x", pady=3)
        ttk.Label(sidebar, textvariable=self.threshold_status, wraplength=240,
                  foreground="#9a5420").pack(fill="x", pady=5)
        self._button(sidebar, "Lưu bộ ngưỡng…", self.save_preset).pack(fill="x", pady=3)
        self._button(sidebar, "Nạp bộ ngưỡng…", self.load_preset).pack(fill="x", pady=3)
        ttk.Separator(sidebar).pack(fill="x", pady=10)
        self._button(sidebar, "Chọn mask chuẩn (GT)", self.choose_truth).pack(fill="x")
        self._button(sidebar, "Bỏ mask chuẩn", self.clear_truth).pack(fill="x", pady=3)
        ttk.Label(sidebar, textvariable=self.truth_label, wraplength=240,
                  foreground="#52677e").pack(fill="x", pady=5)

        self.tabs = ttk.Notebook(body)
        self.tabs.pack(side="left", fill="both", expand=True)
        self.segment_tab = ttk.Frame(self.tabs, padding=12)
        self.channel_tab = ttk.Frame(self.tabs, padding=12)
        self.lighting_tab = ttk.Frame(self.tabs, padding=12)
        self.dataset_tab = ttk.Frame(self.tabs, padding=12)
        for frame, label in ((self.segment_tab, "Phân đoạn"), (self.channel_tab, "Kênh màu"),
                             (self.lighting_tab, "Ánh sáng"), (self.dataset_tab, "Tập ảnh")):
            self.tabs.add(frame, text=label)
        self._figure(self.segment_tab, "segmentation")
        ttk.Label(self.segment_tab, textvariable=self.summary, justify="left",
                  wraplength=840, padding=(8, 10)).pack(fill="x")
        self.metrics = self._table(self.segment_tab,
                                   ("space", "pixels", "percent", "precision", "recall", "gt_iou"),
                                   ("Mô hình", "Pixel chọn", "Diện tích %", "Precision GT", "Recall GT", "IoU GT"), 2)
        channel_bar = ttk.Frame(self.channel_tab)
        channel_bar.pack(fill="x", pady=(0, 8))
        ttk.Label(channel_bar, text="Mô hình màu").pack(side="left", padx=(0, 10))
        self._combo(channel_bar, self.space, list(core.CHANNELS),
                    lambda event: self.refresh_view()).pack(side="left")
        self._figure(self.channel_tab, "channels")
        self.channel_table = self._table(self.channel_tab, ("channel", "min", "max", "mean", "std"),
                                        ("Kênh / thang đo", "Min", "Max", "Mean", "Std"), 4)
        ttk.Label(self.lighting_tab, text="Giữ cùng ngưỡng đã áp dụng cho mọi điều kiện sáng.",
                  padding=(4, 3)).pack(fill="x")
        self._figure(self.lighting_tab, "lighting")
        self.lighting_table = self._table(self.lighting_tab, TABLE_COLUMNS, TABLE_LABELS, 4)
        bar = ttk.Frame(self.dataset_tab)
        bar.pack(fill="x", pady=(2, 12))
        self._button(bar, "Chọn nhiều ảnh để so sánh", self.choose_dataset, True).pack(side="left")
        self.cancel_button = ttk.Button(bar, text="Hủy giữa hai ảnh", command=self.cancel_dataset, state="disabled")
        self.cancel_button.pack(side="left", padx=8)
        gt_bar = ttk.Frame(self.dataset_tab)
        gt_bar.pack(fill="x")
        self._button(gt_bar, "Thư mục GT…", self.choose_dataset_truth).pack(side="left")
        self._button(gt_bar, "Bỏ thư mục GT", self.clear_dataset_truth).pack(side="left", padx=5)
        ttk.Label(self.dataset_tab, textvariable=self.dataset_gt_label, wraplength=820).pack(fill="x", pady=5)
        self.dataset_note = tk.StringVar(value="Chọn các ảnh cùng màu mục tiêu. Kết quả dùng ngưỡng trong bảng điều khiển.")
        ttk.Label(self.dataset_tab, textvariable=self.dataset_note, wraplength=820,
                  padding=(0, 6)).pack(fill="x")
        self.dataset_table = self._table(self.dataset_tab, DATASET_COLUMNS, DATASET_LABELS, 9)
        self.dataset_summary = self._table(self.dataset_tab, ("metric", "mean", "count"),
                                          ("Chỉ số trung bình theo ảnh", "Trung bình", "Số ảnh hợp lệ"), 4)
        self.dataset_log = tk.Text(self.dataset_tab, height=3, wrap="word", state="disabled",
                                   bg="#eef2f6", fg="#9a3a25", relief="flat", font=("Segoe UI", 10))
        self.dataset_log.pack(fill="both", expand=True, pady=10)
        self.tabs.bind("<<NotebookTabChanged>>", lambda event: self.refresh_view())
        footer = ttk.Frame(self.root, padding=(24, 4, 24, 12))
        footer.pack(fill="x")
        self.progress = ttk.Progressbar(footer, mode="indeterminate", length=120)
        self.progress.pack(side="right", padx=(14, 0))
        ttk.Label(footer, textvariable=self.status).pack(side="left")
        # Dành chỗ cho bảng và trạng thái trước khi phân bổ phần co giãn cho ảnh.
        footer.pack_configure(side="bottom", before=body)
        segment_canvas = self.canvases["segmentation"].get_tk_widget()
        segment_canvas.pack_forget()
        for child in reversed(self.segment_tab.winfo_children()):
            if child is not segment_canvas:
                child.pack_forget()
                child.pack(side="bottom", fill="x")
        segment_canvas.pack(fill="both", expand=True)
        for key, table in (("channels", self.channel_table), ("lighting", self.lighting_table)):
            canvas = self.canvases[key].get_tk_widget()
            canvas.pack_forget()
            table.master.pack_configure(side="bottom")
            canvas.pack(fill="both", expand=True)
        self.dataset_table.master.pack_forget()
        self.dataset_log.pack_configure(side="bottom", fill="x", expand=False)
        self.dataset_summary.master.pack_configure(side="bottom")
        self.dataset_table.master.pack(fill="both", expand=True, pady=5)

    def _figure(self, parent, key) -> None:
        figure = Figure(figsize=(9, 5), dpi=100, facecolor="white", layout="constrained")
        canvas = FigureCanvasTkAgg(figure, master=parent)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        self.figures[key], self.canvases[key] = figure, canvas

    def _table(self, parent, columns, labels, height):
        frame = ttk.Frame(parent)
        frame.pack(fill="x", pady=5)
        table = ttk.Treeview(frame, columns=columns, show="headings", height=height)
        scroll = ttk.Scrollbar(frame, orient="horizontal", command=table.xview)
        vertical = ttk.Scrollbar(frame, orient="vertical", command=table.yview)
        table.configure(xscrollcommand=scroll.set, yscrollcommand=vertical.set)
        table.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        scroll.grid(row=1, column=0, sticky="ew")
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        for column, label in zip(columns, labels):
            table.heading(column, text=label)
            table.column(column, width=130, minwidth=90, anchor="center")
        return table

    def _fill_table(self, table, rows) -> None:
        table.delete(*table.get_children())
        for row in rows:
            values = [f"{value:.4f}" if isinstance(value, float) else value for value in row]
            table.insert("", "end", values=values)

    def _begin_job(self, label, done) -> None:
        self.busy = True
        self.job_done = done
        self.status.set(label)
        for control, _ in self.controls:
            control.configure(state="disabled")
        self.progress.configure(mode="indeterminate")
        self.progress.start(12)

    def _run(self, label, work, done) -> None:
        if self.busy or self.closed:
            return
        self._begin_job(label, done)
        messages = self.messages

        def worker():
            try:
                value = work()
            except Exception as error:
                messages.put(("error", str(error)))
            else:
                messages.put(("done", value))

        threading.Thread(target=worker, daemon=True).start()

    def _poll(self) -> None:
        sources = [self.messages]
        if self.export_messages is not None:
            sources.append(self.export_messages)
        for source in sources:
            for _ in range(32):
                try:
                    kind, value = source.get_nowait()
                except queue.Empty:
                    break
                self._receive(kind, value)
                if kind in ("done", "error"):
                    break
        if self.export_process is not None and not self.export_process.is_alive():
            self.export_exit_checks += 1
            # Đợi queue nhận thông báo cuối từ feeder của tiến trình con.
            if self.export_exit_checks >= 10 and self.busy:
                self._receive("error", "Tiến trình xuất đã dừng đột ngột. Kiểm tra thư mục ket_qua_ và manifest.json.")
        if not self.closed:
            self.poll_id = self.root.after(60, self._poll)

    def _receive(self, kind, value) -> None:
        if self.closed:
            return
        if kind == "progress":
            completed, total, label = value
            self.progress.stop()
            self.progress.configure(mode="determinate", maximum=max(1, total), value=completed)
            self.status.set(label)
            return
        if kind == "row":
            self._show_dataset_row(value)
            return
        done = self.job_done
        self.job_done = None
        self.busy = False
        self.progress.stop()
        self.cancel_button.configure(state="disabled")
        for control, state in self.controls:
            control.configure(state=state)
        if self.export_process is not None:
            self.export_process.join(timeout=0.1)
            self.export_process = None
            self.export_messages.close()
            self.export_messages = None
        if kind == "error":
            self._error(value)
        elif done is not None:
            try:
                done(value)
            except Exception as error:
                self._error(error)
        self._threshold_changed()

    def _error(self, error) -> None:
        self.status.set("Thao tác gặp lỗi. Kiểm tra dữ liệu và thử lại.")
        messagebox.showerror("Kiểm tra dữ liệu", str(error), parent=self.root)

    def read_thresholds(self) -> dict:
        values = {space: tuple(tuple(value.get() for value in bound) for bound in bounds)
                  for space, bounds in self.bounds.items()}
        return service.validate_thresholds(values, allow_text=True)

    def is_dirty(self) -> bool:
        if self.result is None:
            return False
        try:
            return (self.force_pending or self.read_thresholds() != self.applied_thresholds
                    or TARGETS[self.target.get()] != self.applied_target)
        except ValueError:
            return True

    def _threshold_changed(self, *args) -> None:
        if self.loading_config or self.closed:
            return
        dirty = self.is_dirty()
        self.threshold_status.set("Đã sửa ngưỡng, cần áp dụng" if dirty else "Ngưỡng đã được áp dụng")
        self.save_button.configure(text="Áp dụng và lưu…" if dirty else "Lưu kết quả…")

    def save_preset(self) -> None:
        try:
            thresholds = self.read_thresholds()
            name = simpledialog.askstring("Tên bộ ngưỡng", "Nhập tên cấu hình", parent=self.root)
            if not name:
                return
            path = filedialog.asksaveasfilename(parent=self.root, title="Lưu bộ ngưỡng", defaultextension=".json",
                                                filetypes=[("JSON", "*.json")])
            if path:
                service.save_preset(Path(path), name, TARGETS[self.target.get()], thresholds)
                self.status.set(f"Đã lưu bộ ngưỡng {name}")
        except (OSError, ValueError) as error:
            self._error(error)

    def load_preset(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, title="Nạp bộ ngưỡng", filetypes=[("JSON", "*.json")])
        if not path:
            return
        try:
            config = service.load_preset(Path(path))
        except (OSError, ValueError) as error:
            self._error(error)
            return
        self.loading_config = True
        self.target.set(next(label for label, key in TARGETS.items() if key == config["target"]))
        for space, bounds in config["thresholds"].items():
            for variables, values in zip(self.bounds[space], bounds):
                for variable, value in zip(variables, values):
                    variable.set(str(value))
        self.loading_config = False
        self.force_pending = True
        self._threshold_changed()
        self.status.set(f"Đã nạp {config['name']}. Bấm Áp dụng ngưỡng để xử lý.")

    def reset_thresholds(self) -> None:
        if self.busy:
            return
        for space, bounds in core.TARGET_COLORS[TARGETS[self.target.get()]].items():
            for variables, values in zip(self.bounds[space], bounds):
                for variable, value in zip(variables, values):
                    variable.set(str(value))
        self.apply()

    def apply(self) -> None:
        self._process(self.image, self.name, self.truth)

    def _process(self, image, name, truth, on_success=None) -> None:
        if self.busy:
            return
        try:
            thresholds = self.read_thresholds()
        except ValueError as error:
            self._error(error)
            return
        target = TARGETS[self.target.get()]
        image_path = os.path.abspath(image) if isinstance(image, str) else self.image_path if image is self.image else None
        truth_path = os.path.abspath(truth) if isinstance(truth, str) else self.truth_path if truth is self.truth else None

        def work():
            loaded = core.load_image(image) if isinstance(image, str) else image
            gt = core._ground_truth(truth, loaded.shape[:2])
            result = core._measure(loaded, target, name, gt, thresholds)
            return loaded, gt, result

        def done(value):
            self.image, self.truth, self.result = value
            self.name = name
            self.applied_thresholds = thresholds
            self.applied_target = target
            self.image_path, self.truth_path = image_path, truth_path
            self.force_pending = False
            self._threshold_changed()
            self.channel_cache.clear()
            self.lighting_rows = []
            self.figures["lighting"].clear()
            self._fill_table(self.lighting_table, [])
            self.source_label.set(f"{name}\n{self.image.shape[1]} × {self.image.shape[0]} pixel")
            self.truth_label.set("Đã nạp mask chuẩn cùng kích thước." if self.truth is not None
                                 else "Chọn mask chuẩn đen/trắng cùng kích thước ảnh.")
            self._draw_segmentation()
            self.status.set("Đã xử lý ảnh. Bạn có thể chỉnh ngưỡng hoặc lưu kết quả.")
            if on_success:
                on_success()
            else:
                self.refresh_view()

        self._run("Đang phân đoạn ảnh…", work, done)

    def choose_image(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, title="Chọn ảnh", filetypes=IMAGE_TYPES)
        if path:
            self._process(path, os.path.basename(path), None)

    def demo(self) -> None:
        self._process(core.synthetic_image(), "Ảnh mẫu · 7 màu và gradient", None)

    def choose_truth(self) -> None:
        path = filedialog.askopenfilename(parent=self.root, title="Chọn mask chuẩn", filetypes=IMAGE_TYPES)
        if path:
            self._process(self.image, self.name, path)

    def clear_truth(self) -> None:
        self._process(self.image, self.name, None)

    @staticmethod
    def _show_image(axis, image, title, maximum=1) -> None:
        # Chỉ giảm mẫu bản xem trước bằng slicing. Số liệu dùng ảnh đầy đủ.
        step = max(1, (max(image.shape[:2]) + 1199) // 1200)
        preview = image[::step, ::step]
        artist = axis.imshow(preview, cmap="gray", vmin=0, vmax=maximum, interpolation="nearest")
        axis.set_title(title, fontsize=10, color="#183047", pad=9)
        axis.set_xticks([])
        axis.set_yticks([])
        return artist

    def _draw_segmentation(self) -> None:
        row, segmented, masks = self.result
        figure = self.figures["segmentation"]
        figure.clear()
        axes = figure.subplots(2, 3)
        for axis, image, title in zip(axes.flat,
                (self.image, segmented["RGB"], segmented["HSV"],
                 self.truth if self.truth is not None else self.image, masks["RGB"], masks["HSV"]),
                ("Ảnh gốc", "Kết quả RGB", "Kết quả HSV",
                 "Mask chuẩn" if self.truth is not None else "Ảnh gốc đối chiếu", "Mask RGB", "Mask HSV")):
            self._show_image(axis, image, title)
        self.canvases["segmentation"].draw_idle()
        self.summary.set(
            f"Kết quả màu {next(label for label, key in TARGETS.items() if key == self.applied_target)} · "
            f"RGB {self.applied_thresholds['RGB']} · HSV {self.applied_thresholds['HSV']}\n"
            f"Độ trùng giữa hai mask     IoU {row['iou']:.4f}     Dice {row['dice']:.4f}\n"
            f"RGB chọn {row['RGB_percent']:.2f}% diện tích, HSV chọn {row['HSV_percent']:.2f}%. "
            "Cột GT đánh giá kết quả khi có mask chuẩn.")
        rows = [(space, row[space], row[space + "_percent"],
                 row.get(space + "_precision", "—"), row.get(space + "_recall", "—"),
                 row.get(space + "_gt_iou", "—")) for space in ("RGB", "HSV")]
        self._fill_table(self.metrics, rows)

    def refresh_view(self) -> None:
        if self.busy or self.result is None:
            return
        selected = self.tabs.select()
        if selected == str(self.channel_tab):
            self._channels()
        elif selected == str(self.lighting_tab) and not self.lighting_rows:
            self._lighting()

    def _channels(self) -> None:
        space = self.space.get()
        if space in self.channel_cache:
            self._draw_channels(self.channel_cache[space])
            return
        image = self.image

        def work():
            converted, stats, histograms = service.channel_data(image, space)
            rows = [(f"{row['channel']} [0, {row['high']}]", row["min"], row["max"], row["mean"], row["std"])
                    for row in stats]
            return space, converted, rows, histograms

        def done(data):
            self.channel_cache[space] = data
            self._draw_channels(data)
            self.status.set(f"Đã phân tích các kênh {space} trên toàn bộ ảnh.")
            self.refresh_view()

        self._run(f"Đang phân tích {space}…", work, done)

    def _draw_channels(self, data) -> None:
        space, converted, rows, histograms = data
        figure = self.figures["channels"]
        figure.clear()
        axes = figure.subplots(2, len(rows), squeeze=False)
        for index, label in enumerate(core.CHANNELS[space]):
            maximum = 360 if space == "HSV" and index == 0 else 1
            artist = self._show_image(axes[0, index], converted[..., index], label, maximum)
            figure.colorbar(artist, ax=axes[0, index], shrink=0.65)
            centers, counts = histograms[index]
            axes[1, index].bar(centers, counts, width=maximum / 256, color="#087f8c")
            axes[1, index].set_title(f"Histogram {label}", fontsize=10)
            axes[1, index].set_xlabel("Giá trị")
            axes[1, index].tick_params(labelsize=8)
        axes[1, 0].set_ylabel("Số pixel")
        self._fill_table(self.channel_table, rows)
        self.canvases["channels"].draw_idle()

    def _lighting(self) -> None:
        image, truth = self.image, self.truth
        thresholds, target = self.applied_thresholds, self.applied_target

        def work():
            return service.lighting_data(image, truth, target, thresholds)

        def done(data):
            figure = self.figures["lighting"]
            figure.clear()
            axes = figure.subplots(4, 3)
            self.lighting_rows = []
            for index, (name, variant, result) in enumerate(data):
                row, segmented, _ = result
                self.lighting_rows.append(row)
                for column, (panel, title) in enumerate(((variant, name), (segmented["RGB"], "RGB"),
                                                         (segmented["HSV"], "HSV"))):
                    self._show_image(axes[index, column], panel, title)
            self._fill_table(self.lighting_table,
                             [[row[key] for key in TABLE_COLUMNS] for row in self.lighting_rows])
            self.canvases["lighting"].draw_idle()
            self.status.set("Đã so sánh 4 điều kiện sáng với cùng ngưỡng.")
            self.refresh_view()

        self._run("Đang thử thay đổi ánh sáng…", work, done)

    def choose_dataset(self) -> None:
        paths = filedialog.askopenfilenames(parent=self.root, title="Chọn tập ảnh", filetypes=IMAGE_TYPES)
        if not paths:
            return
        try:
            thresholds = self.read_thresholds()
        except ValueError as error:
            self._error(error)
            return
        target = TARGETS[self.target.get()]
        pairs = service.pair_dataset(paths, self.dataset_gt_folder)
        self.dataset_pairs = pairs
        self.dataset_table.delete(*self.dataset_table.get_children())
        self._fill_table(self.dataset_summary, [])
        for pair in pairs:
            self._show_dataset_row(pair)
        self.tabs.select(self.dataset_tab)
        self.cancel_event = threading.Event()
        cancel, messages = self.cancel_event, self.messages

        def emit(kind, payload):
            messages.put((kind, payload))

        def work():
            return service.process_dataset(pairs, target, thresholds, emit, cancel)

        def done(data):
            self.dataset_data = data
            self.dataset_rows, self.dataset_errors = data["rows"], data["errors"]
            self.dataset_thresholds = {"target": target, "thresholds": thresholds}
            by_id = {row["export_id"]: row for row in data["rows"]}
            for record in data["records"]:
                self._show_dataset_row(by_id.get(record["export_id"], record))
            self._fill_table(self.dataset_summary,
                             [(key, value["mean"], value["count"]) for key, value in data["summary"].items()])
            state = "Đã hủy" if data["cancelled"] else "Hoàn thành"
            self.dataset_note.set(
                f"{state} · {len(self.dataset_rows)}/{len(pairs)} ảnh hợp lệ · màu {self.target.get()}.\n"
                f"Ngưỡng RGB {thresholds['RGB']} · HSV {thresholds['HSV']}. "
                "Chọn lại tập ảnh để chạy với ngưỡng mới.")
            self.dataset_log.configure(state="normal")
            self.dataset_log.delete("1.0", "end")
            self.dataset_log.insert("1.0", "\n".join(self.dataset_errors))
            self.dataset_log.configure(state="disabled")
            self.tabs.select(self.dataset_tab)
            self.status.set(f"{state} tập ảnh. {len(self.dataset_errors)} thông báo lỗi ảnh hoặc GT.")

        self._run(f"Đang xử lý {len(pairs)} ảnh…", work, done)
        self.cancel_button.configure(state="normal")

    def _show_dataset_row(self, row) -> None:
        data = dict(row)
        data["gt_status"] = service.GT_LABELS[data["gt_status"]]
        data["state"] = {"pending": "Chờ", "complete": "Đã xử lý", "failed": "Lỗi ảnh",
                         "cancelled": "Đã hủy"}[data["state"]]
        values = [data.get(key, "—") for key in DATASET_COLUMNS]
        values = [f"{value:.4f}" if isinstance(value, float) else value for value in values]
        identifier = row["export_id"]
        if self.dataset_table.exists(identifier):
            self.dataset_table.item(identifier, values=values)
        else:
            self.dataset_table.insert("", "end", iid=identifier, values=values)

    def choose_dataset_truth(self) -> None:
        path = filedialog.askdirectory(parent=self.root, title="Thư mục mask chuẩn cho tập ảnh")
        if path:
            self.dataset_gt_folder = path
            self.dataset_gt_label.set(f"GT cho lần chạy kế tiếp · {path}")

    def clear_dataset_truth(self) -> None:
        self.dataset_gt_folder = None
        self.dataset_gt_label.set("Chưa chọn thư mục mask chuẩn")

    def cancel_dataset(self) -> None:
        self.cancel_event.set()
        self.cancel_button.configure(state="disabled")
        self.status.set("Đang hoàn tất ảnh hiện tại rồi hủy.")

    def _snapshot(self) -> dict:
        return service.make_snapshot(self.image, self.name, self.image_path, self.truth, self.truth_path,
                                     self.applied_target, self.applied_thresholds, self.result, self.dataset_data)

    def export(self, parent: str, options=None) -> Path:
        """API xuất đồng bộ cho kiểm thử, dùng snapshot đã áp dụng."""
        if options is None:
            options = {"current": True, "channels": bool(self.channel_cache),
                       "lighting": bool(self.lighting_rows), "dataset": self.dataset_data is not None}
        return service.export_report(parent, self._snapshot(), options)

    def ask_export_options(self):
        dialog = tk.Toplevel(self.root)
        dialog.title("Phạm vi xuất báo cáo")
        dialog.transient(self.root)
        dialog.resizable(False, False)
        panel = ttk.Frame(dialog, padding=20)
        panel.pack(fill="both", expand=True)
        ttk.Label(panel, text="Chọn nội dung cần xuất", style="Section.TLabel").pack(anchor="w", pady=(0, 10))
        variables = {}
        for key, label in (("current", "Ảnh hiện tại, mask và chỉ số"), ("channels", "Đủ bốn mô hình màu"),
                           ("lighting", "So sánh ánh sáng"), ("dataset", "Tập ảnh của lần chạy gần nhất")):
            variable = tk.BooleanVar(master=dialog, value=key != "dataset" or self.dataset_data is not None)
            check = ttk.Checkbutton(panel, text=label, variable=variable)
            check.pack(anchor="w", pady=6)
            if key == "dataset" and self.dataset_data is None:
                check.configure(state="disabled")
            variables[key] = variable
        result = {}

        def accept():
            selected = {key: value.get() for key, value in variables.items()}
            if not any(selected.values()):
                messagebox.showerror("Phạm vi xuất", "Chọn ít nhất một nội dung.", parent=dialog)
                return
            result.update(selected)
            dialog.destroy()

        ttk.Button(panel, text="Tiếp tục", command=accept).pack(side="right", pady=(12, 0))
        ttk.Button(panel, text="Hủy", command=dialog.destroy).pack(side="right", padx=8, pady=(12, 0))
        dialog.update_idletasks()
        left = max(0, self.root.winfo_rootx() + (self.root.winfo_width() - dialog.winfo_reqwidth()) // 2)
        top = max(0, self.root.winfo_rooty() + (self.root.winfo_height() - dialog.winfo_reqheight()) // 2)
        dialog.geometry(f"+{left}+{top}")
        dialog.grab_set()
        self.root.wait_window(dialog)
        return result or None

    def _start_export(self, parent, options) -> None:
        context = multiprocessing.get_context("spawn")
        self.export_messages = context.Queue()
        self.export_cancel = context.Event()
        self.export_exit_checks = 0

        def done(folder):
            self.last_export = Path(folder)
            self.status.set(f"Đã lưu vào {self.last_export}. Dùng nút Mở kết quả.")
            messagebox.showinfo("Đã lưu kết quả", str(folder), parent=self.root)

        self._begin_job("Đang chuẩn bị xuất báo cáo…", done)
        self.export_process = context.Process(
            target=service.export_worker,
            args=(parent, self._snapshot(), options, self.export_messages, self.export_cancel), daemon=True)
        try:
            self.export_process.start()
        except Exception as error:
            self.export_process = None
            self.export_messages.close()
            self.export_messages = None
            self._receive("error", str(error))

    def save(self) -> None:
        if self.result is None or self.busy:
            return
        try:
            self.read_thresholds()
            options = self.ask_export_options()
            if not options:
                return
            os.makedirs(core.OUTPUT_DIR, exist_ok=True)
            parent = filedialog.askdirectory(parent=self.root, title="Chọn nơi lưu kết quả",
                                             initialdir=core.OUTPUT_DIR)
            if parent:
                if self.is_dirty():
                    self._process(self.image, self.name, self.truth, on_success=lambda: self._start_export(parent, options))
                else:
                    self._start_export(parent, options)
        except (OSError, ValueError) as error:
            self._error(error)

    def open_results(self) -> None:
        if self.last_export is None:
            messagebox.showinfo("Kết quả", "Lưu báo cáo trước khi mở thư mục.", parent=self.root)
            return
        try:
            os.startfile(str(self.last_export))
        except OSError as error:
            self._error(error)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self.cancel_event.set()
        if self.export_cancel is not None:
            self.export_cancel.set()
        if self.export_messages is not None:
            self.export_messages.cancel_join_thread()
        self.root.after_cancel(self.poll_id)
        self.root.destroy()


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    core.verify_constraints()
    root = tk.Tk()
    ColorApp(root)
    root.mainloop()


if __name__ == "__main__":
    multiprocessing.freeze_support()
    main()
