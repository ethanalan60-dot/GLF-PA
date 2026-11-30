"""Native GLF-PA prediction dialog for the X-AnyLabeling main window."""
import json
import os
import sys
import tempfile
import uuid
from datetime import datetime
from pathlib import Path

from PyQt6 import QtCore, QtWidgets

from workbench import read_json


IMAGE_TYPES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
IMAGE_FILTER = "图像 (" + " ".join("*" + ext for ext in sorted(IMAGE_TYPES)) + ")"
USER_ROLE = QtCore.Qt.ItemDataRole.UserRole


class PredictDialog(QtWidgets.QDialog):
    completed = QtCore.pyqtSignal(object)

    def __init__(self, parent, bundle, current=None):
        super().__init__(parent)
        self.bundle = Path(bundle).resolve()
        self.engine = Path(os.environ.get("GLF_ENGINE_PYTHON", sys.executable)).resolve()
        self.models = self.bundle / "models"
        self.settings = QtCore.QSettings(str(parent.profile / "prediction.ini"), QtCore.QSettings.Format.IniFormat)
        catalog = read_json(self.models / "catalog.json")
        if not self.engine.is_file():
            raise FileNotFoundError("缺少随包推理程序。请重新安装 GLF-PA。")
        self.process = None
        self.scratch = None
        self.setWindowTitle("GLF-PA 自动标注")
        self.resize(660, 530)
        layout = QtWidgets.QVBoxLayout(self)
        form = QtWidgets.QFormLayout()
        self.species = QtWidgets.QComboBox()
        self.species.addItems(catalog["species"])
        self.species.setCurrentText(self.settings.value("species", self.species.itemText(0)))
        self.budget = QtWidgets.QComboBox()
        for k in (16, 8, 4):
            self.budget.addItem(f"K{k}（{k} 张训练图）", k)
        self.budget.setCurrentIndex(max(0, self.budget.findData(int(self.settings.value("budget", 16)))))
        self.device = QtWidgets.QComboBox()
        for label, key in [("自动（优先使用 NVIDIA GPU）", "auto"), ("CPU", "cpu"), ("NVIDIA GPU", "cuda")]:
            self.device.addItem(label, key)
        self.device.setCurrentIndex(max(0, self.device.findData(self.settings.value("device", "auto"))))
        for name, field in [("目标物种", self.species), ("论文预测头", self.budget), ("计算设备", self.device)]:
            form.addRow(name, field)
        layout.addLayout(form)
        self.files = QtWidgets.QListWidget()
        self.files.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        layout.addWidget(QtWidgets.QLabel("待标注图像"))
        layout.addWidget(self.files, 1)
        row = QtWidgets.QHBoxLayout()
        self.input_buttons = []
        for label, slot in [("添加图像…", self.pick_files), ("添加文件夹…", self.pick_folder),
                            ("设置有效区…", self.pick_valid), ("移除", self.remove_selected)]:
            btn = QtWidgets.QPushButton(label)
            btn.clicked.connect(slot)
            row.addWidget(btn)
            self.input_buttons.append(btn)
        layout.addLayout(row)
        dest_row = QtWidgets.QHBoxLayout()
        docs = QtCore.QStandardPaths.writableLocation(QtCore.QStandardPaths.StandardLocation.DocumentsLocation)
        self.output = QtWidgets.QLineEdit(str(self.settings.value("output", str(Path(docs) / "GLF-PA 标注"))))
        self.browse = QtWidgets.QPushButton("选择…")
        self.browse.clicked.connect(self.pick_output)
        dest_row.addWidget(QtWidgets.QLabel("结果保存到"))
        dest_row.addWidget(self.output, 1)
        dest_row.addWidget(self.browse)
        layout.addLayout(dest_row)
        self.status = QtWidgets.QLabel("每次运行新建一个结果文件夹。")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.progress = QtWidgets.QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        actions = QtWidgets.QHBoxLayout()
        actions.addStretch()
        self.cancel = QtWidgets.QPushButton("关闭")
        self.cancel.clicked.connect(self.reject)
        self.start = QtWidgets.QPushButton("开始标注")
        self.start.setDefault(True)
        self.start.clicked.connect(self.start_job)
        actions.addWidget(self.cancel)
        actions.addWidget(self.start)
        layout.addLayout(actions)
        if current:
            self.add_files([current])

    def add_files(self, paths):
        known = {self.files.item(i).data(USER_ROLE)["image"] for i in range(self.files.count())}
        for file in map(Path, paths):
            absolute = str(file.resolve())
            if absolute in known or file.suffix.lower() not in IMAGE_TYPES or not file.is_file():
                continue
            item = QtWidgets.QListWidgetItem(file.name)
            item.setToolTip(absolute)
            item.setData(USER_ROLE, {"image": absolute})
            self.files.addItem(item)
            known.add(absolute)

    def pick_files(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "选择要标注的图像", "", IMAGE_FILTER)
        self.add_files(paths)

    def pick_folder(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "选择图像文件夹")
        if folder:
            try:
                self.add_files(sorted(Path(folder).iterdir()))
            except OSError as error:
                self.status.setText(str(error))

    def pick_valid(self):
        chosen = self.files.selectedItems()
        if len(chosen) != 1:
            self.status.setText("请选中一张图像，然后指定与其尺寸一致的有效区掩膜。")
            return
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "选择有效区（非零像素有效）", "", IMAGE_FILTER)
        if path:
            item = chosen[0]
            record = item.data(USER_ROLE)
            record["valid"] = path
            item.setData(USER_ROLE, record)
            item.setText(f"{Path(record['image']).name}    ·    有效区 {Path(path).name}")

    def remove_selected(self):
        for item in self.files.selectedItems():
            self.files.takeItem(self.files.row(item))

    def pick_output(self):
        folder = QtWidgets.QFileDialog.getExistingDirectory(self, "选择结果位置", self.output.text())
        if folder:
            self.output.setText(folder)

    def set_busy(self, busy):
        for field in (self.species, self.budget, self.device, self.files, self.output, self.browse,
                      self.start, *self.input_buttons):
            field.setEnabled(not busy)
        self.cancel.setText("取消任务" if busy else "关闭")
        self.progress.setVisible(busy)

    def start_job(self):
        if self.process:
            return
        if not self.files.count() or not self.output.text().strip():
            self.status.setText("请选择图像和结果保存位置。")
            return
        name = self.species.currentText()
        budget = self.budget.currentData()
        mode = self.device.currentData()
        parent = Path(self.output.text().strip()).expanduser().resolve()
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.destination = parent / f"{name}_K{budget}_{stamp}_{uuid.uuid4().hex[:6]}"
        try:
            parent.mkdir(parents=True, exist_ok=True)
            self.scratch = tempfile.TemporaryDirectory(prefix="glf-pa-job-")
            request = Path(self.scratch.name) / "request.json"
            self.cancel_file = request.with_name("cancel")
            payload = {"images": [self.files.item(i).data(USER_ROLE) for i in range(self.files.count())],
                       "species": name, "budget": budget, "device": mode, "destination": str(self.destination)}
            request.write_text(json.dumps(payload, ensure_ascii=False), "utf8")
        except OSError as error:
            if self.scratch:
                self.scratch.cleanup()
                self.scratch = None
            self.status.setText(f"无法创建任务：{error}")
            return
        for key, value in (("species", name), ("budget", budget), ("device", mode), ("output", str(parent))):
            self.settings.setValue(key, value)
        self.set_busy(True)
        self.progress.setRange(0, 0)
        self.status.setText("正在启动推理程序…")
        self.buffer = b""
        self.diagnostics = b""
        self.failure = ""
        self.result = None
        self.process = QtCore.QProcess(self)
        env = QtCore.QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        self.process.setProcessEnvironment(env)
        self.process.setWorkingDirectory(str(self.engine.parent))
        self.process.readyReadStandardOutput.connect(self.read_output)
        self.process.readyReadStandardError.connect(self.read_errors)
        self.process.finished.connect(self.finish_job)
        self.process.errorOccurred.connect(self.process_error)
        worker = Path(__file__).with_name("glf_worker.py")
        self.process.start(str(self.engine), ["-B", "-X", "utf8", "-u", str(worker),
                                             str(request), str(self.models), str(self.cancel_file)])

    def read_output(self):
        self.buffer += bytes(self.process.readAllStandardOutput())
        while b"\n" in self.buffer:
            line, self.buffer = self.buffer.split(b"\n", 1)
            try:
                message = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            event = message.get("event")
            device = "NVIDIA GPU" if message.get("device") == "cuda" else "CPU"
            if event == "loading":
                self.status.setText(message.get("reason") or f"正在 {device} 上加载模型…")
            elif event == "progress":
                index, total, view, views = (message[k] for k in ("index", "total", "view", "views"))
                self.progress.setRange(0, 1000)
                self.progress.setValue(int(1000 * (index - 1 + (view - 1) / views) / total))
                self.status.setText(f"{device}  ·  {index}/{total} 张  ·  视图 {view}/{views}  ·  {message['image']}")
            elif event == "error":
                self.failure = message["message"]
            elif event == "complete":
                self.result = Path(message["manifest"])

    def read_errors(self):
        self.diagnostics = (self.diagnostics + bytes(self.process.readAllStandardError()))[-8192:]

    def process_error(self, error):
        if error == QtCore.QProcess.ProcessError.FailedToStart and self.process:
            self.failure = self.process.errorString()
            self.finish_job(1)

    def finish_job(self, code, *unused):
        if self.process is None:
            return
        self.read_output()
        self.read_errors()
        self.process.deleteLater()
        self.process = None
        self.scratch.cleanup()
        self.scratch = None
        self.set_busy(False)
        if code == 0 and self.result and self.result.is_file():
            self.completed.emit(self.result)
            self.accept()
        elif code == 2 and not self.failure:
            self.status.setText("任务已取消。")
        else:
            detail = self.failure or self.diagnostics.decode("utf8", "replace").strip() or f"推理程序退出码 {code}"
            self.status.setText(f"标注失败：{detail}")

    def reject(self):
        if self.process:
            self.cancel_file.touch()
            self.status.setText("正在取消任务…")
        else:
            super().reject()

    def closeEvent(self, event):
        if self.process:
            self.reject()
            event.ignore()
        else:
            super().closeEvent(event)
