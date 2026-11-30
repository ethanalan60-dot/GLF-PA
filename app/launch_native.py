"""Register the plant review tool in the installed X-AnyLabeling main window."""
import argparse
import os
import sys
from pathlib import Path
from PyQt6 import QtCore, QtGui, QtWidgets
import anylabeling.views.mainwindow as upstream
from workbench import Workbench, desktop_font, read_json
from predict_dialog import PredictDialog

class PlantMainWindow(upstream.MainWindow):
    initial_manifest = None
    test_result = None
    state_path = None
    bundle = Path(__file__).resolve().parent.parent
    profile = None

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        desktop_font(QtWidgets.QApplication.instance())
        self.review_window=None
        self.prediction_dialog = None
        menu=self.menuBar().addMenu("GLF-PA 植物斑块")
        self.predict_action = menu.addAction("GLF-PA 自动标注…")
        self.predict_action.setShortcut(QtGui.QKeySequence("Ctrl+Alt+G"))
        self.predict_action.triggered.connect(self.choose_prediction)
        toolbar = self.addToolBar("GLF-PA")
        toolbar.setObjectName("GLFPA_toolbar")
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
        toolbar.addAction(self.predict_action)
        self.batch_action=menu.addAction("打开预标注批次…")
        self.batch_action.triggered.connect(self.choose_batch)
        guide = self.bundle / "使用说明.txt"
        if guide.is_file():
            menu.addAction("使用说明").triggered.connect(
                lambda: QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(guide))))
        if self.initial_manifest:
            QtCore.QTimer.singleShot(50,lambda:self.open_batch(self.initial_manifest))

    def choose_prediction(self):
        if self.prediction_dialog and self.prediction_dialog.isVisible():
            self.prediction_dialog.raise_()
            self.prediction_dialog.activateWindow()
            return
        if self.prediction_dialog:
            self.prediction_dialog.deleteLater()
        try:
            self.prediction_dialog = PredictDialog(self, self.bundle, self.labeling_widget.view.image_path)
        except (OSError, KeyError, ValueError) as error:
            QtWidgets.QMessageBox.warning(self, "模型包无法打开", f"请使用含离线模型的 GLF-PA 安装版。\n{error}")
            return
        self.prediction_dialog.completed.connect(self.open_batch)
        self.prediction_dialog.show()

    def choose_batch(self):
        path,_=QtWidgets.QFileDialog.getOpenFileName(self,"选择预标注批次","","批次清单 (*.json)")
        if path:self.open_batch(Path(path))

    def open_batch(self,path):
        if self.review_window:self.review_window.close()
        try:
            self.review_window=Workbench(path,self.state_path or path.parent/"工作副本",self.edit_native)
        except (OSError,ValueError,RuntimeError,KeyError,IndexError) as e:
            QtWidgets.QMessageBox.warning(self,"批次读取失败",str(e))
            return
        self.review_window.show()
        self.review_window.raise_()
        self.review_window.activateWindow()
        if self.test_result:
            self.test_result.write_text(self.batch_action.text()+"\n"+self.review_window.windowTitle(),"utf8")
            QtCore.QTimer.singleShot(100,QtWidgets.QApplication.instance().quit)

    def edit_native(self, image):
        widget = self.labeling_widget.view
        if widget.may_continue():
            # A reviewed batch is a new native document. set_dirty() also uses
            # output_dir for autosave, so the old project's destination must be
            # cleared for both loading and subsequent edits.
            widget.file_list_widget.clear()
            widget.fn_to_index.clear()
            keep_previous = widget._config["keep_prev"]
            widget.output_dir = None
            widget.output_file = None
            widget._config["keep_prev"] = False
            try:
                widget.load_file(str(image))
            finally:
                widget._config["keep_prev"] = keep_previous
            self.raise_()
            self.activateWindow()
            self.statusBar().showMessage(f"当前轮廓保存到 {Path(image).with_suffix('.json')}", 9000)

    def closeEvent(self,event):
        if self.prediction_dialog and self.prediction_dialog.process:
            self.prediction_dialog.reject()
            self.prediction_dialog.raise_()
            event.ignore()
            return
        super().closeEvent(event)
        if event.isAccepted() and self.review_window:self.review_window.close()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest",nargs="?",type=Path)
    parser.add_argument("--work",type=Path)
    parser.add_argument("--filename",type=Path)
    parser.add_argument("--bundle-root", type=Path, default=PlantMainWindow.bundle)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--verify-menu",type=Path,help=argparse.SUPPRESS)
    args=parser.parse_args()
    initial_image = args.filename
    if args.manifest:
        if args.manifest.suffix.lower() == ".json":
            try:
                document = read_json(args.manifest)
            except (OSError, ValueError):
                document = {}
            if isinstance(document, dict) and "shapes" in document and "imagePath" in document:
                initial_image = args.manifest
            else:
                PlantMainWindow.initial_manifest = args.manifest
        else:
            initial_image = args.manifest
    PlantMainWindow.test_result=args.verify_menu
    PlantMainWindow.state_path=args.work
    PlantMainWindow.bundle = args.bundle_root.resolve()
    upstream.MainWindow=PlantMainWindow
    from anylabeling.app import main as launch
    profile = args.profile or Path(os.environ.get("LOCALAPPDATA", Path.home())) / "GLF-PA" / "settings"
    profile.mkdir(parents=True, exist_ok=True)
    PlantMainWindow.profile = profile.resolve()
    config = profile / ".xanylabelingrc"
    if not config.exists():
        try:
            with config.open("x", encoding="utf8") as f:
                f.write("language: zh_CN\n")
        except FileExistsError:
            pass
    sys.argv=[sys.argv[0],"--no-auto-update-check","--nodata","--work-dir",str(profile)]
    if initial_image:
        sys.argv.extend(["--filename", str(initial_image.resolve())])
    launch()

if __name__=="__main__":main()
