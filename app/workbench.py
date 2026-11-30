"""Raster pre-annotation review using the X-AnyLabeling 4.2.1 desktop canvas."""
import argparse
import hashlib
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from PyQt6 import QtCore, QtGui, QtWidgets
from anylabeling.views.labeling.widgets.canvas import Canvas
from annotations import write_annotation

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))

def mask(path):
    with Image.open(path) as im:
        return (np.array(im.convert("L")) > 0).astype("uint8")

def png(path, array):
    tmp = path.with_name("." + uuid.uuid4().hex + ".png")
    try:
        Image.fromarray(array * 255).save(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)

def desktop_font(app):
    font_file = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts/msyh.ttc"
    if font_file.exists():
        ident = QtGui.QFontDatabase.addApplicationFont(str(font_file))
        families = QtGui.QFontDatabase.applicationFontFamilies(ident)
        if families:
            app.setFont(QtGui.QFont(families[0], 10))

class ReviewCanvas(Canvas):
    def __init__(self, window, detail):
        super().__init__(parent=window)
        self.host = window
        self.detail = detail
        self.setMinimumSize(160, 160)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Ignored)

    def show_rgb(self, rgb):
        a = np.ascontiguousarray(rgb)
        img = QtGui.QImage(a.data, a.shape[1], a.shape[0], a.strides[0], QtGui.QImage.Format.Format_RGB888)
        self.load_pixmap(QtGui.QPixmap.fromImage(img))
        self.fit()

    def fit(self):
        if not self.pixmap.isNull():
            self.scale = min(self.width()/self.pixmap.width(), self.height()/self.pixmap.height())
            self.update()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()

    def point(self, event):
        p = self.transform_pos(event.position())
        return int(np.floor(p.x())), int(np.floor(p.y()))

    def mousePressEvent(self, event):
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return
        x, y = self.point(event)
        if self.detail:
            self.host.begin(x, y)
        elif 0 <= x < self.pixmap.width() and 0 <= y < self.pixmap.height():
            self.host.locate(x//256*256, y//256*256)

    def mouseMoveEvent(self, event):
        if self.detail and self.host.previous is not None:
            self.host.stroke(*self.point(event))

    def mouseReleaseEvent(self, event):
        if self.detail and self.host.previous is not None:
            self.host.stroke(*self.point(event))
            self.host.commit_stroke()

    def mouseDoubleClickEvent(self, event):
        self.mousePressEvent(event)

    def wheelEvent(self, event):
        event.ignore()

class Workbench(QtWidgets.QMainWindow):
    def __init__(self, manifest, work, open_native=None):
        super().__init__()
        self.base = Path(manifest).resolve().parent
        data = read_json(manifest)
        self.species = data.get("species") or "植被斑块"
        self.provenance = {k: data[k] for k in ("species", "budget", "head_sha256") if k in data}
        self.open_native = open_native
        self.records = data["images"]
        self.queue = data.get("regions", [])
        if not self.records:
            raise ValueError("清单未包含图像")
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.lock = QtCore.QLockFile(str(self.work/"session.lock"))
        if not self.lock.tryLock(0):
            raise RuntimeError("工作目录已由另一个窗口使用")
        self.index = -1
        self.previous = self.backup = None
        self.setWindowTitle("植物斑块预标注审核 · X-AnyLabeling")
        center = QtWidgets.QWidget()
        self.setCentralWidget(center)
        layout = QtWidgets.QVBoxLayout(center)
        self.selector = QtWidgets.QComboBox()
        self.selector.addItems([r.get("name", str(i+1)) for i,r in enumerate(self.records)])
        layout.addWidget(self.selector)
        strip = QtWidgets.QHBoxLayout()
        self.layer = QtWidgets.QCheckBox("显示前景"); self.layer.setChecked(True)
        self.mode = QtWidgets.QComboBox(); self.mode.addItems(["补入前景", "擦除前景"])
        self.radius = QtWidgets.QSpinBox(); self.radius.setRange(1,64); self.radius.setValue(6)
        for wid in [self.layer,self.mode,QtWidgets.QLabel("画笔半径（像素）"),self.radius]:
            strip.addWidget(wid)
        for label,action in [("撤销上一笔",self.undo),("导出全部掩膜",self.export_dialog)]:
            btn=QtWidgets.QPushButton(label);btn.clicked.connect(action);strip.addWidget(btn)
        if self.open_native:
            btn = QtWidgets.QPushButton("在主画布编辑轮廓")
            btn.clicked.connect(self.edit_contours)
            strip.addWidget(btn)
        layout.addLayout(strip)
        panels=QtWidgets.QHBoxLayout();layout.addLayout(panels,1)
        self.overview=ReviewCanvas(self,False);self.detail=ReviewCanvas(self,True)
        self.regions=QtWidgets.QListWidget();self.regions.setMaximumWidth(195)
        for name,w,weight in [("整图定位",self.overview,4),("局部编辑 · 黄框内可修改",self.detail,4),("优先审核区域",self.regions,2)]:
            if w is self.regions and not self.queue:
                continue
            col=QtWidgets.QVBoxLayout();col.addWidget(QtWidgets.QLabel(name));col.addWidget(w,1);panels.addLayout(col,weight)
        for i,row in enumerate(self.queue):
            self.regions.addItem(f"{i+1}. {self.records[row['image']]['name']}  ({row['x']}, {row['y']})")
        self.regions.currentRowChanged.connect(self.jump)
        self.selector.currentIndexChanged.connect(self.select)
        self.layer.toggled.connect(self.refresh)
        self.resize(1160,650)
        self.select(0)
        if self.queue:self.regions.setCurrentRow(0)

    def paths(self,i):
        r=self.records[i]
        return [self.base/r[k] for k in ("image","prediction","valid")]

    def inputs(self,i):
        img, pred, valid=self.paths(i)
        with Image.open(img) as im:rgb=np.asarray(im.convert("RGB"))
        initial=mask(pred);allowed=mask(valid)
        if initial.shape!=rgb.shape[:2] or allowed.shape!=initial.shape:
            raise ValueError("图像、预标注和有效区的尺寸不一致")
        key=hashlib.sha256()
        for arr in [rgb,initial,allowed]:key.update(arr.tobytes())
        state=self.work/(str(i)+"_"+key.hexdigest()+".png")
        edited=mask(state) if state.exists() else initial
        if edited.shape!=initial.shape:raise ValueError("保存的掩膜尺寸异常")
        return rgb, edited & allowed, allowed, state

    def select(self,i):
        self.commit_stroke()
        self.rgb,self.current,self.valid,self.state=self.inputs(i)
        self.index=i; self.backup=None
        self.locate(0,0)

    def jump(self,i):
        if i<0:return
        r=self.queue[i];self.selector.setCurrentIndex(r["image"]);self.locate(r["x"],r["y"])

    def locate(self,x,y):
        self.x,self.y=x,y; self.refresh()

    def refresh(self):
        if self.index<0:return
        vis=self.rgb.copy()
        if self.layer.isChecked():
            fg=self.current.astype(bool)
            vis[fg]=(vis[fg]*.62+np.array([0,220,180])*.38).astype("uint8")
        x,y=self.x,self.y; h,w=self.current.shape
        pad=np.zeros((512,512,3),np.uint8)
        left,top=max(0,x-128),max(0,y-128)
        crop=vis[top:min(h,y+384),left:min(w,x+384)]
        u,v=left-x+128,top-y+128
        pad[v:v+crop.shape[0],u:u+crop.shape[1]]=crop
        cv2.rectangle(pad,(128,128),(383,383),(255,193,35),2)
        cv2.rectangle(vis,(x,y),(min(w-1,x+255),min(h-1,y+255)),(255,193,35),3)
        self.overview.show_rgb(vis);self.detail.show_rgb(pad)

    def begin(self,x,y):
        if 128<=x<384 and 128<=y<384:
            self.backup=self.current.copy();self.previous=(x,y);self.stroke(x,y)

    def stroke(self,x,y):
        if self.previous is None:return
        # Clip the brush footprint to both the selected core and the valid image.
        rx,ry=self.x,self.y
        core=self.current[ry:ry+256,rx:rx+256]
        paint=np.zeros((256,256),np.uint8)
        px,py=self.previous
        cv2.line(paint,(px-128,py-128),(x-128,y-128),1,2*self.radius.value()+1)
        chosen=paint[:core.shape[0],:core.shape[1]].astype(bool)&self.valid[ry:ry+256,rx:rx+256].astype(bool)
        core[chosen]=int(self.mode.currentIndex()==0)
        self.previous=(x,y);self.refresh()

    def commit_stroke(self):
        if self.previous is not None:
            png(self.state,self.current);self.previous=None

    def undo(self):
        if self.backup is not None:
            self.current=self.backup;self.backup=None;self.previous=None
            png(self.state,self.current);self.refresh()

    def export(self,folder,indices=None):
        self.commit_stroke()
        folder=Path(folder)
        if folder.exists():raise FileExistsError(folder)
        with tempfile.TemporaryDirectory(dir=folder.parent) as tmp:
            target=Path(tmp)/"batch";target.mkdir();rows=[]
            for i in (range(len(self.records)) if indices is None else indices):
                record = self.records[i]
                _,current,_,_=self.inputs(i)
                source=self.paths(i)[0];filename=f"{i+1:04d}_{source.name}"
                out=f"{i+1:04d}_mask.png"
                if filename.casefold() == out.casefold():
                    filename = f"{i+1:04d}_image{source.suffix}"
                shutil.copyfile(source,target/filename)
                png(target/out,current)
                annotation = Path(filename).with_suffix(".json").name
                write_annotation(target/annotation, filename, current, self.species, self.provenance)
                rows.append(dict(image=filename, mask=out, annotation=annotation, name=record["name"],
                                 foreground_pixels=int(current.sum())))
            (target/"manifest.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2),"utf8")
            target.rename(folder)
        return rows

    def edit_contours(self):
        try:
            self.commit_stroke()
            row = self.records[self.index]
            if not self.state.exists() and row.get("annotation") and (self.base / row["annotation"]).is_file():
                image = self.paths(self.index)[0]
            else:
                folder = self.work / ("轮廓编辑_" + uuid.uuid4().hex[:8])
                saved = self.export(folder, [self.index])
                image = folder / saved[0]["image"]
            self.open_native(image)
        except (OSError, ValueError, RuntimeError) as error:
            QtWidgets.QMessageBox.warning(self, "轮廓读取失败", str(error))

    def export_dialog(self):
        parent=QtWidgets.QFileDialog.getExistingDirectory(self,"选择导出位置")
        if parent:
            try:
                out=Path(parent)/("植物掩膜_"+uuid.uuid4().hex[:8])
                self.export(out)
                self.statusBar().showMessage(str(out))
            except (OSError, ValueError, RuntimeError) as error:
                QtWidgets.QMessageBox.warning(self, "导出失败", str(error))

    def closeEvent(self,event):
        self.commit_stroke();self.lock.unlock();super().closeEvent(event)

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("manifest",type=Path)
    parser.add_argument("--work",type=Path,required=True)
    args=parser.parse_args()
    app=QtWidgets.QApplication([])
    desktop_font(app)
    window=Workbench(args.manifest,args.work);window.show()
    raise SystemExit(app.exec())
