# -*- coding: utf-8 -*-
"""
走廊综合监测桌面程序。

暗色、类似主流剪辑软件的布局：顶栏打开视频，中间预览，右侧检测日志，
底部可点击时间轴（警报 / 可疑 / 正常）。
"""
from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import (
    Qt, QThread, Signal, Slot, QTimer, QRectF, QPointF, QSize,
)
from PySide6.QtGui import (
    QAction, QColor, QFont, QImage, QPainter, QPen, QBrush, QPalette,
    QPixmap, QLinearGradient, QGuiApplication, QKeySequence,
)
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QFileDialog, QPlainTextEdit, QSplitter,
    QProgressBar, QSizePolicy, QFrame, QStyle, QMessageBox, QStatusBar,
)

from engine import CorridorEngine, FrameRecord, EngineResult, segments_from_records, LEVEL_CN
from paths_app import OUTPUTS, SHOTS, HALLWAY_VIDEOS, ensure_dirs


# ---- palette (DaVinci / Premiere inspired) ---------------------------------
BG = "#161616"
PANEL = "#202020"
PANEL2 = "#262626"
BORDER = "#3a3a3a"
TEXT = "#ececec"
TEXT_DIM = "#9a9a9a"
ACCENT = "#e8782e"
ACCENT2 = "#f0a05a"
ALARM_C = QColor("#d13b3b")
SUSPECT_C = QColor("#e0a21a")
NORMAL_C = QColor("#2f9d5c")
LOG_BG = "#0c0c0c"


def apply_dark(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.Window, QColor(BG))
    pal.setColor(QPalette.WindowText, QColor(TEXT))
    pal.setColor(QPalette.Base, QColor(LOG_BG))
    pal.setColor(QPalette.AlternateBase, QColor(PANEL2))
    pal.setColor(QPalette.ToolTipBase, QColor(PANEL2))
    pal.setColor(QPalette.ToolTipText, QColor(TEXT))
    pal.setColor(QPalette.Text, QColor(TEXT))
    pal.setColor(QPalette.Button, QColor(PANEL2))
    pal.setColor(QPalette.ButtonText, QColor(TEXT))
    pal.setColor(QPalette.BrightText, QColor("#ffffff"))
    pal.setColor(QPalette.Highlight, QColor(ACCENT))
    pal.setColor(QPalette.HighlightedText, QColor("#111111"))
    pal.setColor(QPalette.PlaceholderText, QColor(TEXT_DIM))
    pal.setColor(QPalette.Light, QColor(BORDER))
    pal.setColor(QPalette.Mid, QColor(BORDER))
    pal.setColor(QPalette.Dark, QColor("#0a0a0a"))
    app.setPalette(pal)
    app.setStyleSheet(f"""
        QMainWindow, QWidget {{ background: {BG}; color: {TEXT}; }}
        QToolTip {{ background: {PANEL2}; color: {TEXT}; border: 1px solid {BORDER}; }}
        QPushButton {{
            background: #2d2d2d; color: {TEXT}; border: 1px solid {BORDER};
            border-radius: 3px; padding: 6px 16px; font-size: 13px;
        }}
        QPushButton:hover {{ background: #3a3a3a; border-color: {ACCENT}; }}
        QPushButton:pressed {{ background: #1a1a1a; }}
        QPushButton:disabled {{ color: #666; border-color: #333; background: #222; }}
        QPushButton#accent {{
            background: {ACCENT}; color: #1a1a1a; border: 1px solid {ACCENT2};
            font-weight: 600;
        }}
        QPushButton#accent:hover {{ background: {ACCENT2}; }}
        QPushButton#accent:disabled {{
            background: #3a2e24; color: #6a6a6a; border-color: #333; font-weight: 500;
        }}
        QPushButton#danger {{
            background: #6b2020; border: 1px solid #a33; color: #f3d0d0;
        }}
        QPushButton#danger:disabled {{
            background: #2a2222; border-color: #333; color: #666;
        }}
        QLabel#title {{
            color: {TEXT}; font-size: 16px; font-weight: 600; letter-spacing: 1px;
        }}
        QLabel#subtitle {{ color: {TEXT_DIM}; font-size: 12px; }}
        QLabel#panelHeader {{
            color: {ACCENT2}; font-size: 11px; font-weight: 600;
            letter-spacing: 1.5px; padding: 4px 8px;
        }}
        QPlainTextEdit#terminal {{
            background: {LOG_BG}; color: #c8e6c9; border: 1px solid {BORDER};
            font-family: "Cascadia Mono", "Microsoft YaHei Mono", "Consolas", "Sarasa Mono SC", monospace;
            font-size: 12px; padding: 8px 12px;
        }}
        QProgressBar {{
            background: #111; border: 1px solid {BORDER}; border-radius: 2px;
            text-align: center; color: {TEXT}; height: 14px;
        }}
        QProgressBar::chunk {{ background: {ACCENT}; }}
        QSplitter::handle {{ background: {BORDER}; width: 2px; height: 2px; }}
        QStatusBar {{ background: #121212; color: {TEXT_DIM}; border-top: 1px solid {BORDER}; }}
        QFrame#topBar {{
            background: #1c1c1c; border-bottom: 1px solid {BORDER};
        }}
        QFrame#panel {{
            background: {PANEL}; border: 1px solid {BORDER};
        }}
    """)


def bgr_to_pixmap(bgr: np.ndarray) -> QPixmap:
    if bgr is None or bgr.size == 0:
        return QPixmap()
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, _ = rgb.shape
    qimg = QImage(rgb.data, w, h, rgb.strides[0], QImage.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


class VideoView(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._pix = QPixmap()
        self.setMinimumSize(640, 360)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self.setStyleSheet("background: #000;")

    def set_frame(self, bgr: np.ndarray | None) -> None:
        self._pix = bgr_to_pixmap(bgr) if bgr is not None else QPixmap()
        self.update()

    def set_pixmap(self, pix: QPixmap) -> None:
        self._pix = pix
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor("#000000"))
        if self._pix.isNull():
            p.setPen(QColor(TEXT_DIM))
            p.setFont(QFont("Microsoft YaHei", 12))
            p.drawText(self.rect(), Qt.AlignCenter, "请打开一段本地视频，然后点击「开始检测」")
            p.end()
            return
        r = self.rect()
        scaled = self._pix.scaled(r.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        x = r.x() + (r.width() - scaled.width()) // 2
        y = r.y() + (r.height() - scaled.height()) // 2
        p.drawPixmap(x, y, scaled)
        p.end()


class TimelineWidget(QWidget):
    seekRequested = Signal(float)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.segments: list[dict] = []
        self.duration = 1.0
        self.playhead = 0.0
        self.setMinimumHeight(92)
        self.setMaximumHeight(110)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.setMouseTracking(True)
        self._hover_t = None

    def set_data(self, segments, duration: float, playhead: float = 0.0):
        self.segments = segments or []
        self.duration = max(float(duration), 1e-3)
        self.playhead = max(0.0, min(float(playhead), self.duration))
        self.update()

    def set_playhead(self, t: float):
        self.playhead = max(0.0, min(float(t), self.duration))
        self.update()

    def _time_rect(self) -> QRectF:
        return QRectF(12, 28, self.width() - 24, 28)

    def _t_from_x(self, x: float) -> float:
        r = self._time_rect()
        if r.width() <= 0:
            return 0.0
        u = (x - r.x()) / r.width()
        return max(0.0, min(1.0, u)) * self.duration

    def mousePressEvent(self, ev):
        if ev.button() == Qt.LeftButton:
            t = self._t_from_x(ev.position().x())
            self.set_playhead(t)
            self.seekRequested.emit(t)

    def mouseMoveEvent(self, ev):
        self._hover_t = self._t_from_x(ev.position().x())
        self.update()

    def leaveEvent(self, ev):
        self._hover_t = None
        self.update()

    def paintEvent(self, ev):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, True)
        p.fillRect(self.rect(), QColor(PANEL))
        p.setPen(QColor(BORDER))
        p.drawLine(0, 0, self.width(), 0)

        p.setPen(QColor(ACCENT2))
        p.setFont(QFont("Microsoft YaHei", 9, QFont.DemiBold))
        p.drawText(12, 18, "时  间  轴")

        # legend
        legend = [(ALARM_C, "警报"), (SUSPECT_C, "可疑"), (NORMAL_C, "正常")]
        lx = self.width() - 12
        for color, name in reversed(legend):
            lx -= 58
            p.setBrush(color)
            p.setPen(Qt.NoPen)
            p.drawRoundedRect(QRectF(lx, 8, 12, 12), 2, 2)
            p.setPen(QColor(TEXT))
            p.setFont(QFont("Microsoft YaHei", 9))
            p.drawText(QRectF(lx + 16, 4, 40, 20), Qt.AlignVCenter | Qt.AlignLeft, name)

        track = self._time_rect()
        p.setBrush(QColor("#111"))
        p.setPen(QPen(QColor(BORDER), 1))
        p.drawRoundedRect(track, 3, 3)

        color_map = {"alarm": ALARM_C, "suspect": SUSPECT_C, "normal": NORMAL_C}
        for seg in self.segments:
            t0, t1 = seg["t0"], seg["t1"]
            x0 = track.x() + (t0 / self.duration) * track.width()
            x1 = track.x() + (t1 / self.duration) * track.width()
            rec = QRectF(x0, track.y() + 2, max(1.5, x1 - x0), track.height() - 4)
            c = QColor(color_map.get(seg["level"], NORMAL_C))
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            p.drawRect(rec)

        # ticks
        p.setPen(QColor(TEXT_DIM))
        p.setFont(QFont("Cascadia Mono", 8))
        n_ticks = 8
        for i in range(n_ticks + 1):
            t = self.duration * i / n_ticks
            x = track.x() + (i / n_ticks) * track.width()
            p.drawLine(QPointF(x, track.bottom() + 2), QPointF(x, track.bottom() + 7))
            mm, ss = divmod(t, 60.0)
            label = f"{int(mm):02d}:{int(ss):02d}"
            p.drawText(QRectF(x - 20, track.bottom() + 7, 40, 14), Qt.AlignHCenter, label)

        # playhead
        px = track.x() + (self.playhead / self.duration) * track.width()
        p.setPen(QPen(QColor("#ffffff"), 1.6))
        p.drawLine(QPointF(px, track.y() - 4), QPointF(px, track.bottom() + 4))
        p.setBrush(QColor("#ffffff"))
        p.setPen(Qt.NoPen)
        tri = [QPointF(px, track.y() - 4), QPointF(px - 5, track.y() - 12), QPointF(px + 5, track.y() - 12)]
        p.drawPolygon(tri)

        if self._hover_t is not None:
            hx = track.x() + (self._hover_t / self.duration) * track.width()
            p.setPen(QPen(QColor(200, 200, 200, 120), 1))
            p.drawLine(QPointF(hx, track.y()), QPointF(hx, track.bottom()))
            mm, ss = divmod(self._hover_t, 60.0)
            p.setPen(QColor(TEXT))
            p.setFont(QFont("Cascadia Mono", 8))
            p.drawText(QRectF(hx - 24, track.y() - 16, 48, 12), Qt.AlignCenter, f"{int(mm):02d}:{ss:05.2f}")
        p.end()


class Worker(QThread):
    log_line = Signal(str)
    frame_ready = Signal(object, object, int, int)  # bgr, record, done, total
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, engine: CorridorEngine, video: Path, out: Path, parent=None):
        super().__init__(parent)
        self.engine = engine
        self.video = video
        self.out = out
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def run(self):
        try:
            if not self.engine.ready:
                self.engine.log = lambda s: self.log_line.emit(s)
                self.engine.load_models()

            def on_frame(vis, rec, done, total):
                self.frame_ready.emit(vis, rec, done, total)

            result = self.engine.process_video(
                self.video,
                out_path=self.out,
                on_frame=on_frame,
                should_cancel=lambda: self._cancel,
            )
            self.finished_ok.emit(result)
        except Exception:
            self.failed.emit(traceback.format_exc())


class MainWindow(QMainWindow):
    def __init__(self, auto_input: Path | None = None, auto_run: bool = False,
                 quit_after: bool = False, screenshot_dir: Path | None = None):
        super().__init__()
        self.setWindowTitle("走廊综合监测  ·  火灾 / 烟雾  +  人群逃窜")
        self.resize(1480, 900)
        self.video_path: Path | None = None
        self.result: EngineResult | None = None
        self.engine = CorridorEngine()
        self.worker: Worker | None = None
        self.play_timer = QTimer(self)
        self.play_timer.setInterval(40)
        self.play_timer.timeout.connect(self._tick_play)
        self.play_cap = None
        self.play_index = 0
        self.playing = False
        self.auto_run = auto_run
        self.quit_after = quit_after
        self.screenshot_dir = Path(screenshot_dir) if screenshot_dir else SHOTS
        self._shots_taken = set()
        self._live_records = []

        self._build_ui()
        ensure_dirs()
        self._append_sys("走廊综合监测已启动。请打开本地视频文件。")
        self._append_sys("检测将同时运行火灾/烟雾 YOLO（带时序确认）与 RTMO + 自写 ST-GCN + 群体门控。")

        if auto_input:
            QTimer.singleShot(400, lambda: self._load_path(Path(auto_input)))
            if auto_run:
                QTimer.singleShot(900, self.start_detect)

    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # top bar
        top = QFrame()
        top.setObjectName("topBar")
        top.setFixedHeight(56)
        tlay = QHBoxLayout(top)
        tlay.setContentsMargins(16, 8, 16, 8)
        tlay.setSpacing(10)
        title = QLabel("走廊综合监测")
        title.setObjectName("title")
        sub = QLabel("FIRE  +  CROWD  PANIC")
        sub.setObjectName("subtitle")
        title_box = QVBoxLayout()
        title_box.setContentsMargins(0, 0, 0, 0)
        title_box.setSpacing(0)
        title_box.addWidget(title)
        title_box.addWidget(sub)
        tlay.addLayout(title_box)
        tlay.addSpacing(24)
        self.btn_open = QPushButton("打开视频")
        self.btn_open.clicked.connect(self.open_video)
        self.btn_run = QPushButton("开始检测")
        self.btn_run.setObjectName("accent")
        self.btn_run.setEnabled(False)
        self.btn_run.clicked.connect(self.start_detect)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setObjectName("danger")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self.cancel_detect)
        self.btn_play = QPushButton("播放")
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self.toggle_play)
        self.btn_stop = QPushButton("停止")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_play)
        tlay.addWidget(self.btn_open)
        tlay.addWidget(self.btn_run)
        tlay.addWidget(self.btn_cancel)
        tlay.addSpacing(8)
        tlay.addWidget(self.btn_play)
        tlay.addWidget(self.btn_stop)
        tlay.addStretch(1)
        self.file_label = QLabel("未选择文件")
        self.file_label.setObjectName("subtitle")
        tlay.addWidget(self.file_label)
        layout.addWidget(top)

        # mid split
        split = QSplitter(Qt.Horizontal)
        left = QFrame()
        left.setObjectName("panel")
        llay = QVBoxLayout(left)
        llay.setContentsMargins(0, 0, 0, 0)
        llay.setSpacing(0)
        head_l = QLabel("预  览")
        head_l.setObjectName("panelHeader")
        llay.addWidget(head_l)
        self.view = VideoView()
        llay.addWidget(self.view, 1)
        split.addWidget(left)

        right = QFrame()
        right.setObjectName("panel")
        rlay = QVBoxLayout(right)
        rlay.setContentsMargins(0, 0, 0, 0)
        rlay.setSpacing(0)
        head_r = QLabel("检  测  日  志")
        head_r.setObjectName("panelHeader")
        rlay.addWidget(head_r)
        self.terminal = QPlainTextEdit()
        self.terminal.setObjectName("terminal")
        self.terminal.setReadOnly(True)
        self.terminal.setLineWrapMode(QPlainTextEdit.NoWrap)
        rlay.addWidget(self.terminal, 1)
        split.addWidget(right)
        split.setSizes([1000, 480])
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        layout.addWidget(split, 1)

        # timeline
        self.timeline = TimelineWidget()
        self.timeline.seekRequested.connect(self.seek_to)
        layout.addWidget(self.timeline)

        # progress + status
        prog_wrap = QFrame()
        prog_wrap.setStyleSheet(f"background:#121212; border-top:1px solid {BORDER};")
        plow = QHBoxLayout(prog_wrap)
        plow.setContentsMargins(12, 6, 12, 6)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("待命")
        plow.addWidget(self.progress, 1)
        layout.addWidget(prog_wrap)

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("就绪")

        open_act = QAction("打开", self)
        open_act.setShortcut(QKeySequence.Open)
        open_act.triggered.connect(self.open_video)
        self.addAction(open_act)
        play_act = QAction("播放暂停", self)
        play_act.setShortcut(Qt.Key_Space)
        play_act.triggered.connect(self.toggle_play)
        self.addAction(play_act)

    def _append_sys(self, text: str):
        self.terminal.appendPlainText(text)
        self.terminal.verticalScrollBar().setValue(self.terminal.verticalScrollBar().maximum())

    def open_video(self):
        start = str(HALLWAY_VIDEOS if HALLWAY_VIDEOS.exists() else Path.home())
        path, _ = QFileDialog.getOpenFileName(
            self, "选择要检测的视频", start,
            "视频文件 (*.mp4 *.avi *.mov *.mkv *.MP4 *.AVI *.MOV *.MKV);;所有文件 (*.*)",
        )
        if path:
            self._load_path(Path(path))

    def _load_path(self, path: Path):
        if not path.exists():
            QMessageBox.warning(self, "无法打开", f"找不到文件:\n{path}")
            return
        self.stop_play()
        self.video_path = path
        self.result = None
        self.timeline.set_data([], 1.0, 0.0)
        self.file_label.setText(path.name)
        self.btn_run.setEnabled(True)
        self.btn_play.setEnabled(False)
        self._append_sys(f"[系统] 已导入: {path}")
        cap = cv2.VideoCapture(str(path))
        ok, frame = cap.read()
        cap.release()
        if ok:
            self.view.set_frame(frame)
        self.status.showMessage(f"已导入 {path.name}，点击「开始检测」处理整段视频")

    def start_detect(self):
        if not self.video_path:
            return
        self.stop_play()
        out = OUTPUTS / f"{self.video_path.stem}_monitor.mp4"
        self.worker = Worker(self.engine, self.video_path, out)
        self.worker.log_line.connect(self._append_sys)
        self.worker.frame_ready.connect(self._on_frame)
        self.worker.finished_ok.connect(self._on_done)
        self.worker.failed.connect(self._on_fail)
        self.btn_run.setEnabled(False)
        self.btn_open.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.btn_play.setEnabled(False)
        self.progress.setValue(0)
        self.progress.setFormat("正在检测 %p%")
        self.status.showMessage("正在可视化检测整段视频…")
        self._live_records = []
        self._append_sys("[系统] 开始整段检测")
        self.worker.start()

    def cancel_detect(self):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self._append_sys("[系统] 正在请求取消…")

    @Slot(object, object, int, int)
    def _on_frame(self, vis, rec: FrameRecord, done: int, total: int):
        self.view.set_frame(vis)
        self._append_sys(rec.log_line)
        pct = int(done * 100 / max(total, 1)) if total else 0
        self.progress.setValue(min(100, pct))
        self.progress.setFormat(f"检测中  {done}/{max(total, 0)}  帧  (%p%)")
        # live timeline from records accumulated so far is rebuilt at the end;
        # still move playhead.
        if total:
            dur = total / max((self.engine and 1), 1)
        self.status.showMessage(f"{LEVEL_CN.get(rec.level, rec.level)}  |  {rec.log_line[:80]}")
        self._live_records.append(rec)
        if total and (done % 5 == 0 or done == total) and len(self._live_records) >= 2:
            last = self._live_records[-1]
            first = self._live_records[0]
            dt = max(last.time_sec - first.time_sec, 1e-3)
            fps_est = (last.frame - first.frame) / dt
            dur = (total / max(fps_est, 1e-3)) if total else last.time_sec
            self.timeline.set_data(segments_from_records(self._live_records), max(dur, last.time_sec), last.time_sec)
        if self.auto_run and "mid" not in self._shots_taken and total and done >= total // 2:
            self._grab("ui_mid_process")
            self._shots_taken.add("mid")

    @Slot(object)
    def _on_done(self, result: EngineResult):
        self.result = result
        self.btn_cancel.setEnabled(False)
        self.btn_open.setEnabled(True)
        self.btn_run.setEnabled(True)
        self.progress.setValue(100)
        if result.cancelled:
            self.progress.setFormat("已取消")
            self.status.showMessage("检测已取消")
            return
        self.progress.setFormat("检测完成")
        segs = segments_from_records(result.records)
        dur = result.n_frames / max(result.fps, 1e-3)
        self.timeline.set_data(segs, dur, 0.0)
        self.btn_play.setEnabled(bool(result.output_path))
        self.btn_stop.setEnabled(bool(result.output_path))
        self.status.showMessage(
            f"完成  警报 {result.summary.get('alarm_frames', 0)} 帧 / "
            f"可疑 {result.summary.get('suspect_frames', 0)} 帧 / "
            f"正常 {result.summary.get('normal_frames', 0)} 帧"
        )
        self._append_sys("[系统] 可以播放带标注的视频，或点击时间轴定位。")
        self._open_play_cap()
        self._show_frame_at(0)
        self._grab("ui_after_detect")
        if self.auto_run:
            # start playback briefly then maybe quit
            self.toggle_play()
            if self.quit_after:
                QTimer.singleShot(2500, self._auto_finish)

    def _auto_finish(self):
        self._grab("ui_playing")
        if self.quit_after:
            QTimer.singleShot(400, QApplication.instance().quit)

    @Slot(str)
    def _on_fail(self, tb: str):
        self.btn_cancel.setEnabled(False)
        self.btn_open.setEnabled(True)
        self.btn_run.setEnabled(True)
        self.progress.setFormat("失败")
        self._append_sys("[错误]\n" + tb)
        QMessageBox.critical(self, "检测失败", tb[-1500:])

    def _open_play_cap(self):
        if self.play_cap is not None:
            self.play_cap.release()
            self.play_cap = None
        if not self.result or not self.result.output_path:
            return
        cap = cv2.VideoCapture(self.result.output_path)
        if cap.isOpened():
            self.play_cap = cap
            interval = int(round(1000.0 / max(self.result.fps, 1.0)))
            self.play_timer.setInterval(max(16, interval))

    def toggle_play(self):
        if not self.result or not self.result.output_path:
            return
        if self.playing:
            self.playing = False
            self.play_timer.stop()
            self.btn_play.setText("播放")
            return
        if self.play_cap is None:
            self._open_play_cap()
        self.playing = True
        self.btn_play.setText("暂停")
        self.play_timer.start()

    def stop_play(self):
        self.playing = False
        self.play_timer.stop()
        self.btn_play.setText("播放")
        self.play_index = 0
        if self.play_cap is not None:
            self.play_cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.timeline.set_playhead(0.0)

    def _tick_play(self):
        if self.play_cap is None:
            return
        ok, frame = self.play_cap.read()
        if not ok:
            self.stop_play()
            return
        self.play_index = int(self.play_cap.get(cv2.CAP_PROP_POS_FRAMES))
        self.view.set_frame(frame)
        if self.result:
            t = (self.play_index - 1) / max(self.result.fps, 1e-3)
            self.timeline.set_playhead(t)

    @Slot(float)
    def seek_to(self, t: float):
        if not self.result:
            return
        if self.play_cap is None:
            self._open_play_cap()
        if self.play_cap is None:
            return
        idx = int(round(t * self.result.fps))
        idx = max(0, min(idx, max(self.result.n_frames - 1, 0)))
        self.play_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.play_cap.read()
        if ok:
            self.view.set_frame(frame)
        self.play_index = idx
        self.timeline.set_playhead(idx / max(self.result.fps, 1e-3))

    def _show_frame_at(self, idx: int):
        if self.play_cap is None:
            return
        self.play_cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.play_cap.read()
        if ok:
            self.view.set_frame(frame)
            if self.result:
                self.timeline.set_playhead(idx / max(self.result.fps, 1e-3))

    def _grab(self, tag: str):
        try:
            self.raise_()
            self.activateWindow()
            ensure_dirs()
            dest_dir = self.screenshot_dir
            dest_dir.mkdir(parents=True, exist_ok=True)
            pix = self.grab()
            dest = dest_dir / f"{tag}.png"
            pix.save(str(dest), "PNG")
            self._append_sys(f"[系统] 已保存界面截图: {dest}")
        except Exception as exc:
            self._append_sys(f"[系统] 截图失败: {exc}")

    def closeEvent(self, ev):
        if self.worker and self.worker.isRunning():
            self.worker.cancel()
            self.worker.wait(2000)
        self.stop_play()
        if self.play_cap is not None:
            self.play_cap.release()
        ev.accept()


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="走廊综合监测")
    p.add_argument("--input", type=str, default=None, help="启动时自动打开的视频")
    p.add_argument("--auto-run", action="store_true", help="打开后自动开始检测")
    p.add_argument("--quit-after", action="store_true", help="检测并短播后退出（用于自动截图）")
    p.add_argument("--screenshot-dir", type=str, default=None)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    # High-DPI is default on Qt6; keep the UI sharp.
    app = QApplication(sys.argv if argv is None else [sys.argv[0]])
    app.setApplicationName("走廊综合监测")
    apply_dark(app)
    win = MainWindow(
        auto_input=Path(args.input) if args.input else None,
        auto_run=bool(args.auto_run),
        quit_after=bool(args.quit_after),
        screenshot_dir=Path(args.screenshot_dir) if args.screenshot_dir else None,
    )
    win.show()
    if not args.auto_run:
        # grab an idle shot shortly after show for the report
        QTimer.singleShot(600, lambda: win._grab("ui_idle"))
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
