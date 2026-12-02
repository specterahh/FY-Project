# -*- coding: utf-8 -*-
"""Combined fire + crowd-panic inference engine used by the desktop UI."""
from __future__ import annotations

import json
import sys
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
import torch

from fire_logic import FireSmokeGate
from paths_app import (
    CROWD_PANIC,
    FIRE_WEIGHTS,
    OUTPUTS,
    add_crowd_panic_to_path,
    ensure_dirs,
    ffmpeg_exe,
)


def _load_crowd():
    add_crowd_panic_to_path()
    from extract_skeletons import (
        SimpleTracker, bbox_from_kpts, draw_skeleton, load_rtmo, parse_rtmo, T_LEN,
    )
    from infer_panic import (
        group_gate, load_stgcn, mid_hip, predict_action, suppress_duplicate_people,
        transcode_h264,
    )
    from verify_gpu import pick_device
    return {
        "SimpleTracker": SimpleTracker,
        "bbox_from_kpts": bbox_from_kpts,
        "draw_skeleton": draw_skeleton,
        "load_rtmo": load_rtmo,
        "parse_rtmo": parse_rtmo,
        "T_LEN": T_LEN,
        "group_gate": group_gate,
        "load_stgcn": load_stgcn,
        "mid_hip": mid_hip,
        "predict_action": predict_action,
        "suppress_duplicate_people": suppress_duplicate_people,
        "transcode_h264": transcode_h264,
        "pick_device": pick_device,
    }


def choose_work_size(w: int, h: int, long_edge: int = 1280) -> tuple[int, int]:
    if max(w, h) <= long_edge:
        return w, h
    scale = long_edge / float(max(w, h))
    return int(round(w * scale)), int(round(h * scale))


def _chinese_font(size: int):
    from PIL import ImageFont
    for p in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                continue
    return ImageFont.load_default()


def put_cn_text(img, text, org, color=(255, 255, 255), size=22, stroke=1):
    """Draw Chinese text with a system font. `color` is BGR."""
    from PIL import Image, ImageDraw
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    draw = ImageDraw.Draw(pil)
    font = _chinese_font(size)
    fill = (int(color[2]), int(color[1]), int(color[0]))
    x, y = int(org[0]), int(org[1])
    if stroke:
        draw.text((x, y), text, font=font, fill=fill, stroke_width=stroke, stroke_fill=(0, 0, 0))
    else:
        draw.text((x, y), text, font=font, fill=fill)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def combine_level(fire_level: str, panic_alarm: bool, panic_pending: bool, n_runners: int) -> str:
    if fire_level == "alarm" or panic_alarm:
        return "alarm"
    if fire_level == "suspect" or panic_pending or n_runners >= 1:
        return "suspect"
    return "normal"


LEVEL_CN = {"alarm": "警报", "suspect": "可疑", "normal": "正常"}


@dataclass
class FrameRecord:
    frame: int
    time_sec: float
    level: str
    fire_alarm: bool
    panic_alarm: bool
    fire_reason: str
    panic_reason: str
    n_people: int
    n_runners: int
    n_fire: int
    n_smoke: int
    log_line: str


@dataclass
class EngineResult:
    input_path: str
    output_path: str | None
    fps: float
    n_frames: int
    width: int
    height: int
    records: list[FrameRecord] = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    cancelled: bool = False


class CorridorEngine:
    def __init__(self, log: Callable[[str], None] | None = None):
        self.log = log or (lambda s: print(s, flush=True))
        self._mods = None
        self.body = None
        self.stgcn = None
        self.stgcn_path = None
        self.yolo = None
        self.device = None
        self.yolo_device = "cpu"
        self.ready = False

    def _emit(self, msg: str) -> None:
        self.log(msg)

    def load_models(self) -> None:
        ensure_dirs()
        self._mods = _load_crowd()
        pick_device = self._mods["pick_device"]
        idx, names = pick_device()
        if idx is None:
            self.device = torch.device("cpu")
            self._emit("[系统] 未找到 ROCm GPU，ST-GCN 将在 CPU 上运行（会很慢）")
        else:
            torch.cuda.set_device(idx)
            self.device = torch.device(f"cuda:{idx}")
            self._emit(f"[系统] ST-GCN / YOLO 设备: cuda:{idx} ({names[idx] if idx < len(names) else names})")
            if names:
                self._emit("[系统] 可见 GPU: " + ", ".join(f"{i}:{n}" for i, n in enumerate(names)))

        self._emit("[系统] 正在加载 RTMO-m（ONNX + DirectML）...")
        self.body, meta = self._mods["load_rtmo"]()
        self._emit(f"[系统] RTMO 就绪: backend={meta.get('backend')} device={meta.get('device')} mode={meta.get('mode')}")

        self._emit("[系统] 正在加载自写 ST-GCN（优先 v3 权重）...")
        self.stgcn, self.stgcn_path, ckpt = self._mods["load_stgcn"](self.device)
        self._emit(
            f"[系统] ST-GCN 权重 {self.stgcn_path.name}  epoch={ckpt.get('epoch')} version={ckpt.get('version')}"
        )

        if not FIRE_WEIGHTS.exists():
            raise FileNotFoundError(f"未找到火灾权重（只读加载）: {FIRE_WEIGHTS}")
        from ultralytics import YOLO
        self._emit(f"[系统] 正在加载火灾 YOLO: {FIRE_WEIGHTS}")
        self.yolo = YOLO(str(FIRE_WEIGHTS))
        # Prefer the same discrete GPU; fall back to CPU if ROCm path errors out.
        self.yolo_device = str(self.device) if self.device.type == "cuda" else "cpu"
        try:
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self.yolo.predict(dummy, conf=0.4, imgsz=640, device=self.yolo_device, verbose=False)
            self._emit(f"[系统] 火灾 YOLO 预热完成（device={self.yolo_device}）")
        except Exception as exc:
            self._emit(f"[系统] YOLO 在 {self.yolo_device} 上预热失败，改用 CPU: {exc}")
            self.yolo_device = "cpu"
            dummy = np.zeros((640, 640, 3), dtype=np.uint8)
            self.yolo.predict(dummy, conf=0.4, imgsz=640, device="cpu", verbose=False)
            self._emit("[系统] 火灾 YOLO 已在 CPU 上就绪")
        self.ready = True

    def process_video(
        self,
        video_path: str | Path,
        out_path: str | Path | None = None,
        long_edge: int = 1280,
        on_frame: Callable[[np.ndarray, FrameRecord, int, int], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
        write_video: bool = True,
        transcode: bool = True,
    ) -> EngineResult:
        if not self.ready:
            self.load_models()
        mods = self._mods
        path = Path(video_path)
        if not path.exists():
            raise FileNotFoundError(path)

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            raise RuntimeError(f"无法打开视频: {path}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        if src_fps < 1:
            src_fps = 25.0
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        work_w, work_h = choose_work_size(src_w, src_h, long_edge)

        ensure_dirs()
        if out_path is None:
            out_path = OUTPUTS / f"{path.stem}_monitor.mp4"
        out_path = Path(out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        raw_path = out_path.with_name(out_path.stem + "_raw_mp4v.mp4") if (write_video and transcode) else out_path

        writer = None
        if write_video:
            writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), src_fps, (work_w, work_h))

        self._emit(
            f"[系统] 开始处理: {path.name}  源={src_w}x{src_h}@{src_fps:.2f}fps  "
            f"共{total}帧  工作分辨率={work_w}x{work_h}"
        )

        fire_gate = FireSmokeGate(fps=src_fps)
        tracker = mods["SimpleTracker"]()
        history = defaultdict(lambda: {
            "kpts": deque(maxlen=mods["T_LEN"] + 8),
            "scores": deque(maxlen=mods["T_LEN"] + 8),
            "pos": deque(maxlen=mods["T_LEN"] + 8),
            "frames": deque(maxlen=mods["T_LEN"] + 8),
        })
        persist = max(8, int(round(0.8 * src_fps)))
        min_hist = max(12, int(round(0.4 * src_fps)))
        alarm_hold = 0
        last_panic_reason = "初始化"
        spreads = deque(maxlen=15)
        records: list[FrameRecord] = []

        fidx = 0
        cancelled = False
        while True:
            if should_cancel and should_cancel():
                cancelled = True
                self._emit("[系统] 用户取消处理")
                break
            ok, frame = cap.read()
            if not ok:
                break
            if (frame.shape[1], frame.shape[0]) != (work_w, work_h):
                frame = cv2.resize(frame, (work_w, work_h), interpolation=cv2.INTER_AREA)

            yolo_res = self.yolo.predict(
                frame, conf=0.25, imgsz=640, device=self.yolo_device, verbose=False,
            )[0]

            people = mods["parse_rtmo"](self.body(frame), frame)
            dets = []
            for kp, sc in people:
                bbox = mods["bbox_from_kpts"](kp, sc)
                if bbox is not None:
                    dets.append((bbox, kp, sc))
            dets = mods["suppress_duplicate_people"](dets, work_w)
            live_raw = tracker.update(dets)
            person_boxes = [bbox for (_tid, _kp, _sc, bbox) in live_raw if bbox is not None]
            fire_info = fire_gate.update(frame, yolo_res, fidx, person_boxes=person_boxes)

            states = []
            live_draw = []
            n_walk = n_run = 0
            for tid, kp, sc, bbox in live_raw:
                hist = history[tid]
                hist["kpts"].append(kp)
                hist["scores"].append(sc)
                pos = mods["mid_hip"](kp, sc)
                hist["pos"].append(pos)
                hist["frames"].append(fidx)
                p_run, label = mods["predict_action"](
                    self.stgcn, self.device, list(hist["kpts"]), list(hist["scores"]),
                )
                speed = 0.0
                speed_bh = 0.0
                direction = None
                n_vis = int(np.sum(np.asarray(sc) >= 0.3))
                reliable = (len(hist["kpts"]) >= min_hist) and (n_vis >= 8)
                scale = 40.0
                if sc[5] > 0.2 and sc[6] > 0.2:
                    scale = float(np.linalg.norm(kp[5] - kp[6]))
                scale = max(scale, 8.0)
                bh = float(bbox[3] - bbox[1]) if bbox is not None else 0.0
                if len(hist["pos"]) >= 5:
                    delta = hist["pos"][-1] - hist["pos"][-5]
                    dt = (hist["frames"][-1] - hist["frames"][-5]) / src_fps
                    if dt > 1e-3:
                        vel = delta / dt
                        speed = float(np.linalg.norm(vel) / scale)
                        if bh >= 8.0:
                            speed_bh = float(np.linalg.norm(vel) / bh)
                        if np.linalg.norm(vel) > 1e-3:
                            direction = vel / (np.linalg.norm(vel) + 1e-8)
                if reliable:
                    if label == "run":
                        n_run += 1
                    elif label == "walk":
                        n_walk += 1
                states.append({
                    "tid": tid,
                    "p_run": p_run if reliable else 0.0,
                    "speed": speed,
                    "speed_bh": speed_bh,
                    "direction": direction,
                    "pos": pos,
                    "scatter": 0.0,
                    "reliable": reliable,
                })
                live_draw.append((tid, kp, sc, bbox, p_run, label, reliable))

            if len(states) >= 2:
                pos = np.stack([s["pos"] for s in states], axis=0)
                diag = float(np.hypot(work_w, work_h))
                spread = float(np.mean(np.linalg.norm(pos - pos.mean(axis=0), axis=1)) / max(diag, 1.0))
                spreads.append(spread)
                if len(spreads) >= 8:
                    scatter_val = spread - float(np.mean(list(spreads)[:5]))
                    for s in states:
                        s["scatter"] = scatter_val
            else:
                spreads.clear()

            raw_alarm, panic_reason, details = mods["group_gate"](states, src_fps, min_people=2)
            if raw_alarm:
                alarm_hold += 1
            else:
                alarm_hold = max(0, alarm_hold - 2)
            panic_alarm = alarm_hold >= persist
            panic_pending = (not panic_alarm) and (raw_alarm or alarm_hold > 0)
            if panic_alarm:
                last_panic_reason = panic_reason
            elif raw_alarm:
                last_panic_reason = f"待确认 ({alarm_hold}/{persist}) {panic_reason}"
            else:
                last_panic_reason = panic_reason

            level = combine_level(
                fire_info["level"], panic_alarm, panic_pending, int(details.get("n_runners", 0)),
            )
            vis = self._annotate(
                frame, live_draw, fire_info, panic_alarm, last_panic_reason, level,
            )
            if writer is not None:
                writer.write(vis)

            tsec = fidx / src_fps
            log_line = self._format_log(
                fidx, tsec, fire_info, last_panic_reason, details,
                n_walk, n_run, level, panic_alarm, panic_pending,
            )
            rec = FrameRecord(
                frame=fidx,
                time_sec=tsec,
                level=level,
                fire_alarm=bool(fire_info["alarm"]),
                panic_alarm=bool(panic_alarm),
                fire_reason=fire_info["reason"],
                panic_reason=last_panic_reason,
                n_people=len(states),
                n_runners=int(details.get("n_runners", 0)),
                n_fire=int(fire_info["n_fire_tracks"]),
                n_smoke=int(fire_info["n_smoke_tracks"]),
                log_line=log_line,
            )
            records.append(rec)
            if on_frame is not None:
                on_frame(vis, rec, fidx + 1, total)
            fidx += 1

        cap.release()
        if writer is not None:
            writer.release()

        final_mp4 = None
        if write_video and not cancelled:
            if transcode:
                try:
                    self._emit("[系统] 正在转码为 H.264（libx264 + yuv420p + faststart）...")
                    mods["transcode_h264"](raw_path, out_path)
                    final_mp4 = str(out_path)
                    try:
                        raw_path.unlink()
                    except OSError:
                        pass
                    self._emit(f"[系统] 已写出标注视频: {out_path}")
                except Exception as exc:
                    self._emit(f"[系统] H.264 转码失败，保留 mp4v: {exc}")
                    final_mp4 = str(raw_path)
            else:
                final_mp4 = str(out_path)

        n = len(records)
        def _count(lv):
            return sum(1 for r in records if r.level == lv)
        summary = {
            "input": str(path),
            "output": final_mp4,
            "n_frames": n,
            "fps": src_fps,
            "src_size": [src_w, src_h],
            "work_size": [work_w, work_h],
            "alarm_frames": _count("alarm"),
            "suspect_frames": _count("suspect"),
            "normal_frames": _count("normal"),
            "fire_alarm_frames": sum(1 for r in records if r.fire_alarm),
            "panic_alarm_frames": sum(1 for r in records if r.panic_alarm),
            "stgcn_weights": str(self.stgcn_path),
            "fire_weights": str(FIRE_WEIGHTS),
            "cancelled": cancelled,
        }
        self._emit(
            f"[系统] 处理结束: 共{n}帧  警报{_count('alarm')}  可疑{_count('suspect')}  正常{_count('normal')}"
            + ("  （已取消）" if cancelled else "")
        )
        meta_path = (out_path if final_mp4 is None else Path(final_mp4)).with_suffix(".json")
        payload = {
            "summary": summary,
            "records": [
                {
                    "frame": r.frame,
                    "time_sec": r.time_sec,
                    "level": r.level,
                    "fire_alarm": r.fire_alarm,
                    "panic_alarm": r.panic_alarm,
                    "fire_reason": r.fire_reason,
                    "panic_reason": r.panic_reason,
                    "n_people": r.n_people,
                    "n_runners": r.n_runners,
                    "n_fire": r.n_fire,
                    "n_smoke": r.n_smoke,
                }
                for r in records
            ],
        }
        try:
            meta_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except OSError as exc:
            self._emit(f"[系统] 写入元数据失败: {exc}")

        return EngineResult(
            input_path=str(path),
            output_path=final_mp4,
            fps=src_fps,
            n_frames=n,
            width=work_w,
            height=work_h,
            records=records,
            summary=summary,
            cancelled=cancelled,
        )

    def _annotate(self, frame, live_draw, fire_info, panic_alarm, panic_reason, level):
        vis = frame.copy()
        confirmed = fire_info.get("confirmed_ids") or set()
        # fire / smoke boxes
        for tr in fire_info.get("tracks") or []:
            x1, y1, x2, y2 = [int(v) for v in tr.box]
            if tr.cls == "fire":
                color = (0, 0, 255) if tr.tid in confirmed else (0, 128, 255)
            else:
                color = (220, 220, 220) if tr.tid in confirmed else (160, 160, 160)
            thick = 3 if tr.tid in confirmed else 1
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
            conf = tr.median_conf()
            tag = f"{'火' if tr.cls=='fire' else '烟'} {conf:.2f}"
            vis = put_cn_text(vis, tag, (x1, max(4, y1 - 26)), color=color, size=18)

        draw_skeleton = self._mods["draw_skeleton"]
        for tid, kp, sc, bbox, p_run, label, reliable in live_draw:
            if label == "run":
                color = (0, 165, 255)
            elif label == "walk":
                color = (0, 220, 0)
            else:
                color = (180, 180, 180)
            vis = draw_skeleton(vis, kp, sc, color=color)
            x1, y1 = int(bbox[0]), int(bbox[1])
            lab = f"ID{tid} {label} {p_run:.2f}" + ("" if reliable else " ?")
            cv2.putText(vis, lab, (x1, max(16, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)

        h, w = vis.shape[:2]
        if level == "alarm":
            bg = (0, 0, 200)
            title = "警报"
        elif level == "suspect":
            bg = (0, 140, 200)
            title = "可疑"
        else:
            bg = (45, 130, 45)
            title = "正常"
        parts = []
        if fire_info.get("alarm"):
            parts.append("火灾/烟雾已确认")
        if panic_alarm:
            parts.append("群体逃窜已确认")
        if not parts:
            if fire_info.get("level") == "suspect":
                parts.append("火灾信号未确认")
            if "待确认" in (panic_reason or ""):
                parts.append("逃窜门控待确认")
            if not parts:
                parts.append("未触发警报")
        banner = "  |  ".join([title] + parts)
        cv2.rectangle(vis, (0, 0), (w, 44), bg, -1)
        vis = put_cn_text(vis, banner, (10, 8), color=(255, 255, 255), size=24)
        # second line with compact reasons
        sub = f"火: {fire_info['reason']}    逃窜: {panic_reason}"
        if len(sub) > 120:
            sub = sub[:120] + "…"
        vis = put_cn_text(vis, sub, (10, 48), color=(240, 240, 240), size=16)
        return vis

    def _format_log(self, fidx, tsec, fire_info, panic_reason, details,
                    n_walk, n_run, level, panic_alarm, panic_pending) -> str:
        mm, ss = divmod(tsec, 60.0)
        det_bits = []
        for d in fire_info.get("dets") or []:
            det_bits.append(f"{d.cls} {d.conf:.2f}(色{d.color_score:.2f},面积{d.area_ratio*100:.2f}%)")
        yolo_s = ", ".join(det_bits) if det_bits else "无"
        gate = "报警" if panic_alarm else ("待确认" if panic_pending else "未触发")
        return (
            f"[{int(mm):02d}:{ss:05.2f}][帧 {fidx:05d}][{LEVEL_CN[level]}]  "
            f"YOLO: {yolo_s}  |  人员 {details.get('n_people', 0)} "
            f"(walk {n_walk}, run {details.get('n_runners', n_run)})  "
            f"门控:{gate}  {panic_reason}  |  火判:{fire_info['reason']}"
        )


def segments_from_records(records: list[FrameRecord]) -> list[dict]:
    """Merge consecutive frames of the same level into timeline segments."""
    segs = []
    if not records:
        return segs
    start = records[0]
    prev = records[0]
    for rec in records[1:]:
        if rec.level != start.level:
            segs.append({
                "level": start.level,
                "t0": start.time_sec,
                "t1": rec.time_sec,
                "f0": start.frame,
                "f1": prev.frame,
            })
            start = rec
        prev = rec
    segs.append({
        "level": start.level,
        "t0": start.time_sec,
        "t1": records[-1].time_sec + (records[-1].time_sec - records[-2].time_sec if len(records) > 1 else 0.04),
        "f0": start.frame,
        "f1": records[-1].frame,
    })
    return segs
