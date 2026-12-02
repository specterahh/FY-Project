# -*- coding: utf-8 -*-
"""
Temporal fire / smoke confirmation.

The original fire project used a single-frame YOLOv8 threshold (conf=0.25)
to decide whether a picture contained fire or smoke. That flickers on
corridor lamps, door handles, bins and overexposed highlights, and can
also miss a brief true flame that dips under the threshold for one frame.

This module does not change the trained weights. It only post-processes
detections with:

  * class-specific confidence and minimum box area
  * a cheap colour support score (flame hues vs overexposed white lights;
    extended grayish regions vs bright fixtures for smoke)
  * IoU tracking across time
  * persistence + hit-rate before a track is confirmed
  * hysteresis so a confirmed alarm does not chatter on and off

Confirmed fire, or sufficiently large and persistent smoke, raises a fire
alarm. Short-lived or low-quality detections are only "suspicious".
Zero false-alarm / zero miss is not claimed; residual risks are documented
in the README after on-machine tests.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np


def _iou(a, b) -> float:
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ba = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    den = aa + ba - inter
    return inter / den if den > 0 else 0.0


def _clip_box(box, w, h):
    x1, y1, x2, y2 = box
    x1 = int(max(0, min(w - 1, x1)))
    y1 = int(max(0, min(h - 1, y1)))
    x2 = int(max(x1 + 1, min(w, x2)))
    y2 = int(max(y1 + 1, min(h, y2)))
    return x1, y1, x2, y2



def _containment(inner, outer) -> float:
    """Fraction of `inner` area that lies inside `outer`."""
    x1, y1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    x2, y2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area = max(0.0, inner[2] - inner[0]) * max(0.0, inner[3] - inner[1])
    return inter / max(area, 1e-6)


def fire_color_score(frame_bgr, box) -> float:
    """Fraction of box pixels that look like flame, penalising clipped whites."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = _clip_box(box, w, h)
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    flame = (((hue <= 25) | (hue >= 160)) & (sat >= 70) & (val >= 50) & (val <= 250))
    white = (sat < 40) & (val > 230)
    return float(flame.mean()) * (1.0 - 0.85 * float(white.mean()))


def smoke_color_score(frame_bgr, box) -> float:
    """Extended grayish / hazy region, not a bright lamp or a tiny dark object."""
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = _clip_box(box, w, h)
    roi = frame_bgr[y1:y2, x1:x2]
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:, :, 1], hsv[:, :, 2]
    haze = (sat < 90) & (val >= 30) & (val <= 200)
    bright = val > 220
    return float(haze.mean()) * (1.0 - float(bright.mean()))


@dataclass
class Detection:
    cls: str
    conf: float
    box: tuple
    area_ratio: float
    color_score: float


@dataclass
class Track:
    tid: int
    cls: str
    box: tuple
    last_frame: int
    first_frame: int
    hits: int = 1
    miss: int = 0
    confs: deque = field(default_factory=lambda: deque(maxlen=60))
    color_scores: deque = field(default_factory=lambda: deque(maxlen=60))
    areas: deque = field(default_factory=lambda: deque(maxlen=60))
    frames: deque = field(default_factory=lambda: deque(maxlen=60))

    def duration_sec(self, fps: float) -> float:
        if len(self.frames) < 2:
            return 0.0
        return max(0.0, (self.frames[-1] - self.frames[0]) / max(fps, 1e-6))

    def hit_rate(self) -> float:
        if len(self.frames) < 2:
            return 1.0 if self.hits else 0.0
        span = int(self.frames[-1] - self.frames[0]) + 1
        return self.hits / max(span, 1)

    def median_conf(self) -> float:
        return float(np.median(self.confs)) if self.confs else 0.0

    def median_color(self) -> float:
        return float(np.median(self.color_scores)) if self.color_scores else 0.0

    def median_area(self) -> float:
        return float(np.median(self.areas)) if self.areas else 0.0


class FireSmokeGate:
    def __init__(
        self,
        fps: float = 25.0,
        fire_conf: float = 0.38,
        smoke_conf: float = 0.42,
        fire_min_area: float = 0.0008,
        fire_confirm_area: float = 0.0030,
        smoke_min_area: float = 0.0060,
        smoke_confirm_area: float = 0.0150,
        fire_persist_sec: float = 0.70,
        smoke_persist_sec: float = 1.10,
        suspect_sec: float = 0.25,
        hold_sec: float = 0.90,
        min_hit_rate: float = 0.45,
        fire_color_min: float = 0.12,
        smoke_color_min: float = 0.20,
        iou_match: float = 0.15,
        max_miss: int = 12,
    ):
        self.fps = float(fps) if fps and fps > 1e-3 else 25.0
        self.fire_conf = fire_conf
        self.smoke_conf = smoke_conf
        self.fire_min_area = fire_min_area
        self.fire_confirm_area = fire_confirm_area
        self.smoke_min_area = smoke_min_area
        self.smoke_confirm_area = smoke_confirm_area
        self.fire_persist_sec = fire_persist_sec
        self.smoke_persist_sec = smoke_persist_sec
        self.suspect_sec = suspect_sec
        self.hold_sec = hold_sec
        self.min_hit_rate = min_hit_rate
        self.fire_color_min = fire_color_min
        self.smoke_color_min = smoke_color_min
        self.iou_match = iou_match
        self.max_miss = max_miss
        self.tracks: list[Track] = []
        self._next_id = 1
        self._hold = 0
        self.last_reason = "尚未检测到火或烟"
        self._confirmed_reason = ""
        self._confirmed_reason = ""
        win = max(8, int(round(self.fire_persist_sec * self.fps)))
        self._fire_win: deque = deque(maxlen=win)
        self._smoke_win: deque = deque(maxlen=max(8, int(round(self.smoke_persist_sec * self.fps))))

    def reset(self, fps: float | None = None) -> None:
        if fps:
            self.fps = float(fps) if fps > 1e-3 else 25.0
        self.tracks = []
        self._next_id = 1
        self._hold = 0
        self.last_reason = "尚未检测到火或烟"
        self._confirmed_reason = ""
        self._fire_win = deque(maxlen=max(8, int(round(self.fire_persist_sec * self.fps))))
        self._smoke_win = deque(maxlen=max(8, int(round(self.smoke_persist_sec * self.fps))))

    def parse_yolo(self, result, frame_bgr) -> list[Detection]:
        dets: list[Detection] = []
        if result is None or result.boxes is None or len(result.boxes) == 0:
            return dets
        h, w = frame_bgr.shape[:2]
        area_frame = float(max(h * w, 1))
        names = result.names or {0: "smoke", 1: "fire"}
        for b in result.boxes:
            cls_id = int(b.cls.item())
            label = names.get(cls_id, str(cls_id))
            if label not in ("fire", "smoke"):
                # be robust to name order
                label = "fire" if cls_id == 1 else "smoke"
            conf = float(b.conf.item())
            x1, y1, x2, y2 = [float(v) for v in b.xyxy[0].tolist()]
            box = (x1, y1, x2, y2)
            area_ratio = max(0.0, (x2 - x1) * (y2 - y1)) / area_frame
            if label == "fire":
                if conf < self.fire_conf * 0.70 or area_ratio < self.fire_min_area:
                    continue
                color = fire_color_score(frame_bgr, box)
            else:
                if conf < self.smoke_conf * 0.70 or area_ratio < self.smoke_min_area:
                    continue
                color = smoke_color_score(frame_bgr, box)
            dets.append(Detection(label, conf, box, area_ratio, color))
        return dets

    def _associate(self, dets: list[Detection], fidx: int) -> None:
        unused = set(range(len(dets)))
        for tr in self.tracks:
            best_i, best_ov = -1, self.iou_match
            for i in list(unused):
                d = dets[i]
                if d.cls != tr.cls:
                    continue
                ov = _iou(tr.box, d.box)
                if ov > best_ov:
                    best_ov, best_i = ov, i
            if best_i >= 0:
                d = dets[best_i]
                tr.box = d.box
                tr.last_frame = fidx
                tr.hits += 1
                tr.miss = 0
                tr.confs.append(d.conf)
                tr.color_scores.append(d.color_score)
                tr.areas.append(d.area_ratio)
                tr.frames.append(fidx)
                unused.discard(best_i)
            else:
                tr.miss += 1
        self.tracks = [t for t in self.tracks if t.miss <= self.max_miss]
        for i in unused:
            d = dets[i]
            tr = Track(
                tid=self._next_id,
                cls=d.cls,
                box=d.box,
                last_frame=fidx,
                first_frame=fidx,
            )
            tr.confs.append(d.conf)
            tr.color_scores.append(d.color_score)
            tr.areas.append(d.area_ratio)
            tr.frames.append(fidx)
            self._next_id += 1
            self.tracks.append(tr)

    def _is_confirmed_fire(self, tr: Track) -> bool:
        if tr.cls != "fire":
            return False
        if tr.duration_sec(self.fps) < self.fire_persist_sec:
            return False
        if tr.hit_rate() < self.min_hit_rate:
            return False
        if tr.median_conf() < self.fire_conf:
            return False
        if tr.median_color() < self.fire_color_min:
            return False
        area = tr.median_area()
        color = tr.median_color()
        conf = tr.median_conf()
        if area >= self.fire_confirm_area and color >= self.fire_color_min:
            return True
        # slightly smaller but strongly flame-coloured
        if area >= self.fire_min_area * 1.5 and color >= 0.28 and conf >= 0.50:
            return True
        # high-confidence, large box can waive a weak colour score
        # (pale / overexposed flame). Tiny ceiling lights still fail area.
        if area >= self.fire_confirm_area and conf >= 0.70:
            return True
        return False

    def _is_confirmed_smoke(self, tr: Track) -> bool:
        if tr.cls != "smoke":
            return False
        if tr.duration_sec(self.fps) < self.smoke_persist_sec:
            return False
        if tr.hit_rate() < self.min_hit_rate:
            return False
        if tr.median_conf() < self.smoke_conf:
            return False
        if tr.median_color() < self.smoke_color_min:
            return False
        return tr.median_area() >= self.smoke_confirm_area

    def _is_suspect(self, tr: Track) -> bool:
        if tr.duration_sec(self.fps) < self.suspect_sec and tr.hits < max(3, int(round(0.2 * self.fps))):
            return False
        if tr.cls == "fire":
            # Tiny lamp-sized boxes may flicker for a long time; they stay
            # off the suspect track unless they are close to confirmable size.
            return (tr.median_conf() >= self.fire_conf * 0.85
                    and tr.median_area() >= self.fire_confirm_area * 0.8)
        return tr.median_conf() >= self.smoke_conf * 0.85 and tr.median_area() >= self.smoke_min_area

    def update(self, frame_bgr, yolo_result, fidx: int, person_boxes=None) -> dict[str, Any]:
        dets = self.parse_yolo(yolo_result, frame_bgr)
        # Small fire boxes almost entirely inside a tracked person are often
        # hands, reddish clothing or carried objects — not a corridor fire.
        # A person actually on fire would typically produce a larger region.
        person_boxes = list(person_boxes or [])
        if person_boxes:
            expanded = []
            for pb in person_boxes:
                x1, y1, x2, y2 = pb
                bw, bh = x2 - x1, y2 - y1
                expanded.append((x1 - 0.2 * bw, y1 - 0.2 * bh, x2 + 0.2 * bw, y2 + 0.2 * bh))
            kept = []
            for d in dets:
                if d.cls == "fire" and d.area_ratio < 0.012:
                    if any(_containment(d.box, pb) >= 0.45 for pb in expanded):
                        continue
                kept.append(d)
            dets = kept
        self._associate(dets, fidx)

        confirmed_fire = [t for t in self.tracks if t.last_frame == fidx and self._is_confirmed_fire(t)]
        confirmed_smoke = [t for t in self.tracks if t.last_frame == fidx and self._is_confirmed_smoke(t)]
        suspects = [
            t for t in self.tracks
            if t.last_frame == fidx and t not in confirmed_fire and t not in confirmed_smoke and self._is_suspect(t)
        ]

        # Scene-level window: flickering flame often breaks a single IoU track.
        # If quality fire/smoke evidence occupies enough of a short window,
        # confirm even when individual tracks are short.
        live = [t for t in self.tracks if t.last_frame == fidx]
        fire_quality = any(
            t.cls == "fire"
            and t.median_conf() >= self.fire_conf
            and t.median_area() >= self.fire_confirm_area
            and (t.median_color() >= self.fire_color_min or t.median_conf() >= 0.70)
            for t in live
        )
        smoke_quality = any(
            t.cls == "smoke"
            and t.median_conf() >= self.smoke_conf
            and t.median_area() >= self.smoke_confirm_area
            and t.median_color() >= self.smoke_color_min
            for t in live
        )
        self._fire_win.append(bool(fire_quality))
        self._smoke_win.append(bool(smoke_quality))
        scene_fire = (len(self._fire_win) >= self._fire_win.maxlen and
                      (sum(self._fire_win) / max(len(self._fire_win), 1)) >= self.min_hit_rate)
        scene_smoke = (len(self._smoke_win) >= self._smoke_win.maxlen and
                       (sum(self._smoke_win) / max(len(self._smoke_win), 1)) >= self.min_hit_rate)
        if scene_fire and not confirmed_fire and live:
            confirmed_fire = [t for t in live if t.cls == "fire"] or live[:1]
        if scene_smoke and not confirmed_smoke and live:
            confirmed_smoke = [t for t in live if t.cls == "smoke"] or live[:1]

        raw_alarm = bool(confirmed_fire) or bool(confirmed_smoke)
        if raw_alarm:
            self._hold = int(round(self.hold_sec * self.fps))
        else:
            self._hold = max(0, self._hold - 1)
        alarm = self._hold > 0

        if confirmed_fire and confirmed_smoke:
            reason = (
                f"确认火灾 {len(confirmed_fire)} 处且伴随持续烟雾 "
                f"(火 conf={confirmed_fire[0].median_conf():.2f})"
            )
        elif confirmed_fire:
            t = confirmed_fire[0]
            reason = (
                f"确认火灾: 持续 {t.duration_sec(self.fps):.1f}s, "
                f"中位置信度 {t.median_conf():.2f}, 色彩支持 {t.median_color():.2f}"
            )
        elif confirmed_smoke:
            t = confirmed_smoke[0]
            reason = (
                f"确认大范围持续烟雾: 持续 {t.duration_sec(self.fps):.1f}s, "
                f"中位置信度 {t.median_conf():.2f}, 面积 {t.median_area()*100:.1f}%"
            )
        elif suspects:
            t = suspects[0]
            reason = (
                f"可疑{('火' if t.cls=='fire' else '烟')}: "
                f"已持续 {t.duration_sec(self.fps):.1f}s / 待确认, "
                f"conf={t.median_conf():.2f}"
            )
        elif any(t.last_frame == fidx for t in self.tracks):
            reason = "有瞬时检测，未达到持续与面积条件"
        else:
            reason = "未检测到火或烟"

        if raw_alarm:
            self._confirmed_reason = reason
        if alarm and not raw_alarm:
            base = self._confirmed_reason or reason
            if base.startswith("警报保持: "):
                base = base[len("警报保持: "):]
            reason = "警报保持: " + base
        self.last_reason = reason

        if alarm:
            level = "alarm"
        elif suspects:
            level = "suspect"
        else:
            level = "normal"

        live = [t for t in self.tracks if t.last_frame == fidx]
        return {
            "level": level,
            "alarm": alarm,
            "raw_alarm": raw_alarm,
            "confirmed_fire": bool(confirmed_fire),
            "confirmed_smoke": bool(confirmed_smoke),
            "n_fire_tracks": sum(1 for t in live if t.cls == "fire"),
            "n_smoke_tracks": sum(1 for t in live if t.cls == "smoke"),
            "reason": reason,
            "dets": dets,
            "tracks": live,
            "confirmed_ids": {t.tid for t in confirmed_fire + confirmed_smoke},
            "suspect_ids": {t.tid for t in suspects},
        }
