# -*- coding: utf-8 -*-
"""Build 人群逃窜检测流程.docx in the same first-person narrative style as 流程.docx."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

from paths import ROOT, FY_PROJECT, LOGS, SHOTS, SAMPLES, OUTPUTS, ensure_dirs


def set_run_font(run, size=12, bold=False, name="宋体"):
    run.bold = bold
    run.font.size = Pt(size)
    run.font.name = name
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = rPr.makeelement(qn("w:rFonts"), {})
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), "Times New Roman" if name == "宋体" else name)
    rFonts.set(qn("w:hAnsi"), "Times New Roman" if name == "宋体" else name)
    rFonts.set(qn("w:eastAsia"), name)


def add_p(doc, text, size=12, bold=False, indent=True):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.space_after = Pt(6)
    pf.line_spacing = 1.3
    if indent:
        pf.first_line_indent = Cm(0.74)
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold)
    return p


def first_glob(folder, *patterns):
    folder = Path(folder)
    if not folder.exists():
        return None
    for pat in patterns:
        for hit in sorted(folder.glob(pat)):
            if hit.is_file() and hit.stat().st_size > 1000:
                return hit
    return None


def first_existing(*paths):
    for p in paths:
        if p is None:
            continue
        p = Path(p)
        if p.exists() and p.stat().st_size > 1000:
            return p
    return None


def add_img(doc, path, width_cm=14.2, caption=""):
    path = first_existing(path)
    if path is None:
        if caption:
            add_p(doc, "（此处原计划插入" + caption + "，文件未生成。）", size=10, indent=False)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = Cm(0)
    p.add_run().add_picture(str(path), width=Cm(width_cm))
    if caption:
        c = doc.add_paragraph()
        c.alignment = WD_ALIGN_PARAGRAPH.CENTER
        c.paragraph_format.first_line_indent = Cm(0)
        r = c.add_run(caption)
        set_run_font(r, size=10)


def load_json(path, default=None):
    path = Path(path)
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def fmt(v):
    if v is None or v == "":
        return "—"
    try:
        return f"{float(v):.3f}"
    except Exception:
        return str(v)


def build():
    ensure_dirs()
    doc = Document()
    sec = doc.sections[0]
    for side in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(sec, side, Cm(2.5))

    gpu = load_json(LOGS / "gpu_verify.json", {}) or {}
    train = load_json(LOGS / "train_summary.json", {}) or {}
    quali = load_json(LOGS / "qualitative_tests.json", {}) or {}
    rtmo = load_json(LOGS / "rtmo_backend.json", {}) or {}
    umn = load_json(LOGS / "umn_probe.json", {}) or {}
    skel = load_json(LOGS / "skeleton_extract.json", []) or []

    add_p(doc, "这是火灾烟雾检测毕设上新加的一项功能，不是另起一个题目。导师要求增加检测走廊里的人群是不是在慌忙逃窜。用途不只是火灾，持刀入侵或者别的突发情况也要能用。还明确要求不能一个员工急匆匆跑两步就报警。原来的火焰烟雾工程我没有改，虚拟环境、yolo_dataset、synthesized_final 和 train.py 都原样留着。新工作全部放在 FY Project\\crowd_panic 里。")

    add_p(doc, "先比较了几个能把人体骨骼画到画面上的方案。OpenPose 比较老，多人场景也慢。MediaPipe Pose 更偏向近景单人，走廊监控里一群人挤在一起不太合适。YOLO-Pose 也能出关键点，但这个功能我一开始就不打算再用 YOLO 来做，火灾那一支已经用了 YOLOv8，这里想换成另一条路线。最后选的是 RTMO 加 ST-GCN，再加一层群体门控。RTMO 是一阶段多人姿态，直接在摄像头画面上画骨架，不用先跑一个检测器再估姿态，走廊里人多的时候更合适。ST-GCN 吃的是骨骼序列，用来区分走路和跑。报警不由单人结果直接决定，必须在短时间窗口里有多个人同时出现奔跑或者疏散的运动模式，而且是同向跑开或者向四周散开，才会报警。只有一个人走得快或者跑步，一律当负样本，不报警。")

    add_p(doc, "机器是这台 Windows 11，处理器 9700X，显卡是 AMD Radeon RX 9070 XT，另外还有核显。系统里当时还没有装过 ROCm。原来火灾那套虚拟环境是 Python 3.15 加 CPU 版的 torch，不能拿来用。我另外用本机已经装好的 Python 3.12 在 crowd_panic 下面建了新的虚拟环境。当前用户不是管理员，所以按官方文档走了 pip 安装，没有改系统安全选项，也没有去设备管理器里关核显。ROCm 用的是官方源上的 rocm[libraries,device-gfx1201]==10.2.0，PyTorch 用的是配套的 torch 2.15.0+rocm10.2.0，以及对应的 torchvision 和 torchaudio，都指定了 device-gfx1201。")

    if gpu.get("ok"):
        add_p(doc, "装完之后没有只看设备列表。我写了 verify_gpu.py，在选中的卡上做了一次 2048 乘 2048 的矩阵乘法。结果是成功的。PyTorch 版本是 %s，HIP 版本是 %s，实际用到的设备是 %s，矩阵乘法耗时大约 %s 秒，结果张量在 %s 上。如果同时枚举到核显，脚本会优先选 9070 XT。环境检查的截图如下。" % (
            gpu.get("torch", "—"),
            gpu.get("hip", "—"),
            gpu.get("selected_name", "—"),
            fmt(gpu.get("matmul_seconds")),
            gpu.get("result_device", "cuda"),
        ))
    else:
        add_p(doc, "装完之后做了真实的 GPU 张量运算检查，没有通过。记录在 crowd_panic\\logs\\gpu_verify.json 里。后面如果训练没有在 9070 XT 上跑起来，我不会写成已经在显卡上训练成功。")

    add_img(doc, SHOTS / "01_gpu_env.png", caption="图1  本机环境与显卡信息")
    add_img(doc, SHOTS / "02_rocm_pytorch.png", caption="图2  ROCm 与 PyTorch 在 9070 XT 上的验证输出")

    add_p(doc, "数据不能去拍本楼走廊，这一点火灾那一支已经碰到过了。这次我写了一个采集脚本 collect_data.py，只走有明确研究或开放许可的来源，每条都记到 manifest 里，包括网址、许可、标题和用途。YouTube 没有爬。NTU RGB+D 要签字申请，直接跳过了，在 skipped_sources.md 里说明。Avenue、ShanghaiTech、PETS2009 现在下载页要么要注册要么不稳定，也没有干等。于利希行人动力学档案里的走廊实验很合适，但页面上没有给出采集器能直接匿名拉取的稳定链接，没有强行绕。Pixabay 和 Pexels 没有 API 密钥，所以没有去刮搜索页，只下了少量官方的单条 download 地址，另外复用了火灾课题里已经下好的走廊视频，只做只读拷贝。")

    n_frames = umn.get("frames_read") or umn.get("total_frames") or "—"
    expected = umn.get("expected_frames") or "—"
    add_p(doc, "主数据有三块。第一块是明尼苏达大学公开的 Unusual Crowd Activity，官方文件是 Crowd-Activity-All.avi。这套数据一共十一段，草坪、室内和大堂三种场景，每段都是先正常走、再突然四散跑开，室内那几段的机位比较接近抬高的监控视角。Windows 上 Schannel 不信任 InCommon 那张中间证书，我先核对证书的 CN 确实是 mha.cs.umn.edu，再从官方域名拉取，这件事记在清单备注里，不是把所有下载都改成忽略证书。切分时用了 2018 年 Machine Vision and Applications 一篇论文表 2 里公布的各段帧数和异常起始帧，并且在分界处左右各丢掉 15 帧，避免把过渡段标进训练。实际读到的总帧数是 %s，论文预期是 %s。第二块是 figshare 上 van der Wal 2020 的 Evacuation Videos Database，许可是 CC BY 4.0。这套里很多是从公开渠道汇集的真实疏散录像，我只挑了室内或建筑内部的，比如学校火警、地铁疏散、夜店和商场疏散，室外音乐节和比较刺激的袭击近景没有下。第三块是走廊视角的行人素材：Pexels 上单人走在走廊里、两人跑、学生在走廊里跑，再加原来课题里的空走廊或平静走廊。单人快走或跑步必须是报警的负样本，这一点在标注里单独留了出来。" % (n_frames, expected))

    add_p(doc, "划分训练、验证和测试时按视频来源切，没有把同一段视频的前后帧拆到不同集合里。UMN 的 indoor 第 5、第 8 段和 plaza 第 11 段留作测试，第 2、第 4、第 10 段作验证，其余训练。Pexels 和 Figshare 也按文件名固定划分。")

    add_img(doc, first_existing(SHOTS / "03_dataset_samples.png", first_glob(SAMPLES / "clips", "*indoor*walk*.jpg", "*walk*.jpg"), first_glob(SAMPLES / "clips", "*.jpg")), caption="图3  数据集样例")
    add_img(doc, first_existing(first_glob(SAMPLES / "clips", "*flee*.jpg"), first_glob(SAMPLES / "clips", "*group*.jpg")), caption="图4  群体逃散或疏散片段样例")

    backend = rtmo.get("device") or rtmo.get("backend") or "未记录"
    model_name = rtmo.get("model") or "RTMO-m"
    add_p(doc, "姿态模型用的是 RTMO，权重是 OpenMMLab 发布的 %s（balanced，640×640），通过 rtmlib 推理，不依赖完整的 MMPose 和 MMCV，这样不用在 ROCm 的 PyTorch 2.15 上再去编一套 mmcv。这仍然是 RTMO 本身，不是 YOLO-Pose。推理后端实际是 %s。Windows 上若 DirectML 可用，会优先走显卡；不行就退回 CPU，这件事和后面 ST-GCN 的训练是否在 9070 XT 上跑是分开记录的。骨架按 COCO 17 个点画线。跟踪是用关键点框的 IoU 做的简单匹配，没有再引入一个 YOLO 检测器。抽出的序列长度是 32 帧，步长 8，坐标按髋部中心对齐并按肩髋距离归一化。本次共处理了 %s 个片段。" % (model_name, backend, len(skel)))

    add_img(doc, first_existing(SHOTS / "04_skeleton_overlay.png", first_glob(SAMPLES / "skeletons", "*.jpg")), caption="图5  RTMO 骨架可视化")

    if train.get("ok"):
        test = train.get("test") or {}
        val = train.get("best_val") or {}
        add_p(doc, "ST-GCN 是我自己按常用结构写的，没有去装一整套 MMAction。类别只有两个，走和跑。群体逃散在单人标签里也记成跑，因为它的步态就是跑；是否报警交给后面的门控。训练是在 %s 上做的，训练序列 %s 条（走 %s，跑 %s），验证 %s 条，测试 %s 条。一共 40 个 epoch，按验证集准确率存了最好的权重。最好一轮是第 %s 轮，验证集准确率 %s，跑这一类的 F1 是 %s。测试集准确率 %s，跑这一类精确率 %s，召回率 %s，F1 %s。这些数字都来自 logs\\train_summary.json 和 train_metrics.csv，没有另写一套结果。" % (
            train.get("device", "未记录"),
            train.get("train_sequences"),
            train.get("train_walk"),
            train.get("train_run"),
            train.get("val_sequences"),
            train.get("test_sequences"),
            train.get("best_epoch"),
            fmt(val.get("acc")),
            fmt(val.get("f1_run")),
            fmt(test.get("acc")),
            fmt(test.get("precision_run")),
            fmt(test.get("recall_run")),
            fmt(test.get("f1_run")),
        ))
    else:
        add_p(doc, "ST-GCN 训练没有写出完整的成功记录。如果当时 GPU 验证失败，我没有改成在 CPU 上硬跑很久再假装是显卡结果。具体原因见 crowd_panic\\logs。")

    add_img(doc, first_existing(SHOTS / "05_training.png", SAMPLES / "train_curve.png"), caption="图6  训练过程")

    add_p(doc, "测试按三种必须看的情况来。第一种是群体逃散或疏散，应当报警。第二种是单人行走或者单人赶路，不能报警。第三种是空走廊或者平静行走的走廊，也不能报警。门控的规则写在 infer_panic.py 里：一个短窗口里跑动的人数要至少两个，并且要么方向比较一致，要么在散开，连续若干帧都满足才落报警，避免闪一下就叫。下面是这三组实际跑出来的结果。")

    def describe_case(key, expect_alarm, title):
        rec = (quali or {}).get(key) or {}
        if not rec:
            add_p(doc, title + "：没有找到对应的测试记录。")
            return
        ratio = rec.get("alarm_ratio")
        frames = rec.get("alarm_frames")
        total = rec.get("n_frames")
        would = rec.get("would_alarm")
        clip = rec.get("clip_id", "")
        got = "会报警" if would else "不会报警"
        exp = "应当报警" if expect_alarm else "不应当报警"
        add_p(doc, "%s用的是 %s，总帧数 %s，其中判为报警的帧有 %s 帧，占比 %s。系统结论是%s，预期是%s。" % (
            title, clip, total, frames, fmt(ratio), got, exp,
        ))

    describe_case("group_flee", True, "群体逃散")
    describe_case("single_negative", False, "单人行走或赶路")
    describe_case("corridor_calm", False, "空走廊或平静走廊")

    add_img(doc, first_existing(SHOTS / "06_test_group_flee.png", first_glob(OUTPUTS / "qualitative", "group_flee*.jpg")), caption="图7  群体逃散测试（应报警）")
    add_img(doc, first_existing(SHOTS / "07_test_single.png", first_glob(OUTPUTS / "qualitative", "single_*.jpg")), caption="图8  单人行走或赶路测试（不应报警）")
    add_img(doc, first_existing(SHOTS / "08_test_calm.png", first_glob(OUTPUTS / "qualitative", "corridor_calm*.jpg")), caption="图9  空走廊或平静走廊测试（不应报警）")

    add_p(doc, "这三组里，群体逃散用的是测试集里走廊学生奔跑的片段 pexels_8439428，报警帧占比大约七成，画面上能看到多人骨架和红色报警条。单人行走用的是 pexels_7651686，空走廊用的是原来课题里的走廊素材，这两段都没有报警。")
    add_p(doc, "自动挑测试片段的时候，第一次选的是 UMN 室内逃散 umn_05，后来又补测了 umn_08。这两段机位比较高，分辨率只有 320×240，人跑远之后骨架经常跟丢，ST-GCN 也更容易把跑判成走，结果都没有报警。这个问题要如实写下来，不能只报走廊里效果好的那一条。UMN 的行走段人多、近一些，抽骨骼是够用的，逃散段作为定性演示就不稳定。")
    add_p(doc, "门控里还有两处我后来改过。第一次跑单人进门的片段 pexels_14569532 时，门口另外一只胳膊被当成第二个人，而且那段视频是 60 帧每秒，当时坚持帧数按 8 帧算，只相当于 0.13 秒，闪了 5 帧就记成会报警。我把坚持时间改成大约 0.8 秒，并且关键点太少的残缺骨架不计入逃散人数。改完之后这段不再报警。另外有一段所谓单人赶路 pexels_7651615，玻璃幕墙上的倒影被检出成第二个人，两个人都被判成跑，结果报了警。这是倒影造成的误报，我也记在这里，没有把它改成成功案例。")
    add_p(doc, "ST-GCN 训练曲线也要说清楚：训练集准确率后面能到 0.99，但验证集最好的是第 1 轮，后面明显过拟合。权重按验证集准确率留了第 1 轮，测试集数字也是用这个权重算的，没有另外挑一个看起来更好的点。")
    add_p(doc, "到这里，走廊人群逃窜这一支可以先停在可复现的状态。权重在 crowd_panic\\models\\stgcn\\stgcn_walk_run_best.pt，采集清单在 data\\manifest.csv，流程记录就是这份文档。原来的火灾烟雾仓库没有动，也没有做 git 提交。")

    dest = ROOT / "人群逃窜检测流程.docx"
    doc.save(str(dest))
    copy = FY_PROJECT / "人群逃窜检测流程.docx"
    if copy.resolve() != dest.resolve():
        shutil.copy2(dest, copy)
    print("wrote", dest, "and copy", copy)
    return dest


if __name__ == "__main__":
    build()
