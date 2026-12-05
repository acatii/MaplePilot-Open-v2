"""离线回放：把 mp4 逐帧喂给 ``ScrollAwareLocator``，输出滚动补偿曲线与指标。

用途（2A-2 验收）：在不接主循环、不按键的前提下，用真实滚动样本验证
「裁切 -> 黄点 -> 背景位移」整条链路，并给出 score / bg_dx / dot_dx / real_dx /
stuck / safe_pause 曲线，供人工与后续 2B 共识算法比对。

用法
----
    python scripts/replay_scroll_sample.py \
        --video <滚动样本.mp4> --box x,y,w,h [--out 输出目录]

``--box`` 是小地图**内容区**在画面内的像素矩形（由样本验证阶段量得）。
脚本不写死任何本机路径；不按键、不起线程、不做决策。

退出码：0 = 回放指标达标；1 = 未达标（此时**不得**切主循环）；2 = 参数/读取错误。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2

from capture.provider import Frame
from loop.scroll_locator import ScrollAwareLocator
from perception.scroll_compensator import ScrollCompensator
from perception.self_locator import MinimapPipeline, SelfLocatorError

#: 回放达标阈值（低于即视为「回放不过」）。
MAX_LOCATE_FAIL_RATE = 0.05
MIN_MEAN_SCORE = 0.90
MIN_ACCEPTED_RATE = 0.95


def _parse_box(raw: str) -> tuple[int, int, int, int]:
    parts = [p.strip() for p in raw.split(",")]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError("--box 必须是 x,y,w,h 四个整数")
    try:
        x, y, w, h = (int(p) for p in parts)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"--box 含非整数：{raw}") from exc
    if w <= 0 or h <= 0:
        raise argparse.ArgumentTypeError("--box 的宽高必须为正")
    return x, y, w, h


def replay(video: Path, box: tuple[int, int, int, int], out: Path) -> int:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        print(f"无法打开视频：{video}")
        return 2
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

    pipeline = MinimapPipeline(manual_window=box)
    clock = {"t": 0.0}
    adapter = ScrollAwareLocator(
        pipeline,
        compensator=ScrollCompensator(),
        clock=lambda: clock["t"],
    )

    rows: list[dict[str, float]] = []
    locate_fail = 0
    accepted = 0
    scores: list[float] = []
    pause_frames = 0
    pause_triggers = 0
    prev_pause = False
    idx = 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        idx += 1
        clock["t"] = idx / fps
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        frame = Frame(data=rgb, source="replay", captured_at=clock["t"])
        row = {
            "frame": idx,
            "t": clock["t"],
            "ok": 0.0,
            "accepted": 0.0,
            "score": 0.0,
            "bg_dx": 0.0,
            "dot_dx": 0.0,
            "real_dx": 0.0,
            "stuck": 0.0,
            "safe_pause": 0.0,
        }
        try:
            result = adapter.locate(frame)
        except SelfLocatorError:
            locate_fail += 1
            if prev_pause:
                pause_frames += 1
            row["safe_pause"] = 1.0 if prev_pause else 0.0
            rows.append(row)
            continue

        row.update(
            ok=1.0,
            accepted=1.0 if result.accepted else 0.0,
            score=float(result.score) if _finite(result.score) else 0.0,
            bg_dx=result.bg_dx,
            dot_dx=result.dot_dx,
            real_dx=result.real_dx,
            stuck=1.0 if result.stuck else 0.0,
            safe_pause=1.0 if result.safe_pause else 0.0,
        )
        if result.accepted:
            accepted += 1
            if _finite(result.score):
                scores.append(float(result.score))
        if result.safe_pause:
            pause_frames += 1
        if result.safe_pause and not prev_pause:
            pause_triggers += 1
        prev_pause = result.safe_pause
        rows.append(row)
    cap.release()

    if not rows:
        print("视频没有可解码帧")
        return 2

    located = len(rows) - locate_fail
    fail_rate = locate_fail / len(rows)
    accepted_rate = accepted / located if located else 0.0
    mean_score = sum(scores) / len(scores) if scores else 0.0
    offset = adapter.offset

    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "scroll_replay.csv", rows)
    _plot(out / "scroll_replay.png", rows)

    print("== 回放摘要 ==")
    print(f"总帧数           : {len(rows)}")
    print(f"定位失败帧       : {locate_fail}（{fail_rate * 100:.2f}%）")
    print(f"采纳(accepted)   : {accepted}（占定位成功 {accepted_rate * 100:.2f}%）")
    print(f"平均匹配置信度   : {mean_score:.4f}")
    print(f"累计背景位移     : bg_dx={offset[0]:+.1f}px bg_dy={offset[1]:+.1f}px")
    print(f"stuck 帧         : {sum(1 for r in rows if r['stuck'])}")
    print(f"安全停顿帧/触发  : {pause_frames} / {pause_triggers}")
    print(f"CSV              : {out / 'scroll_replay.csv'}")
    print(f"PNG              : {out / 'scroll_replay.png'}")

    locate_ok = fail_rate < MAX_LOCATE_FAIL_RATE
    score_ok = mean_score >= MIN_MEAN_SCORE
    accept_ok = accepted_rate >= MIN_ACCEPTED_RATE
    passed = locate_ok and score_ok and accept_ok
    print("== 判定 ==")
    print(f"定位失败率<{MAX_LOCATE_FAIL_RATE:.0%}: {'OK' if locate_ok else 'FAIL'}")
    print(f"平均置信度>={MIN_MEAN_SCORE:.2f}: {'OK' if score_ok else 'FAIL'}")
    print(f"采纳率>={MIN_ACCEPTED_RATE:.0%}: {'OK' if accept_ok else 'FAIL'}")
    print("PASS（可进入下一步接线评估，但仍不切主循环）" if passed else "FAIL（不得切主循环）")
    return 0 if passed else 1


def _finite(value: float) -> bool:
    return value == value and abs(value) != float("inf")


def _write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    fields = [
        "frame",
        "t",
        "ok",
        "accepted",
        "score",
        "bg_dx",
        "dot_dx",
        "real_dx",
        "stuck",
        "safe_pause",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _plot(path: Path, rows: list[dict[str, float]]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frames = [r["frame"] for r in rows]
    fig, axes = plt.subplots(5, 1, sharex=True, figsize=(12, 12))
    axes[0].plot(frames, [r["score"] for r in rows], color="tab:blue")
    axes[0].set_ylabel("score")
    axes[0].set_ylim(-0.02, 1.02)
    axes[1].plot(frames, [r["bg_dx"] for r in rows], color="tab:orange")
    axes[1].set_ylabel("bg_dx")
    axes[2].plot(frames, [r["dot_dx"] for r in rows], color="tab:green")
    axes[2].set_ylabel("dot_dx")
    axes[3].plot(frames, [r["real_dx"] for r in rows], color="tab:red")
    axes[3].set_ylabel("real_dx")
    axes[4].step(
        frames, [r["stuck"] for r in rows], where="post", color="tab:purple", label="stuck"
    )
    axes[4].step(
        frames, [r["safe_pause"] for r in rows], where="post", color="tab:brown", label="safe_pause"
    )
    axes[4].set_ylabel("signals")
    axes[4].set_ylim(-0.1, 1.1)
    axes[4].legend(loc="upper right")
    axes[4].set_xlabel("frame")
    fig.suptitle("ScrollAwareLocator replay")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="滚动样本离线回放（不按键、不起线程）")
    parser.add_argument("--video", required=True, type=Path, help="滚动样本 mp4 路径")
    parser.add_argument("--box", required=True, type=_parse_box, help="小地图内容区 x,y,w,h")
    parser.add_argument("--out", type=Path, default=Path(".tmp") / "scroll_replay", help="输出目录")
    args = parser.parse_args(argv)
    return replay(args.video, args.box, args.out)


if __name__ == "__main__":
    sys.exit(main())
