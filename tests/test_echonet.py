"""
test_echonet.py

Tests for data/echonet.py and check_echonet.py (stage 6). They build a small
made-up dataset in a temporary folder (drawn ellipses, written as real .avi
files), so they need neither EchoNet-Dynamic nor a model.
"""

import csv
import os
import sys

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")
pytest.importorskip("skimage")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "data"))

import check_echonet
import echonet

SIZE = 112


def ellipse_lines(cx, cy, half_width, half_height, step=4):
    """Tracing of an upright ellipse: the long axis first, then chords from top to bottom."""
    lines = [(cx, cy - half_height, cx, cy + half_height)]
    for y in np.arange(cy - half_height + 2, cy + half_height - 1, step):
        half = half_width * np.sqrt(max(0.0, 1 - ((y - cy) / half_height) ** 2))
        lines.append((cx - half, y, cx + half, y))
    return np.array(lines, dtype=float)


def write_dataset(root, n_videos=4, es_listed_first=()):
    """
    A dataset with n_videos videos of 12 frames. Frame 2 holds a large bright
    ellipse (ED), frame 8 a small one (ES); every frame carries its own index
    as a grey level in the top-left corner so that reading can be verified.
    """
    os.makedirs(os.path.join(root, "Videos"))
    file_rows, trace_rows = [], []
    for i in range(n_videos):
        name = f"VIDEO{i:02d}"
        cx = 40 + 5 * i
        ed = ellipse_lines(cx, 56, 18, 36)
        es_width, es_height = 9 + 2 * i, 24 + 3 * i      # a different contraction per video
        es = ellipse_lines(cx, 56, es_width, es_height)
        writer = cv2.VideoWriter(os.path.join(root, "Videos", name + ".avi"),
                                 cv2.VideoWriter_fourcc(*"MJPG"), 50, (SIZE, SIZE), True)
        assert writer.isOpened()
        for index in range(12):
            frame = np.full((SIZE, SIZE), 40, dtype=np.uint8)
            frame[:16, :16] = 20 * index
            writer.write(cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR))
        writer.release()
        split = "TRAIN" if i < n_videos - 1 else "TEST"
        ef = 100 * (1 - (es_width ** 2 * es_height) / (18 ** 2 * 36))   # ratio of ellipsoid volumes
        file_rows.append([name, ef, 40, 100, SIZE, SIZE, 50, 12, split])
        order = [(8, es), (2, ed)] if i in es_listed_first else [(2, ed), (8, es)]
        for frame_index, lines in order:
            for x1, y1, x2, y2 in lines:
                trace_rows.append([name + ".avi", x1, y1, x2, y2, frame_index])
    with open(os.path.join(root, "FileList.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["FileName", "EF", "ESV", "EDV", "FrameHeight", "FrameWidth", "FPS",
                         "NumberOfFrames", "Split"])
        writer.writerows(file_rows)
    with open(os.path.join(root, "VolumeTracings.csv"), "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["FileName", "X1", "Y1", "X2", "Y2", "Frame"])
        writer.writerows(trace_rows)


def test_file_list_is_filtered_by_split_and_names_get_the_extension(tmp_path):
    write_dataset(str(tmp_path))
    assert [r["name"] for r in echonet.read_file_list(str(tmp_path), "TRAIN")] == [
        "VIDEO00.avi", "VIDEO01.avi", "VIDEO02.avi"]
    assert [r["name"] for r in echonet.read_file_list(str(tmp_path), "TEST")] == ["VIDEO03.avi"]
    assert set(echonet.read_tracings(str(tmp_path))) == {f"VIDEO{i:02d}.avi" for i in range(4)}


def test_polygon_mask_has_the_area_and_centre_of_the_traced_shape():
    mask = echonet.polygon_mask(ellipse_lines(50, 56, 18, 36), (SIZE, SIZE))
    assert mask.sum() == pytest.approx(np.pi * 18 * 36, rel=0.05)
    rows, cols = np.nonzero(mask)
    assert cols.mean() == pytest.approx(50, abs=1.0)
    assert rows.mean() == pytest.approx(56, abs=1.0)


def test_ed_is_the_larger_frame_whatever_the_order_in_the_file(tmp_path):
    write_dataset(str(tmp_path), es_listed_first=(1,))
    traces = echonet.read_tracings(str(tmp_path))
    for name in ("VIDEO00.avi", "VIDEO01.avi"):
        ed_frame, ed_mask, es_frame, es_mask = echonet.ed_and_es(traces[name], (SIZE, SIZE))
        assert (ed_frame, es_frame) == (2, 8)
        assert ed_mask.sum() > es_mask.sum()
    one_frame = {2: traces["VIDEO00.avi"][2]}
    assert echonet.ed_and_es(one_frame, (SIZE, SIZE)) is None


def test_read_frames_returns_the_requested_frames_and_refuses_missing_ones(tmp_path):
    write_dataset(str(tmp_path))
    path = os.path.join(str(tmp_path), "Videos", "VIDEO00.avi")
    frames = echonet.read_frames(path, [8, 2])
    assert set(frames) == {2, 8}
    for index, frame in frames.items():
        assert frame.shape == (SIZE, SIZE) and frame.dtype == np.uint8
        # The corner carries 20 x frame index (video compression moves it a little).
        assert frame[:12, :12].mean() == pytest.approx(20 * index, abs=4)
    with pytest.raises(ValueError):
        echonet.read_frames(path, [2, 50])
    with pytest.raises(OSError):
        echonet.read_frames(os.path.join(str(tmp_path), "Videos", "absent.avi"), [0])


def test_model_input_and_back_keep_position_and_flip_is_undone():
    frame = np.zeros((SIZE, SIZE), dtype=np.uint8)
    frame[20:60, 10:40] = 255                       # a bright block in the upper left
    image = echonet.to_model_input(frame)
    assert image.shape == (256, 256) and image.dtype == np.float32
    assert 0.0 <= image.min() and image.max() <= 1.0
    block = (image > 0.5).astype(np.uint8)
    assert np.nonzero(block)[1].mean() < 128         # still on the left
    assert (echonet.to_native(block, (SIZE, SIZE)) == (frame > 0)).mean() > 0.99

    flipped = echonet.to_model_input(frame, flip=True)
    assert np.nonzero(flipped > 0.5)[1].mean() > 128  # now on the right
    back = echonet.to_native((flipped > 0.5).astype(np.uint8), (SIZE, SIZE), flip=True)
    assert (back == (frame > 0)).mean() > 0.99


def test_mask_geometry_reports_side_and_lean():
    mask = echonet.polygon_mask(ellipse_lines(40, 56, 12, 36), (SIZE, SIZE))
    geometry = check_echonet.mask_geometry(mask)
    assert geometry["x"] < 0.5 and geometry["y"] == pytest.approx(0.5, abs=0.02)
    assert abs(geometry["tilt"]) < 2.0
    assert check_echonet.mask_geometry(mask[:, ::-1])["x"] > 0.5

    rows, cols = np.mgrid[0:SIZE, 0:SIZE]
    along = (cols - 56) * 0.5 + (56 - rows) * 0.866       # axis leaning 30 degrees to the right
    across = (cols - 56) * 0.866 - (56 - rows) * 0.5
    leaning = ((along / 36) ** 2 + (across / 12) ** 2 <= 1).astype(np.uint8)
    assert check_echonet.mask_geometry(leaning)["tilt"] == pytest.approx(30, abs=2)
    assert check_echonet.mask_geometry(leaning[:, ::-1])["tilt"] == pytest.approx(-30, abs=2)


def test_check_runs_on_train_and_cannot_be_pointed_at_test(tmp_path, capsys):
    write_dataset(str(tmp_path))
    check_echonet.main(["--root", str(tmp_path), "--split", "TRAIN",
                        "--camus-root", str(tmp_path / "no_camus")])
    out = capsys.readouterr().out
    assert "TRAIN: 3 videos" in out
    assert "usable (two traced frames): 3" in out
    assert "videos opened: 3 | failed: 0" in out
    # The made-up EF values come from the drawn shapes, so the area estimate must follow them.
    correlation = float(out.split("correlation ")[1].split(";")[0])
    assert correlation > 0.95
    with pytest.raises(SystemExit):
        check_echonet.main(["--root", str(tmp_path), "--split", "TEST"])
