"""
echonet.py

Reading EchoNet-Dynamic for stage 6 (external validation). Nothing here trains
a model.

Data terms (Stanford Research Use Agreement): the dataset may not be
redistributed in any part. It therefore stays outside this repository; these
functions only read it from a folder given by the caller, and no image, video
or per-video table from it is ever written into the repository.

Layout expected under `root`:

    FileList.csv         FileName, EF, ESV, EDV, FrameHeight, FrameWidth, FPS,
                         NumberOfFrames, Split        (Split: TRAIN / VAL / TEST)
    VolumeTracings.csv   FileName, X1, Y1, X2, Y2, Frame
    Videos/<name>.avi

Each video has two traced frames. A traced frame is a list of line segments
(X1, Y1)-(X2, Y2): the first is the long axis of the left ventricle, the rest
are chords across the cavity, ordered along that axis.
"""

import csv
import os

import numpy as np

from loader import resize_image

MODEL_SIZE = (256, 256)   # the size every model in this repository was trained on


def video_name(file_name):
    """'0X1A2B' -> '0X1A2B.avi'. FileList.csv omits the extension, VolumeTracings.csv has it."""
    return file_name if os.path.splitext(file_name)[1] else file_name + ".avi"


def read_file_list(root, split=None):
    """
    Rows of FileList.csv as dicts with the video name and the reference values.
    `split` keeps only TRAIN, VAL or TEST.
    """
    rows = []
    with open(os.path.join(root, "FileList.csv"), newline="") as fh:
        for row in csv.DictReader(fh):
            if split is not None and row["Split"].upper() != split.upper():
                continue
            rows.append({
                "name": video_name(row["FileName"]),
                "split": row["Split"].upper(),
                "ef": float(row["EF"]), "esv": float(row["ESV"]), "edv": float(row["EDV"]),
                "height": int(row["FrameHeight"]), "width": int(row["FrameWidth"]),
                "n_frames": int(row["NumberOfFrames"]),
            })
    return rows


def read_tracings(root):
    """
    {video name: {frame index: array [n, 4] of x1, y1, x2, y2}}, with the
    segments of a frame in the order of the file. Frames keep the order in
    which they first appear in the file.
    """
    traces = {}
    with open(os.path.join(root, "VolumeTracings.csv"), newline="") as fh:
        for row in csv.DictReader(fh):
            frames = traces.setdefault(video_name(row["FileName"]), {})
            frames.setdefault(int(row["Frame"]), []).append(
                (float(row["X1"]), float(row["Y1"]), float(row["X2"]), float(row["Y2"])))
    return {name: {frame: np.array(lines, dtype=np.float64) for frame, lines in frames.items()}
            for name, frames in traces.items()}


def polygon_mask(lines, shape):
    """
    Left-ventricle mask [H, W] of 0 / 1 from the segments of one traced frame.

    Why this order: the chords run across the cavity, so walking down their
    first end points and back up their second end points goes once around the
    cavity. The first segment is the long axis, not a chord, and is left out.
    This is the construction used by the dataset's own reference code.
    """
    from skimage.draw import polygon

    x1, y1, x2, y2 = lines[1:, 0], lines[1:, 1], lines[1:, 2], lines[1:, 3]
    x = np.concatenate((x1, x2[::-1]))
    y = np.concatenate((y1, y2[::-1]))
    rows, cols = polygon(np.rint(y).astype(int), np.rint(x).astype(int), shape)
    mask = np.zeros(shape, dtype=np.uint8)
    mask[rows, cols] = 1
    return mask


def ed_and_es(trace, shape):
    """
    (ED frame index, ED mask, ES frame index, ES mask) for one video, or None
    when the video does not have exactly two traced frames.

    Why by area: end-diastole is the moment the cavity is largest. Deciding by
    the traced area does not depend on the order of the frames in the file.
    """
    if len(trace) != 2:
        return None
    (frame_a, lines_a), (frame_b, lines_b) = trace.items()
    mask_a, mask_b = polygon_mask(lines_a, shape), polygon_mask(lines_b, shape)
    if mask_a.sum() >= mask_b.sum():
        return frame_a, mask_a, frame_b, mask_b
    return frame_b, mask_b, frame_a, mask_a


def read_frames(path, indices):
    """
    {frame index: grey image [H, W] uint8} for the requested frames of one video.
    Frames are read in order from the start, because seeking in a compressed
    video is not exact. Raises if a requested frame is not in the video.
    """
    import cv2

    wanted = set(int(i) for i in indices)
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        raise OSError(f"cannot open video: {path}")
    frames = {}
    index = 0
    try:
        while len(frames) < len(wanted) and index <= max(wanted):
            ok, frame = capture.read()
            if not ok:
                break
            if index in wanted:
                frames[index] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
            index += 1
    finally:
        capture.release()
    missing = sorted(wanted - set(frames))
    if missing:
        raise ValueError(f"frames {missing} not found in {path} ({index} frames read)")
    return frames


def to_model_input(frame, flip=False):
    """
    Grey frame [H, W] uint8 -> float32 [256, 256] in [0, 1].

    Why resize_image and the division by 255: these are the two steps the CAMUS
    images went through in data/preprocess.py, in the same order, so a frame
    reaches the model in the form the model was trained on.
    `flip` mirrors the frame left to right (see to_native).
    """
    image = resize_image(frame, target_size=MODEL_SIZE, is_mask=False).astype(np.float32) / 255.0
    return image[:, ::-1].copy() if flip else image


def to_native(class_map, shape, flip=False):
    """
    Predicted class map [256, 256] -> the frame's own size, nearest neighbour.
    The reference mask is defined at the frame's size, so the score is taken
    there. With `flip` the mirror applied by to_model_input is undone first.
    """
    if flip:
        class_map = class_map[:, ::-1]
    return resize_image(np.ascontiguousarray(class_map).astype(np.uint8), target_size=shape, is_mask=True)
