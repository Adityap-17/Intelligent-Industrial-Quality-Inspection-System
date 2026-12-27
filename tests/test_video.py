import cv2
import pytest
from PIL import Image, ImageDraw

from video_processing.pipeline import aggregate, inspect_video
from video_processing.simulate import make_video

SETTINGS = {"frame_interval": 5, "min_contrast": 20, "min_frames": 3,
            "defective_fraction": 0.5}
SIMULATION = {"fps": 15, "frames_per_product": 30, "gap_frames": 15, "seed": 1}


class StubEngine:
    """Stands in for the model: a bright centre means 'defective'."""

    def inspect(self, path):
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        bad = image[60:68, 60:68].mean() > 200
        return {"status": "defective" if bad else "accepted",
                "defect_probability": float(bad), "model_version": "stub"}


def part(path, marked):
    image = Image.new("L", (128, 128), 150)
    draw = ImageDraw.Draw(image)
    draw.ellipse((14, 14, 114, 114), outline=20, width=20)
    if marked:
        draw.rectangle((56, 56, 72, 72), fill=255)
    image.save(path)
    return str(path)


@pytest.mark.parametrize("statuses, expected", [
    (["accepted"] * 4, "accepted"),
    (["defective"] * 3 + ["accepted"], "defective"),
    (["defective"] + ["accepted"] * 3, "manual_review"),
    (["manual_review"] + ["accepted"] * 3, "manual_review"),
    (["accepted"] * 2, "manual_review")])
def test_aggregation(statuses, expected):
    assert aggregate(statuses, SETTINGS)[0] == expected


def test_each_product_is_counted_once(tmp_path):
    images = [(part(tmp_path / "a.png", True), "def_front"),
              (part(tmp_path / "b.png", False), "ok_front"),
              (part(tmp_path / "c.png", False), "ok_front")]
    video = make_video(images, tmp_path / "sim.mp4", SIMULATION)
    summary = inspect_video(video, StubEngine(), SETTINGS, tmp_path / "out")
    assert summary["products"] == summary["expected_products"] == 3
    assert summary["simulated"] is True
    assert summary["unmatched_detections"] == 0
    assert summary["against_truth"] == {"def_front -> defective": 1,
                                        "ok_front -> accepted": 2}
    assert (tmp_path / "out" / "gallery.png").is_file()


def test_unreadable_video_is_reported(tmp_path):
    (tmp_path / "bad.mp4").write_bytes(b"not a video")
    with pytest.raises(OSError):
        inspect_video(tmp_path / "bad.mp4", StubEngine(), SETTINGS, tmp_path / "out")
