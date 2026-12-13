import pytest
from PIL import Image

from tests.conftest import FakeDetector
from facefilter.detection import detect_faces

IMG = Image.new("RGB", (200, 100))  # width 200, height 100
DET = FakeDetector([[10, 20, 60, 90], [0, 0, 5, 5]], [0.9, 0.2])


def test_xyxy_filters_by_threshold():
    crops, boxes, scores, _ = detect_faces(DET, [IMG], "xyxy", th=0.5)
    assert boxes == [[[10, 20, 60, 90]]]
    assert crops[0][0].size == (50, 70)
    assert len(scores[0]) == 1


def test_xywh():
    crops, boxes, _, _ = detect_faces(DET, [IMG], "xywh", th=0.5)
    assert boxes == [[[10, 20, 50, 70]]]
    assert crops[0][0].size == (50, 70)


@pytest.mark.parametrize("fmt", ["xyxyn", "xywhn"])
def test_normalized_crops_use_correct_width_and_height(fmt):
    crops, boxes, _, _ = detect_faces(DET, [IMG], fmt, th=0.5)
    # Non-square image: swapping w/h would give a different crop size.
    assert crops[0][0].size == (50, 70)
    assert boxes[0][0][0] == pytest.approx(10 / 200)
    assert boxes[0][0][1] == pytest.approx(20 / 100)


def test_invalid_format():
    with pytest.raises(ValueError):
        detect_faces(DET, [IMG], "cxcywh")
