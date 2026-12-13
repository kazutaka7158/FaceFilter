import cv2
import numpy as np
import pytest

import facefilter.filters.face_blend as fbc
from tests.conftest import FakeDetector, FixedLandmarkModel, \
    anime_face_landmarks
from facefilter.filters import Filter, filters_config


def make_filter(**kwargs):
    detector = FakeDetector([[100, 60, 260, 260]], [0.9])
    model = FixedLandmarkModel(anime_face_landmarks())
    return Filter(detector, model, **kwargs)


@pytest.mark.parametrize("name", list(filters_config))
def test_hull_indices_unique_and_triangulated(name):
    f = make_filter(filter_name=name)
    (cfg, runtime), = f._load_filter_()
    assert len(set(runtime["hullIndex"])) == len(runtime["hullIndex"])
    assert len(runtime["dt"]) > 0


def test_filter_runtime_is_cached():
    f = make_filter(filter_name="anime")
    assert f._load_filter_() is f._load_filter_()


def test_landmarks_mapped_into_box():
    f = make_filter()
    frame = np.full((320, 400, 3), 128, np.uint8)
    faces = f._get_landmarks_(frame)
    assert len(faces) == 1 and faces[0].shape == (68, 2)
    assert faces[0][:, 0].min() >= 100 and faces[0][:, 0].max() <= 260
    assert faces[0][:, 1].min() >= 60 and faces[0][:, 1].max() <= 260


@pytest.mark.parametrize("name", list(filters_config))
def test_filter_frame_changes_face_region_only(name):
    f = make_filter(filter_name=name)
    frame = np.full((320, 400, 3), 128, np.uint8)
    out, prev_points, prev_gray = f._filter_frame_(frame, None, None)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert not np.array_equal(out[60:260, 100:260], frame[60:260, 100:260])
    np.testing.assert_array_equal(out[:, :90], frame[:, :90])
    assert prev_points.shape == (68, 2)
    # second frame uses optical-flow smoothing
    out2, _, _ = f._filter_frame_(frame, prev_points, prev_gray)
    assert out2.shape == frame.shape


def test_apply_filter_on_video_file(tmp_path):
    src = str(tmp_path / "in.mp4")
    writer = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"mp4v"), 10,
                             (400, 320))
    for _ in range(5):
        writer.write(np.full((320, 400, 3), 128, np.uint8))
    writer.release()

    make_filter().apply_filter(source=src, output_path=tmp_path / "out")
    cap = cv2.VideoCapture(str(tmp_path / "out" / "annotated_video.mp4"))
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 5
    cap.release()


def test_similarity_transform():
    tform = fbc.similarityTransform([(0, 0), (10, 0)], [(5, 5), (25, 5)])
    assert tform.shape == (2, 3)
    assert tform[0, 0] == pytest.approx(2.0, rel=1e-3)
