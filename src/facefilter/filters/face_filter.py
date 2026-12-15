import csv
import itertools
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image

from ..detection import detect_faces
from . import config
from . import face_blend as fbc

# Inner-face landmarks (iBUG 68-point scheme) added to the jaw hull so that
# the whole face is triangulated.
INNER_FACE_POINTS = (
    list(range(48, 60))     # outer lips
    + list(range(60, 68))   # inner lips
    + list(range(27, 36))   # nose
    + list(range(36, 48))   # eyes
    + list(range(17, 27))   # eyebrows
)

LK_PARAMS = dict(winSize=(31, 31), maxLevel=3,
                 criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
                           20, 0.001))


class Filter():
    def __init__(self,
                 detector,
                 landmark_model,
                 filter_name: str = None,
                 input_size: int = 224,
                 sigma: float = 50,
                 detection_threshold: float = 0.4,
                 num_points: int = 68,
                 visualize_face_points: bool = config.VISUALIZE_FACE_POINTS):
        """Overlay face filters on a video using YOLO + landmark regression.

        ``sigma`` controls optical-flow smoothing: a detected landmark that
        moved d pixels from its tracked position keeps weight
        exp(-d^2 / sigma), so small jitter is damped and real motion is not.
        """
        self.detector = detector
        self.landmark_model = landmark_model.eval()
        self.device = next(landmark_model.parameters()).device
        self.filter_name = filter_name
        self.sigma = sigma
        self.detection_threshold = detection_threshold
        self.num_points = num_points
        self.visualize_face_points = visualize_face_points
        self.transform_func = A.Compose([
            A.Resize(input_size, input_size),
            A.Normalize(),
            ToTensorV2()
        ])
        self._runtime_cache = {}

    def apply_filter(self, source=0, output_path: Path = None):
        """Run on a webcam (int index) or a video file (path).

        Webcam: shows a window; 'f' switches filter, ESC quits.
        Video file: writes ``output_path/annotated_video.mp4`` if given.
        """
        is_webcam = isinstance(source, int)
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source: {source!r}")
        out = None
        if not is_webcam and output_path is not None:
            output_path = Path(output_path)
            output_path.mkdir(parents=True, exist_ok=True)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30
            frame_size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                          int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
            out = cv2.VideoWriter(str(output_path / "annotated_video.mp4"),
                                  cv2.VideoWriter_fourcc(*"mp4v"),
                                  fps, frame_size)

        filter_names = itertools.cycle(config.filters_config.keys())
        if self.filter_name is None:
            self.filter_name = next(filter_names)
        prev_points, prev_gray = None, None

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if is_webcam:
                    frame = cv2.flip(frame, 1)
                frame, prev_points, prev_gray = self._filter_frame_(
                    frame, prev_points, prev_gray)
                if is_webcam:
                    cv2.imshow("Video", frame)
                    keypressed = cv2.waitKey(1) & 0xFF
                    if keypressed == 27:
                        break
                    elif keypressed == ord('f'):
                        self.filter_name = next(filter_names)
                elif out is not None:
                    out.write(frame)
        finally:
            cap.release()
            if out is not None:
                out.release()
            if is_webcam:
                cv2.destroyAllWindows()

    def detect_landmarks(self, image: np.ndarray) -> list[np.ndarray]:
        """68 (x, y) landmarks in pixels for every face in a BGR image."""
        return self._get_landmarks_(image)

    def filter_image(self, image: np.ndarray,
                     filter_name: str | None = None) -> np.ndarray:
        """Return a copy of a BGR image with the filter on every face.

        ``filter_name`` is a key of ``filters_config``; it defaults to the
        filter in use, or the first one.
        """
        if filter_name is not None:
            if filter_name not in config.filters_config:
                raise ValueError(
                    f"Unknown filter {filter_name!r}, choose one of "
                    f"{list(config.filters_config)}")
            self.filter_name = filter_name
        elif self.filter_name is None:
            self.filter_name = next(iter(config.filters_config))
        output, _, _ = self._filter_frame_(image.copy(), None, None)
        return output

    def _filter_frame_(self, frame, prev_points, prev_gray):
        """Filter every detected face in a BGR frame.

        Returns the new frame plus the landmark/grayscale state used for
        optical-flow smoothing on the next frame.
        """
        filters = self._load_filter_()
        faces = self._get_landmarks_(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Optical-flow smoothing is only valid when we can tell which face
        # is which across frames; with one face that is unambiguous.
        if len(faces) == 1 and prev_points is not None:
            faces[0] = self._smooth_points_(faces[0], prev_points,
                                            prev_gray, gray)

        h, w = frame.shape[:2]
        output = frame
        for points in faces:
            points = [tuple(map(int, fbc.constrainPoint(p, w, h)))
                      for p in points]
            for filter_cfg, runtime in filters:
                output = self._apply_one_filter_(output, points, filter_cfg,
                                                 runtime)
            if self.visualize_face_points:
                for p in points:
                    cv2.circle(output, p, 2, (0, 255, 0), -1)

        if len(faces) == 1:
            return output, np.array(faces[0], np.float32), gray
        return output, None, None

    def _smooth_points_(self, points, prev_points, prev_gray, gray):
        points = np.asarray(points, np.float32)
        tracked, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray, gray, prev_points, points.copy(), **LK_PARAMS)
        d = np.linalg.norm(points - tracked, axis=1)
        alpha = np.exp(-d * d / self.sigma)
        alpha[status.ravel() == 0] = 0  # lost track: trust the detection
        return (1 - alpha)[:, None] * points + alpha[:, None] * tracked

    def _apply_one_filter_(self, frame, points2, filter_cfg, runtime):
        img1 = runtime['img']
        img1_alpha = runtime['img_a']
        if filter_cfg["morph"]:
            hull1 = runtime['hull']
            hull2 = [points2[i] for i in runtime['hullIndex']]
            warped_img = np.copy(frame)
            mask1 = np.zeros(frame.shape, dtype=np.float32)
            img1_alpha_mask = cv2.merge((img1_alpha, img1_alpha, img1_alpha))
            # Warp the delaunay triangles
            for tri in runtime['dt']:
                t1 = [hull1[i] for i in tri]
                t2 = [hull2[i] for i in tri]
                fbc.warpTriangle(img1, warped_img, t1, t2)
                fbc.warpTriangle(img1_alpha_mask, mask1, t1, t2)
        else:
            points1 = runtime['points']
            keys = list(points1.keys())[:2]
            dst_points = [points2[int(k)] for k in keys]
            tform = fbc.similarityTransform([points1[k] for k in keys],
                                            dst_points)
            size = (frame.shape[1], frame.shape[0])
            warped_img = cv2.warpAffine(img1, tform, size)
            trans_alpha = cv2.warpAffine(img1_alpha, tform, size)
            mask1 = cv2.merge((trans_alpha, trans_alpha, trans_alpha))

        # Blur the mask, then alpha-blend the warped filter over the frame
        mask1 = cv2.GaussianBlur(mask1, (3, 3), 10) * (1.0 / 255)
        output = warped_img * mask1 + frame * (1.0 - mask1)
        return np.uint8(output)

    def _load_filter_(self):
        """Return [(config, runtime)] for the current filter, cached."""
        if self.filter_name not in self._runtime_cache:
            pairs = []
            for f in config.filters_config[self.filter_name]:
                runtime = {}
                img, img_alpha = self._load_filter_image_(f["path"],
                                                          f["has_alpha"])
                runtime["img"] = img
                runtime["img_a"] = img_alpha
                points = self._load_landmarks_(f["anno_path"])
                runtime["points"] = points
                if f["morph"]:
                    hull, hullIndex = self._find_convex_hull_(points)
                    rect = (0, 0, img.shape[1], img.shape[0])
                    dt = fbc.calculateDelaunayTriangles(rect, hull)
                    if len(dt) == 0:
                        continue
                    runtime["hull"] = hull
                    runtime["hullIndex"] = hullIndex
                    runtime["dt"] = dt
                pairs.append((f, runtime))
            self._runtime_cache[self.filter_name] = pairs
        return self._runtime_cache[self.filter_name]

    def _find_convex_hull_(self, points):
        """Jaw-line hull points followed by the inner-face landmarks.

        Inner points that happen to lie on the hull (eyebrows) are kept only
        once, so every index appears a single time.
        """
        hull_idx = cv2.convexHull(
            np.array([points[str(i)] for i in range(len(points))]),
            clockwise=False, returnPoints=False).ravel()
        inner = set(INNER_FACE_POINTS)
        hullIndex = [int(i) for i in hull_idx if int(i) not in inner]
        hullIndex += INNER_FACE_POINTS
        hull = [points[str(i)] for i in hullIndex]
        return hull, hullIndex

    def _load_filter_image_(self, img_path, has_alpha):
        img = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise FileNotFoundError(f"Cannot read filter image: {img_path}")
        alpha = None
        if has_alpha:
            b, g, r, alpha = cv2.split(img)
            img = cv2.merge((b, g, r))
        return img, alpha

    def _load_landmarks_(self, annotation_file):
        points = {}
        with open(annotation_file) as csv_file:
            for row in csv.reader(csv_file, delimiter=","):
                try:
                    points[row[0]] = (int(row[1]), int(row[2]))
                except (ValueError, IndexError):
                    continue
        return points

    def _get_landmarks_(self, frame):
        """Detect faces in a BGR frame and return (68, 2) landmarks per face.

        The detector and landmark model are both fed RGB, matching training.
        """
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        _, boxes, _, _ = detect_faces(self.detector, [Image.fromarray(rgb)],
                                      box_format="xywh",
                                      th=self.detection_threshold)
        h, w = frame.shape[:2]
        crops, kept_boxes = [], []
        for left, top, width, height in boxes[0]:
            left, top = max(left, 0), max(top, 0)
            width, height = min(width, w - left), min(height, h - top)
            if width <= 0 or height <= 0:
                continue
            crop = rgb[top: top + height, left: left + width]
            crops.append(self.transform_func(image=crop)["image"])
            kept_boxes.append((left, top, width, height))
        if not crops:
            return []

        with torch.inference_mode():
            pred = self.landmark_model(torch.stack(crops).to(self.device))
        pred = pred.view(-1, self.num_points, 2).cpu().numpy()

        faces = []
        for keypoints, (left, top, width, height) in zip(pred, kept_boxes):
            keypoints[:, 0] = (keypoints[:, 0] + 0.5) * width + left
            keypoints[:, 1] = (keypoints[:, 1] + 0.5) * height + top
            faces.append(keypoints)
        return faces
