"""Helpers shared by the FaceFilter notebooks.

They run the same way on Google Colab, Kaggle and a local Jupyter: the
notebook's first cell clones the repository, puts ``src/`` and this folder on
``sys.path`` and calls ``setup()``. Nothing here is needed by the package.
"""
import json
import os
import shutil
import subprocess
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path

# Google Drive file ids of the files linked from the README.
DRIVE_FILES = {
    "weights/yolov8m_200e.pt": "1Xznn5WgGgfekpXs-fK6kPKRKFrM1DJgI",
    "weights/resnet_landmark.pth": "1yxivfwr0EiN-leoKSJL7B66XBMwD9orT",
    "data/archive.zip": "1WQ-M0UkCkBnXX2ctEFm_X_v-Dx9daHVz",
}
DATASET_DIR = Path("data/ibug_300W_large_face_landmark_dataset")
TRAIN_XML = "labels_ibug_300W_train.xml"
KAGGLE_INPUT = Path("/kaggle/input")

# Installed on top of the platform's own torch, torchvision, numpy and
# opencv, which are already built for its GPU. Hydra 1.4 is required for
# the configs' execution allowlist.
REQUIREMENTS = [
    "hydra-core>=1.4.0rc3",
    "albumentations",
    "ultralytics",
    "rich>=13",
    "ipywidgets",  # rich progress bars in Jupyter
    "gdown",
    "tensorboard",
    "pandas",
    "matplotlib",
]


def detect_platform() -> str:
    """'colab', 'kaggle' or 'local'."""
    if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
        return "colab"
    if "KAGGLE_KERNEL_RUN_TYPE" in os.environ:
        return "kaggle"
    return "local"


@dataclass
class Env:
    platform: str
    root: Path       # repository folder, also the working directory
    logs: Path       # where training runs are saved (may be a symlink target)
    outputs: Path    # where results to keep are written
    device: str


def setup(root, install: bool | None = None, drive: bool = False) -> Env:
    """Prepare the notebook: install packages, cd to the repo, make the
    package importable and keep training logs where they survive the session.

    ``install`` defaults to True on Colab and Kaggle; locally the project's
    own environment (``uv sync``) is expected. ``drive`` (Colab) saves logs
    to Google Drive.
    """
    platform = detect_platform()
    root = Path(root).resolve()
    if install is None:
        install = platform != "local"
    if install:
        print("Installing packages...")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        *REQUIREMENTS], check=True)

    os.chdir(root)
    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    # So that `!python -m facefilter.cli.train ...` also finds the package.
    os.environ["PYTHONPATH"] = os.pathsep.join(
        p for p in (src, os.environ.get("PYTHONPATH")) if p)

    outputs = _outputs_dir(platform, drive)
    logs = _link_logs(root, outputs, platform)

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = torch.cuda.get_device_name(0) if device == "cuda" else "none"
    print(f"Platform  {platform}\n"
          f"Python    {sys.version.split()[0]}\n"
          f"PyTorch   {torch.__version__}\n"
          f"GPU       {gpu}\n"
          f"Repo      {root}\n"
          f"Logs      {logs}")
    if device == "cpu":
        print("\nNo GPU found: training and video filtering will be slow. "
              "Colab: Runtime > "
              "Change runtime type > T4 GPU. Kaggle: Settings > "
              "Accelerator > GPU T4 x2.")
    return Env(platform, root, logs, outputs, device)


def _outputs_dir(platform: str, drive: bool) -> Path:
    if platform == "kaggle":
        return Path("/kaggle/working")
    if platform == "colab" and drive:
        from google.colab import drive as gdrive
        gdrive.mount("/content/drive")
        return Path("/content/drive/MyDrive/FaceFilter")
    if platform == "colab":
        return Path("/content/outputs")
    return Path.cwd() / "outputs"


def _link_logs(root: Path, outputs: Path, platform: str) -> Path:
    """Point ``<root>/logs`` (where the Trainer writes) at ``outputs/logs``
    when the repository itself is not kept after the session."""
    logs = root / "logs"
    if platform == "local":
        logs.mkdir(exist_ok=True)
        return logs
    target = outputs / "logs"
    target.mkdir(parents=True, exist_ok=True)
    if logs.is_symlink():
        logs.unlink()
    elif logs.is_dir():
        if any(logs.iterdir()):
            print(f"{logs} already holds runs; they stay there.")
            return logs
        logs.rmdir()
    logs.symlink_to(target, target_is_directory=True)
    return target


# --------------------------------------------------------------- downloads
def find_input(name: str, max_depth: int = 4) -> Path | None:
    """A file or folder called ``name`` among Kaggle's input datasets."""
    if not KAGGLE_INPUT.is_dir():
        return None
    for dirpath, dirnames, filenames in os.walk(KAGGLE_INPUT):
        depth = len(Path(dirpath).relative_to(KAGGLE_INPUT).parts)
        if name in filenames or name in dirnames:
            return Path(dirpath) / name
        if depth >= max_depth:
            dirnames.clear()
    return None


def download(relative_path: str) -> Path:
    """Return ``relative_path`` (a key of ``DRIVE_FILES``), downloading it
    from Google Drive unless it, or a Kaggle input of the same name, exists.
    """
    path = Path(relative_path).resolve()
    if path.is_file() and path.stat().st_size > 0:
        print(f"Found {relative_path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    attached = find_input(path.name)
    if attached is not None and attached.is_file():
        print(f"Using Kaggle input {attached}")
        path.symlink_to(attached)
        return path

    import gdown
    print(f"Downloading {relative_path} from Google Drive...")
    result = gdown.download(id=DRIVE_FILES[relative_path], output=str(path),
                            quiet=False)
    if result is None or not path.is_file():
        raise RuntimeError(
            f"Google Drive refused {relative_path}; it limits downloads per "
            f"day. Try again later, or upload the file to {path} yourself "
            "(on Kaggle: Add Input, and the file is found automatically).")
    return path


def download_weights() -> tuple[Path, Path]:
    """The YOLO face detector and the released landmark model."""
    return (download("weights/yolov8m_200e.pt"),
            download("weights/resnet_landmark.pth"))


def prepare_dataset() -> Path:
    """Return the 300-W dataset folder, extracting or downloading it if
    needed. On Kaggle, an attached input that holds it is used as is."""
    if (DATASET_DIR / TRAIN_XML).is_file():
        print(f"Found {DATASET_DIR}")
        return DATASET_DIR.resolve()
    attached = find_input(TRAIN_XML, max_depth=5)
    if attached is not None:
        print(f"Using Kaggle input {attached.parent}")
        return attached.parent

    archive = download("data/archive.zip")
    with zipfile.ZipFile(archive) as zf:
        members = zf.infolist()
        print(f"Extracting {len(members)} files...")
        step = max(1, len(members) // 10)
        for i, member in enumerate(members, 1):
            zf.extract(member, DATASET_DIR.parent)
            if i % step == 0:
                print(f"  {100 * i // len(members)}%")
    if not (DATASET_DIR / TRAIN_XML).is_file():
        raise RuntimeError(f"{archive} did not contain {DATASET_DIR}")
    return DATASET_DIR.resolve()


# ----------------------------------------------------------------- results
def latest_run(logs: str | Path = "logs") -> Path:
    """The newest training run folder (``logs/<date>/<time>``)."""
    runs = [p.parent for p in Path(logs).glob("*/*/metrics.json")]
    if not runs:
        raise FileNotFoundError(f"No finished run in {logs}")
    return max(runs, key=lambda p: p.stat().st_mtime)


def load_metrics(run_dir) -> dict:
    with open(Path(run_dir) / "metrics.json") as f:
        return json.load(f)


def history_table(run_dir):
    """One row per epoch: learning rate, losses and the main metrics."""
    import pandas as pd

    rows = []
    for record in load_metrics(run_dir)["history"]:
        row = {"epoch": record["epoch"] + 1, "lr": record["lr"],
               "time_s": round(record["time"], 1)}
        for split in ("train", "test"):
            for key, value in (record[split] or {}).items():
                row[f"{split}_{key}"] = value
        rows.append(row)
    return pd.DataFrame(rows).set_index("epoch")


def plot_history(run_dir):
    """Loss, NME, failure rate/AUC and per-region NME across epochs."""
    import matplotlib.pyplot as plt

    df = history_table(run_dir)
    has_test = "test_loss" in df
    split = "test" if has_test else "train"
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    ax = axes[0, 0]
    for s in ("train", "test"):
        if f"{s}_loss" in df:
            ax.plot(df.index, df[f"{s}_loss"], label=s)
    ax.set_yscale("log")
    ax.set_title("Loss")

    ax = axes[0, 1]
    for s in ("train", "test"):
        if f"{s}_nme_io" in df:
            ax.plot(df.index, 100 * df[f"{s}_nme_io"], label=s)
    ax.set_title("NME inter-ocular (%)")

    ax = axes[1, 0]
    for key in df.columns:
        if key.startswith((f"{split}_fr@", f"{split}_auc@")):
            ax.plot(df.index, 100 * df[key],
                    label=key.removeprefix(f"{split}_"))
    ax.set_title(f"Failure rate and AUC, {split} (%)")

    ax = axes[1, 1]
    for region in ("jaw", "eyebrows", "nose", "eyes", "mouth"):
        if f"{split}_nme_{region}" in df:
            ax.plot(df.index, 100 * df[f"{split}_nme_{region}"],
                    label=region)
    ax.set_title(f"NME by region, {split} (%)")

    for ax in axes.flat:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
        if ax.has_data():
            ax.legend()
    fig.tight_layout()
    return fig


def show_images(*paths, width: int = 520):
    from IPython.display import Image, display

    for path in paths:
        if Path(path).is_file():
            display(Image(filename=str(path), width=width))


def show_bgr(images, titles=None, cols: int = 3, size: float = 5.0):
    """Show OpenCV (BGR) images in a grid."""
    import cv2
    import matplotlib.pyplot as plt

    images = list(images)
    rows = (len(images) + cols - 1) // cols
    cols = min(cols, len(images))
    h, w = images[0].shape[:2]
    fig, axes = plt.subplots(rows, cols, squeeze=False,
                             figsize=(size * cols, size * rows * h / w + 0.4))
    for ax in axes.flat:
        ax.axis("off")
    for i, image in enumerate(images):
        ax = axes.flat[i]
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        if titles:
            ax.set_title(titles[i])
    fig.tight_layout()
    plt.show()


def archive_run(run_dir, outputs) -> Path:
    """Zip a run folder into ``outputs`` (for downloading)."""
    run_dir = Path(run_dir)
    outputs = Path(outputs)
    outputs.mkdir(parents=True, exist_ok=True)
    name = "run-" + "-".join(run_dir.parts[-2:])
    return Path(shutil.make_archive(str(outputs / name), "zip", run_dir))


# ------------------------------------------------------------------- video
def make_demo_video(image_path, output_path, seconds: float = 4,
                    fps: int = 20) -> Path:
    """A short clip that slowly zooms into a still image, to try the video
    pipeline (detection, landmarks, optical-flow smoothing) without a
    video file."""
    import cv2
    import numpy as np

    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(image_path)
    h, w = image.shape[:2]
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(output_path),
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    frames = int(seconds * fps)
    for i in range(frames):
        zoom = 1 + 0.25 * np.sin(np.pi * i / max(frames - 1, 1))
        cw, ch = int(w / zoom), int(h / zoom)
        x, y = (w - cw) // 2, (h - ch) // 2
        frame = cv2.resize(image[y:y + ch, x:x + cw], (w, h))
        writer.write(frame)
    writer.release()
    return output_path


def _sample_frames(path, count: int):
    import cv2

    cap = cv2.VideoCapture(str(path))
    total = max(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 1)
    frames = []
    for i in range(count):
        cap.set(cv2.CAP_PROP_POS_FRAMES, i * (total - 1) // max(count - 1, 1))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    return frames


def show_video(path, width: int = 640):
    """Play a video inline. OpenCV writes MPEG-4 part 2, which browsers do
    not play, so it is re-encoded to H.264 with ffmpeg first."""
    from IPython.display import Video, display

    path = Path(path)
    playable = path.with_name(path.stem + "_h264.mp4")
    if shutil.which("ffmpeg") is None:
        print(f"ffmpeg not found, so a few frames are shown instead. The "
              f"video is at {path}")
        show_bgr(_sample_frames(path, 3), cols=3, size=4)
        return
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(path),
                    "-vcodec", "libx264", "-pix_fmt", "yuv420p",
                    str(playable)], check=True)
    display(Video(str(playable), embed=True, width=width,
                  html_attributes="controls loop autoplay muted"))


# ------------------------------------------------------------------ inputs
def upload_file(folder="uploads") -> Path | None:
    """Colab: ask for a file and return where it was saved."""
    if detect_platform() != "colab":
        print("Uploading works on Colab only. On Kaggle, add the file as "
              "input data and set its /kaggle/input/... path instead.")
        return None
    from google.colab import files

    folder = Path(folder)
    folder.mkdir(exist_ok=True)
    uploaded = files.upload()
    if not uploaded:
        return None
    name, data = next(iter(uploaded.items()))
    path = folder / Path(name).name
    path.write_bytes(data)
    return path


_TAKE_PHOTO_JS = """
async function takePhoto(quality) {
  const div = document.createElement('div');
  const button = document.createElement('button');
  button.textContent = 'Capture';
  div.appendChild(button);
  const video = document.createElement('video');
  video.style.display = 'block';
  const stream = await navigator.mediaDevices.getUserMedia({video: true});
  document.body.appendChild(div);
  div.appendChild(video);
  video.srcObject = stream;
  await video.play();
  google.colab.output.setIframeHeight(document.documentElement.scrollHeight, true);
  await new Promise((resolve) => button.onclick = resolve);
  const canvas = document.createElement('canvas');
  canvas.width = video.videoWidth;
  canvas.height = video.videoHeight;
  canvas.getContext('2d').drawImage(video, 0, 0);
  stream.getVideoTracks()[0].stop();
  div.remove();
  return canvas.toDataURL('image/jpeg', quality);
}
"""


def colab_take_photo(path="uploads/webcam.jpg", quality: float = 0.9) -> Path:
    """Colab: take a webcam photo in the browser and save it."""
    from base64 import b64decode

    from google.colab.output import eval_js
    from IPython.display import Javascript, display

    display(Javascript(_TAKE_PHOTO_JS))
    data = eval_js(f"takePhoto({quality})")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b64decode(data.split(",")[1]))
    return path
