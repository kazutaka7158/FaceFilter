# FaceFilter

[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](https://choosealicense.com/licenses/mit/)
![Python](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)

Snapchat-style AR face filters for a webcam or video file. A YOLOv8 model
detects faces, a ResNet regresses 68 facial landmarks for each face, and a
filter image is warped onto the face with Delaunay triangulation.

## How it works

1. **Face detection.** A YOLOv8 model trained on faces finds a bounding box for
   each face in the frame.
2. **Landmarks.** Each face crop is resized to 224×224 and passed to a ResNet,
   which predicts 68 landmarks in the iBUG 300-W layout.
3. **Smoothing.** When exactly one face is visible, Lucas–Kanade optical flow
   tracks the landmarks between frames to reduce jitter.
4. **Warping.** The filter image is split into triangles over its own 68
   landmarks. Each triangle is warped onto the matching triangle of the face,
   then alpha-blended into the frame.

Included filters: `kaneki`, `anime`, `ironman`, `samurai`.

## Requirements

- Python 3.14 and [uv](https://docs.astral.sh/uv/)
- A webcam, for live mode
- Optional: an NVIDIA GPU. Everything also runs on the CPU, but more slowly.

## Installation

~~~bash
git clone https://github.com/kazutaka7158/FaceFilter.git
cd FaceFilter
uv sync
~~~

`uv sync` installs the CPU build of PyTorch. To use a GPU, change the
`pytorch` index URL in `pyproject.toml` to the CUDA build listed on
[pytorch.org](https://pytorch.org/get-started/locally/) for your driver, then
run `uv sync` again.

Download the model weights and the dataset, and put them in these locations,
relative to the folder you run the commands from:

| File | Download | Location |
|------|----------|----------|
| YOLOv8 face detector | [Google Drive](https://drive.google.com/file/d/1Xznn5WgGgfekpXs-fK6kPKRKFrM1DJgI/view?usp=sharing) | `weights/yolov8m_200e.pt` |
| ResNet50 landmark model | [Google Drive](https://drive.google.com/file/d/1yxivfwr0EiN-leoKSJL7B66XBMwD9orT/view?usp=sharing) | `weights/resnet_landmark.pth` |
| iBUG 300-W dataset (dlib format), needed only for training | [Google Drive](https://drive.google.com/file/d/1WQ-M0UkCkBnXX2ctEFm_X_v-Dx9daHVz/view?usp=sharing) | `data/archive.zip` |

The dataset archive is extracted to `data/ibug_300W_large_face_landmark_dataset/`
on the first training run.

## Usage

### Run the filter

~~~bash
uv run facefilter                      # webcam
uv run facefilter source=1             # another webcam
uv run facefilter source=video.mp4 output_path=outputs/
~~~

In webcam mode, press `F` to switch to the next filter and `ESC` to quit. With
a video file, the result is saved to `<output_path>/annotated_video.mp4`.

### Train the landmark model

~~~bash
uv run facefilter-train
uv run facefilter-train num_epochs=100 optimizer=sgd criterion=mae
uv run facefilter-train train_type=transfer model.num_layers=18
~~~

The terminal shows progress bars for the epochs and the batches, and one row
per epoch with the learning rate, losses, test NME, failure rate and AUC. A
new best checkpoint is marked `★ saved`. When training ends, or when you stop
it with Ctrl+C, it prints the metrics of the best checkpoint and the NME of
each face region.

Each run writes these files to `logs/<date>/<time>/`:

| File | Content |
|---|---|
| `model.pth` | Best checkpoint, chosen by test loss |
| `metrics.json` | Every epoch's metrics and the best epoch |
| `loss.png` | Train and test loss per epoch |
| `ced.png` | Cumulative error distribution of the best checkpoint |
| `events.out.tfevents.*` | TensorBoard logs |

To follow training in TensorBoard:

~~~bash
uv run tensorboard --logdir logs
~~~

#### Metrics

Metrics are computed every epoch on the train and test sets
([`metrics.py`](src/facefilter/metrics.py)). Errors are measured in image
pixels.

| Metric | Meaning |
|---|---|
| `Loss`, `L1` | Training loss (MSE or MAE) and mean absolute error, in box-relative units |
| `NME/inter_ocular` | Mean landmark error divided by the distance between the outer eye corners (points 36 and 45). This is the usual 300-W metric |
| `NME/inter_pupil` | Same, divided by the distance between the eye centres |
| `FailureRate/0.08`, `/0.1` | Share of faces whose inter-ocular NME is above 8% or 10% |
| `AUC/0.08`, `/0.1` | Area under the cumulative error curve up to 8% or 10%. 100% means every face is perfect |
| `NME_region/*` | Inter-ocular NME of the jaw, eyebrows, nose, eyes and mouth |
| `PixelError` | Mean landmark error in pixels of the original image |
| `LR` | Learning rate |

TensorBoard also has a histogram of the per-face test NME (`NME_per_face`).
The released `resnet_landmark.pth` scores 4.04% inter-ocular NME, 1.59%
failure rate @0.08 and 49.7% AUC @0.08 on the 1,008 test faces.

To use a trained model for the filter, copy its `model.pth` to
`weights/resnet_landmark.pth`, or pass
`checkpoint=logs/<date>/<time>/model.pth`.

### Evaluate

This prints the metrics of a checkpoint on the whole test set, then shows
predicted and ground-truth landmarks side by side for 5 random test images:

~~~bash
uv run facefilter-eval checkpoint=logs/<date>/<time>/model.pth
~~~

### Notebooks (Colab and Kaggle)

To train on a free GPU, or to try the filters without installing anything,
use the notebooks in [`notebooks/`](notebooks/): training, evaluation, and
filters on photos and videos. They run on Google Colab, Kaggle and a local
Jupyter; see [`notebooks/README.md`](notebooks/README.md).

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kazutaka7158/FaceFilter/blob/main/notebooks/01_train_landmarks.ipynb)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/kazutaka7158/FaceFilter/blob/main/notebooks/01_train_landmarks.ipynb)

## Configuration

All three commands are [Hydra](https://hydra.cc) apps. To change any value in
[`src/facefilter/conf/config.yaml`](src/facefilter/conf/config.yaml), add
`key=value` to the command. The most useful options:

| Option | Default | Description |
|--------|---------|-------------|
| `device` | `cuda` | `cuda` or `cpu`. Falls back to the CPU when CUDA is unavailable. |
| `source` | `0` | Webcam index or path to a video file |
| `output_path` | `null` | Folder for the annotated video (video files only) |
| `checkpoint` | `weights/resnet_landmark.pth` | Landmark model weights |
| `detector_weights` | `weights/yolov8m_200e.pt` | YOLO weights |
| `num_epochs` | `50` | Number of training epochs |
| `batch_size` | `64` | Training batch size |
| `train_type` | `scratch` | `scratch` trains every layer; `transfer` uses a frozen ImageNet backbone and trains only the head |
| `model.num_layers` | `50` | ResNet depth: `18`, `34` or `50` |
| `optimizer` | `adam` | `adam` or `sgd` (see `conf/optimizer/`) |
| `criterion` | `mse` | `mse` or `mae` (see `conf/criterion/`) |
| `early_stopping` | `false` | Stop when the test loss has not improved for `early_stop_patience` epochs |

## Adding a filter

1. Put a PNG with a transparent background in
   `src/facefilter/filters/images/`.
2. Create a CSV in `src/facefilter/filters/annotations/` with one row per
   landmark: `index,x,y`, for all 68 iBUG landmarks (index `0` to `67`) in the
   pixel coordinates of the PNG. Any extra columns are ignored.
3. Register the image and CSV in `filters_config` in
   [`src/facefilter/filters/config.py`](src/facefilter/filters/config.py).

## Project structure

~~~text
src/facefilter/
├── cli/          # entry points: facefilter, facefilter-train, facefilter-eval
├── conf/         # Hydra configs
├── data/         # 300-W XML loader and landmark dataset
├── filters/      # real-time face filter, blending helpers, filter assets
├── models/       # landmark ResNet builder, YOLO loader, hand-written ResNet
├── detection.py  # YOLO face detection helper
├── device.py     # CPU/GPU selection
├── metrics.py    # NME, failure rate, AUC and per-region landmark metrics
├── trainer.py    # training loop, checkpoints, TensorBoard logging
├── ui.py         # terminal progress bars and result tables
└── visualizer.py # plots for data, augmentations and predictions
notebooks/        # Colab/Kaggle notebooks and their helpers
tests/            # pytest suite: uv run pytest
~~~

## Development

~~~bash
uv run pytest
~~~

The tests use synthetic images and stand-in models, so they need neither the
dataset nor the weights.

## Acknowledgements

- [Create AR filters using Mediapipe](https://github.com/spmallick/learnopencv/tree/master/Create-AR-filters-using-Mediapipe) (LearnOpenCV): the face-warping approach
- [iBUG 300-W](https://ibug.doc.ic.ac.uk/resources/300-W/): facial landmark dataset
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [Awesome Readme Templates](https://awesomeopensource.com/project/elangosundar/awesome-README-templates), [Awesome README](https://github.com/matiassingers/awesome-readme), [How to write a Good readme](https://bulldogjob.com/news/449-how-to-write-a-good-readme-for-your-github-project)

## Feedback

If you have any feedback, please reach out at thanhnd9904@gmail.com.

## License

[MIT](https://choosealicense.com/licenses/mit/)
