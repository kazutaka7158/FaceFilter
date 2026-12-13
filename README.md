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

Each run writes the best checkpoint (`model.pth`, chosen by test loss), the
TensorBoard logs and `loss.png` to `logs/<date>/<time>/`. To follow training
in TensorBoard:

~~~bash
uv run tensorboard --logdir logs
~~~

To use a trained model for the filter, copy its `model.pth` to
`weights/resnet_landmark.pth`, or pass
`checkpoint=logs/<date>/<time>/model.pth`.

### Evaluate

This shows predicted and ground-truth landmarks side by side for 5 random test
images:

~~~bash
uv run facefilter-eval checkpoint=logs/<date>/<time>/model.pth
~~~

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
├── trainer.py    # training loop, checkpoints, TensorBoard logging
└── visualizer.py # plots for data, augmentations and predictions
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
