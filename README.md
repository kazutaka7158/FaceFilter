
# FaceFilter
This is a project that I create a Snapchat filter using pretrained [YOLO](https://drive.google.com/file/d/1Xznn5WgGgfekpXs-fK6kPKRKFrM1DJgI/view?usp=sharing) to detect faces, [Resnet50](https://drive.google.com/file/d/1yxivfwr0EiN-leoKSJL7B66XBMwD9orT/view?usp=sharing) to predict facial landmark with [dlib Dataset](https://drive.google.com/file/d/1WQ-M0UkCkBnXX2ctEFm_X_v-Dx9daHVz/view?usp=sharing).


## Badges  

[![MIT License](https://img.shields.io/badge/License-MIT-green.svg)](https://choosealicense.com/licenses/mit/)  
![Pytorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)



## Run Locally  

Clone the project and install the dependencies with [uv](https://docs.astral.sh/uv/)

~~~bash  
  git clone https://github.com/chirikatori/FaceFilter.git
  cd FaceFilter
  uv sync
~~~

Download the files linked above and place them here:

| File | Location |
|------|----------|
| YOLO face detector | `weights/yolov8m_200e.pt` |
| ResNet50 landmark weights | `weights/resnet_landmark.pth` |
| dlib / 300-W dataset archive | `data/archive.zip` (extracted on the first training run) |

Paths are relative to the folder you run the commands from. Any value in
[`src/facefilter/conf/config.yaml`](src/facefilter/conf/config.yaml) can be
overridden on the command line as `key=value`.

Train landmark model

~~~bash
  uv run facefilter-train num_epochs=50 optimizer=sgd criterion=mae
~~~

Checkpoints, TensorBoard logs and the loss curve are written to `logs/<date>/<time>/`.

Compare predictions with ground truth on random test images

~~~bash
  uv run facefilter-eval checkpoint=logs/<date>/<time>/model.pth
~~~

Run the filter on the webcam, or on a video file

~~~bash  
uv run facefilter
uv run facefilter source=path/to/video.mp4 output_path=outputs/
~~~

`device=cpu` forces CPU; by default CUDA is used when available.

Run the tests

~~~bash
uv run pytest
~~~

## Project Structure

~~~text
src/facefilter/
├── cli/          # entry points: run (facefilter), train, evaluate
├── conf/         # Hydra configs
├── data/         # 300-W XML loader and landmark dataset
├── filters/      # real-time face filter, blending helpers, filter assets
├── models/       # landmark ResNet builder, YOLO loader, hand-written ResNet
├── detection.py  # YOLO face detection helper
├── device.py
├── trainer.py
└── visualizer.py
tests/
~~~

## Usage
After running `main.py`, switch filter by pressing `F` or exit by pressing `ESC`.

## Acknowledgements  

- [Awesome Readme Templates](https://awesomeopensource.com/project/elangosundar/awesome-README-templates)
- [Awesome README](https://github.com/matiassingers/awesome-readme)
- [How to write a Good readme](https://bulldogjob.com/news/449-how-to-write-a-good-readme-for-your-github-project)
- [Create Snapchat filter](https://github.com/spmallick/learnopencv/tree/master/Create-AR-filters-using-Mediapipe)
## Feedback  

If you have any feedback, please reach out to us at thanhnd9904@gmail.com

## License  

[MIT](https://choosealicense.com/licenses/mit/)
