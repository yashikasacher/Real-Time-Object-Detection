# Real-Time Object Detection

A real-time object detection application built with **Python, YOLOv8, PyTorch, and OpenCV**. It uses a webcam, image, or video as input and displays detected objects with bounding boxes, class labels, confidence scores, object counts, and live performance information.

## Features

- Live webcam object detection
- Image and video input support
- Bounding boxes, class labels, and confidence scores
- Total object count and per-class count summary
- Approximate frames per second (FPS) and inference time
- Adjustable confidence threshold
- Save an annotated screenshot using the `S` key

## Technology stack

- Python
- Ultralytics YOLOv8
- PyTorch
- OpenCV
- NumPy

## Model

The application uses a pretrained YOLOv8 model. The demonstration screenshots in this repository were captured using `yolov8s.pt` with a confidence threshold of `0.50`. The pretrained model is based on the COCO object-detection dataset, which contains 80 object categories.

**Note:** This project uses pretrained inference; it does not claim custom model training. Detection quality depends on the model's supported classes, lighting, object size, camera quality, and viewing angle.

## Setup

1. Install Python.
2. Clone this repository and open its folder in a terminal.
3. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   On Windows PowerShell:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

4. Install dependencies:

   ```bash
   python -m pip install --upgrade pip
   pip install -r requirements.txt
   ```

## Run

Start webcam detection with the default settings:

```bash
python main.py
```

Run using the YOLOv8s model and a confidence threshold of 0.50:

```bash
python main.py --model yolov8s.pt --confidence 0.50
```

Use another camera:

```bash
python main.py --source 1
```

Run on an image or video:

```bash
python main.py --source "path/to/image.jpg"
python main.py --source "path/to/video.mp4"
```

On first use, Ultralytics may automatically download the selected model weights. An internet connection is required for this initial download.

## Keyboard controls

| Key | Action |
|---|---|
| `Q` or `ESC` | Quit |
| `S` | Save an annotated screenshot |
| `+` or `=` | Increase confidence threshold |
| `-` or `_` | Decrease confidence threshold |

## Demo screenshots

### Cell phone detection
![Cell phone detection](screenshots/01-cell-phone-detection.png)

### Book detection
![Book detection](screenshots/02-book-detection.png)

### Bottle detection
![Bottle detection](screenshots/03-bottle-detection.png)

## Limitations and evaluation

The model can miss objects or confuse visually similar items, especially with small objects, occlusion, unusual angles, or poor lighting. The confidence displayed beside a detection is a model prediction score; it is **not** the same as dataset-level accuracy or precision.

Formal precision, recall, and mean average precision (mAP) have not been calculated for this demonstration because a labelled ground-truth test set was not evaluated.

## References

- [Ultralytics YOLOv8 documentation](https://docs.ultralytics.com/models/yolov8/)
- [COCO dataset](https://cocodataset.org/)
