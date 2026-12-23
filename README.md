# TensorRT examples for computer vision

Two independent Python scripts explore GPU inference. One converts an EfficientNet classifier and the other runs a YOLO detector using an existing engine.

| Example | Local inputs | Output |
| --- | --- | --- |
| [EfficientNet-B0](efficientNet_tensorrt.py) | `image.jpg` and torchvision weights | `efficientnet.trt` and a printed class index |
| [YOLO detection](yolo_tensorrt_inference.py) | `sample.jpg` and `PPE_detection-nms.trt` | An image with boxes, labels, and confidence scores |

## Before running

Use an NVIDIA GPU with compatible CUDA, TensorRT, and PyTorch builds. Supply the images and YOLO engine separately. The two scripts use different serialization formats, so the classifier output cannot be loaded by the detector.

- **Classification** uses torchvision, Pillow, and torch2trt. Check the `torch2trt` import and call against your installed version and put the model and input on the same CUDA device. The final smoke test uses a tensor of ones.
- **Detection** uses OpenCV, NumPy, Pillow, and TensorRT. Match the engine bindings and class names to your model before interpreting the boxes.

## Check a YOLO engine before inference

The [inference loop](yolo_tensorrt_inference.py) allocates buffers from the engine's binding shapes. Check these assumptions before running it with another engine.

| Binding | Expected contents |
| --- | --- |
| `images` | A contiguous float32 batch of shape `[1, 3, 640, 640]`, scaled to [0, 1] |
| `num_dets` | Number of valid detections for the image |
| `det_boxes` | Box coordinates in the padded image |
| `det_scores`, `det_classes` | Scores and class indices in the same order as the boxes |

The script pads the resized image to a square and maps detections back to the original frame. It expects post-NMS outputs and fixed dimensions. A raw prediction tensor or an unresolved dynamic shape requires different output handling.
