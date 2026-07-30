# Detectron2 Custom Inference Pipeline: Mask Contour Extraction

A specialized computer vision pipeline built with **Facebook Detectron2** and **OpenCV** to perform instance segmentation on batch images. This project focuses on isolating the highest-confidence instance per image and extracting precise **mask outlines** while suppressing bounding boxes and lower-confidence detections.

## 🚀 Features

*   **Batch Processing:** Automatically iterates through folders of images (`.jpg`, `.jpeg`, `.png`).
*   **Smart Filtering:** Implements logic to select only the **top-scoring instance** per image, reducing noise from false positives.
*   **Contour Extraction:** Converts segmentation masks into clean vector-like outlines using OpenCV contour detection.
*   **Bounding Box Suppression:** Removes standard bounding box artifacts for a cleaner visual output.
*   **Modular Design:** Separated inference logic, visualization, and batch execution for easy maintenance.

## 🛠️ Tech Stack

*   **Language:** Python 3.12+
*   **Deep Learning:** PyTorch, Detectron2 (v0.6)
*   **Image Processing:** OpenCV (`cv2`)
*   **Environment:** Google Colab (CUDA 12.6+ compatible)

## 📋 Prerequisites

Ensure you have the following installed:
*   Python 3.8 or higher
*   PyTorch with CUDA support
*   Detectron2 (installation instructions below)
*   OpenCV (`pip install opencv-python`)

### Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/your-username/detectron2-custom-inference-pipeline.git
    cd detectron2-custom-inference-pipeline
    ```

2.  **Install Detectron2:**
    *For Google Colab (as used in this project):*
    ```bash
    !pip install detectron2 -f https://dl.fbaipublicfiles.com/detectron2/wheels/cu121/torch2.4/index.html
    ```
    *For Local Linux/Ubuntu:*
    ```bash
    # Install build dependencies
    sudo apt-get install -y build-essential git
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    git clone https://github.com/facebookresearch/detectron2.git
    cd detectron2
    pip install -e .
    ```

## 📂 Project Structure

```text
.
├── input_images/          # Place your source images here
├── output_images/         # Processed images with outlines will be saved here
├── model_final.pth        # Your trained Detectron2 weights
├── inference_pipeline.py  # Main script containing logic
└── README.md
