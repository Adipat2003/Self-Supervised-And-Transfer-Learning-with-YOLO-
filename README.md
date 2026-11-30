# Self-Supervised Learning and Object Detection

Two PyTorch coursework experiments explore representation learning and object detection.

- `Self-Supervised Learning by Rotation Prediction on CIFAR10/ResNet18.ipynb` trains a ResNet-18 to predict image rotations, then compares CIFAR-10 classification with pretrained and randomly initialized weights.
- `YOLO Object Detection on PASCAL VOC/MP3_P2.ipynb` trains and evaluates a YOLO-style detector with a ResNet/DetNet backbone on PASCAL VOC 2007. The repository includes the model, loss, dataset, prediction and evaluation code, and an example output video.

## Requirements

Use Python and Jupyter with PyTorch, torchvision, NumPy, OpenCV, matplotlib and tqdm installed. The notebooks were created in a GPU environment. Training takes substantial time and GPU memory. CIFAR-10 and pretrained ResNet weights download through torchvision. No dependency versions or trained model checkpoints are included, so results can vary with the environment.

## Run the CIFAR-10 experiment

Open the rotation notebook in Jupyter from its containing directory and run its cells in order. CIFAR-10 downloads to `data/`. The notebook saves `cifar_net.pth` after rotation training. The final Google Colab export cell is optional and requires Google Drive.

## Run the detector

From the detector directory, download the PASCAL VOC 2007 train/validation and test archives, then convert their XML annotations into the text format consumed by the notebook:

```sh
cd 'YOLO Object Detection on PASCAL VOC'
bash download_data.sh
python prepare_annotations.py
jupyter notebook MP3_P2.ipynb
```

Run the notebook cells in order. The script downloads and extracts datasets into `data/`. Run it only on a fresh data directory. The notebook trains from pretrained backbone weights by default and saves checkpoints under `checkpoints/`. No trained detector checkpoints, input video, or original annotation lists are included. The optional video cell expects a local `veddy.MOV`, and the later checkpoint comparison requires checkpoints produced by training. The included output video is a prior result, not a reproducible checkpoint.

The two notebooks retain their original experiment settings and saved historical outputs. The rotation training loop now uses the requested classification or rotation labels, so newly run results may differ from the saved outputs.
