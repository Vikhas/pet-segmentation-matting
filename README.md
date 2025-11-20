# Pet Segmentation and Matting Project

This project implements a high-quality deep learning pipeline for pet segmentation and matting. It uses a two-stage approach:
1.  **Segmentation**: A U-Net model generates an initial binary mask.
2.  **Matting**: A specialized matting model refines the mask to produce a soft alpha matte, capturing fine details like fur.

## 📁 Project Structure

```
final_project_delivery/
├── code/                       # All Python source code
│   ├── pipeline.py             # Main pipeline class
│   ├── matting_model.py        # Matting model architecture
│   ├── trimap_generation.py    # Trimap generation logic
│   ├── evaluation.py           # Quantitative evaluation script
│   ├── generate_cutouts.py     # Script to generate transparent PNGs
│   ├── create_showcase.py      # Script to create composite visuals
│   ├── visualize_matting_process.py # Step-by-step process demo
│   └── train_matting_improved.py # Training script for matting model
│
├── models/                     # Trained model weights
│   ├── pet_unet_final_10.keras # U-Net segmentation model
│   └── pet_matting_model_improved.keras # Improved Matting model
│
└── outputs/                    # Generated results
    ├── cutouts/                # Final transparent RGBA PNGs
    ├── showcase/               # Composite images on backgrounds
    ├── evaluation/             # Metrics and comparison images
    └── process_demo/           # Step-by-step visualization images
```

## 🚀 How to Run

### 1. Setup
Ensure you have the required dependencies installed (TensorFlow, NumPy, Matplotlib, Pillow, TensorFlow Datasets).
You may need to adjust the paths in the scripts if you move the `models` folder. Currently, scripts in `code/` expect models to be in specific locations or you might need to update the paths in the `main()` functions.

### 2. Run the Full Pipeline
To process images and see the pipeline in action:
```bash
cd code
python3 pipeline.py
```

### 3. Generate Transparent Cutouts
To generate high-quality transparent PNGs of pets:
```bash
cd code
python3 generate_cutouts.py
```
Results will be saved to `outputs/cutouts/`.

### 4. Create Showcase Composites
To see the pets composited onto different backgrounds (Beach, Living Room, Space):
```bash
cd code
python3 create_showcase.py
```
Results will be saved to `outputs/showcase/`.

### 5. Visualize the Process
To see a step-by-step breakdown of how the alpha matte is created and applied:
```bash
cd code
python3 visualize_matting_process.py
```
Results will be saved to `outputs/process_demo/`.

### 6. Quantitative Evaluation
To calculate IoU, Dice Score, and MAE on the test set:
```bash
cd code
python3 evaluation.py
```
Results will be saved to `outputs/evaluation/`.

## 📊 Performance

The system was evaluated on 200 test samples from the Oxford-IIIT Pet Dataset:
- **Mean IoU**: 0.8369
- **Mean Dice Score**: 0.9068
- **Mean MAE**: 0.1164

## 🖼️ Key Features
- **Robust Segmentation**: Handles various pet breeds and poses.
- **Fine Detail Matting**: Captures fur and whiskers using the improved matting model.
- **Transparent Output**: Produces standard RGBA PNGs ready for compositing.
