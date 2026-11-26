# CNN Feature Visualization, Parameter Audit & Critical Analysis

## Project Overview

This notebook explores how Convolutional Neural Networks (CNNs) detect and process visual features. It implements fundamental CNN operations from scratch, visualizes the resulting feature maps, builds and compares two small CNN architectures, audits their trainable parameters, and answers critical-thinking questions using evidence produced by the experiments.

The notebook is designed to run on a CPU; a GPU is not required.

## Main Objectives

- Understand how convolution kernels detect patterns such as edges, textures, and intensity changes.
- Implement convolution, ReLU activation, max pooling, and average pooling using NumPy.
- Visualize the output of each processing stage for five custom kernels.
- Build two CNN models using TensorFlow/Keras and compare 3×3 and 5×5 kernels.
- Calculate trainable parameters manually and verify the results against Keras.
- Investigate receptive fields, pooling behavior, activation functions, and common training problems.

## Notebook Contents

### Part I — CNN Feature Visualization

1. **Environment setup:** Imports the required libraries, sets random seeds, and creates a `figures/` output folder.
2. **Image loading and preprocessing:** Creates a 256×256 synthetic grayscale building facade containing edges, windows, textures, gradients, and text. A real sample image is also loaded for comparison. An optional upload setting allows a custom image to be used.
3. **Custom kernels:** Defines five 3×3 filters:
   - Sobel-X
   - Sobel-Y
   - Sharpen
   - Gaussian blur
   - Emboss
4. **Convolution:** Implements the operation from scratch and checks the result against an independent implementation.
5. **ReLU:** Applies the activation function \(f(x)=\max(0,x)\).
6. **Pooling:** Implements 2×2 max pooling and average pooling with stride 2.
7. **Feature-map visualization:** Produces a 5×4 grid showing the raw convolution, ReLU, max-pooling, and average-pooling results for each kernel.

### Part II — CNN Model Implementation and Parameter Audit

Two small CNN architectures are created and compared:

- **Model A:** Uses 3×3 convolution kernels and max pooling.
- **Model B:** Uses 5×5 convolution kernels and average pooling.

The notebook calculates the trainable parameters manually, compares them with the actual TensorFlow/Keras model summaries, checks alternative padding and pooling arrangements, and calculates the percentage increase in parameters.

### Part III — Critical Thinking and Analysis

The notebook investigates five questions using its own generated feature maps and model experiments. Topics include:

- The effect of ReLU on negative feature responses.
- Differences between max pooling and average pooling.
- The parameter cost and receptive-field advantages of larger kernels.
- The relationship between ReLU and max pooling.
- Filter initialization, learning-rate problems, dead filters, and the use of Leaky ReLU.

It also includes a final results checklist, conclusion, and viva preparation questions.

## Technologies and Libraries

The notebook uses:

- **Python** — main programming language.
- **NumPy** — numerical operations and custom convolution/pooling implementations.
- **Pandas** — tabular results and data handling.
- **Matplotlib** — feature-map plots and visualizations.
- **OpenCV (cv2)** — image processing and image decoding.
- **scikit-image** — sample image data and image resizing.
- **SciPy** — signal-processing utilities and verification.
- **TensorFlow / Keras** — CNN model construction, model summaries, and checks.

Google Colab already includes these libraries in its standard runtime. If running locally, install any missing dependencies:

```bash
pip install numpy pandas matplotlib opencv-python scikit-image scipy tensorflow
```

## How to Run

### Option 1 — Google Colab (Recommended)

1. Open [Google Colab](https://colab.research.google.com/).
2. Upload `Features-of-CNN.ipynb`.
3. Open the notebook.
4. Select **Runtime → Run all**.
5. Wait for all cells to finish executing.
6. Review the printed parameter tables, critical-thinking answers, plots, and final checks.

No GPU is required.

### Option 2 — Jupyter Notebook

1. Install Python and the libraries listed above.
2. Start Jupyter Notebook or JupyterLab.
3. Open `Features-of-CNN.ipynb`.
4. Run all cells from top to bottom.

The optional image-upload feature is specifically designed for Google Colab. The notebook uses its synthetic facade image by default, so uploading a custom image is not necessary.

## Using Your Own Image

By default, the notebook uses the generated synthetic building facade. To use a custom image in Google Colab:

1. Find the `USE_OWN_IMAGE` variable in the image-selection section.
2. Change its value from `False` to `True`.
3. Run the notebook.
4. Use the upload prompt to select an image.

The image is converted to grayscale, center-cropped to a square, resized to 256×256, and normalized to the range [0, 1]. If uploading fails, the notebook falls back to the synthetic facade.

**Note:** The written critical analysis uses coordinates and measurements from the default synthetic facade. If a different image is selected, those explanations may no longer describe the displayed image accurately.

## Generated Outputs

During execution, the notebook creates a `figures/` folder. It saves visualization figures and supporting outputs, including:

- Input-image visualizations.
- Feature-map and processing-stage plots.
- CNN model summaries (`model_summaries.txt`).
- Supporting statistics and result files, including CSV output where generated.

The final notebook section also provides an option to package the generated figures and supporting files into a ZIP archive.

## Important Concepts Demonstrated

| Concept | Purpose |
|---|---|
| Convolution | Detects local patterns by applying a kernel to image regions. |
| Feature map | Shows the response of a filter across an image. |
| ReLU | Replaces negative activations with zero. |
| Max pooling | Retains the maximum value in each pooling window. |
| Average pooling | Retains the mean value in each pooling window. |
| Parameters | Trainable weights and biases in a neural network. |
| Receptive field | The region of the original input that can affect an output value. |
| Leaky ReLU | Allows a small negative output instead of setting all negative inputs to zero. |

## Repository Structure

```text
.
├── Features-of-CNN.ipynb
├── README.md
└── figures/                 # Created when the notebook is executed
    ├── *.png
    ├── model_summaries.txt
    └── supporting result files
```

The `figures/` folder is generated during execution and may not exist before the notebook is run.

## Expected Learning Outcomes

After completing the notebook, a student should be able to:

- Explain how convolution filters respond to image structures.
- Describe the purpose and effect of ReLU and pooling operations.
- Interpret feature maps and compare different filters.
- Calculate CNN trainable parameters manually.
- Verify model architecture calculations using Keras.
- Explain how kernel size affects parameter count and receptive field.
- Discuss common CNN training issues using experimental evidence.

## Author

**Mohsin Ashraf**  
Deep Learning & Computer Vision (Lab)
