# Lab 13 – Part 1: Vision Transformer (ViT) vs. CNN

**Registration No.:** FA23-BAI-048  
**Personalization digits:** d1 = 4, d2 = 8  
**Random seed:** (d1 × 10) + d2 = **48**  
**Notebook:** `Lab13_ViT_vs_CNN_FA23_BAI_048.ipynb`

---

## Objective
Train a standard CNN and a small Vision Transformer (Mini-ViT) on a CIFAR-10 subset. Then compare how both models perform when the spatial structure of the test images is broken by shuffling image blocks.

## Dataset
- **Source:** CIFAR-10, downloaded through `torchvision`
- **Classes (4):** Airplane, Automobile, Bird, Cat
- **Training set:** 2,000 images (500 per class)
- **Test set:** 500 images (125 per class)
- Images are selected with seed 48 and normalized using the training set's mean and standard deviation.

## Models

| | Model A: CNN | Model B: Mini-ViT |
|---|---|---|
| Structure | 3 × [Conv2D (3×3) → ReLU → MaxPool (2×2)], channels 32 → 64 → 64 | Patch embedding (4×4 patches → 64 tokens) + [CLS] token + learnable positional embeddings |
| Encoder | — | 2 Transformer encoder blocks, 2 attention heads, D = 32, MLP size 64 |
| Head | Flatten (64×4×4) → Linear → 4 classes | LayerNorm on [CLS] → Linear → 4 classes |
| Parameters | 60,420 | 20,964 |

## Training Setup
- Optimizer: Adam (learning rate = 1e-3)
- Loss: cross-entropy
- Batch size: 64
- Epochs: 10, on the original (unshuffled) training set
- Hardware: Google Colab GPU (CUDA)

## Patch-Shuffled Test Set
Each 32×32 test image is split into a **4×4 grid of 16 blocks** (8×8 pixels each). The positions of the blocks are then randomly permuted, with seed 48. Both trained models are evaluated on:
1. **Test Set 1:** original test images
2. **Test Set 2:** patch-shuffled test images

## Results

| Evaluation Metric | Model A (CNN) | Model B (Mini-ViT) |
|---|---|---|
| Total Trainable Parameters | 60,420 | 20,964 |
| Training Time (10 Epochs) | 4.23 s | 2.58 s |
| Accuracy on Original Test Set (%) | 75.00 | 62.80 |
| Accuracy on Patch-Shuffled Test Set (%) | 48.20 | 61.00 |
| Accuracy Drop (Δ%) | **26.80** | **1.80** |

### Training progress (test accuracy on original images)
| Epoch | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| CNN | 49.2 | 59.4 | 64.2 | 70.0 | 70.4 | 67.6 | 70.8 | 74.0 | 71.8 | 75.0 |
| Mini-ViT | 50.8 | 52.4 | 55.4 | 55.2 | 58.0 | 59.2 | 58.0 | 59.8 | 61.4 | 62.8 |

## Observations
1. **Original images:** The CNN did better (75.0% vs. 62.8%). With only 2,000 training images, the CNN benefits from its built-in assumptions about images: locality and weight sharing. The ViT has to learn these from data, so it learns more slowly.
2. **Shuffled images:** The CNN lost 26.8 points, while the ViT lost only 1.8 points. This is the opposite of what the lab expects. Two things explain it:
   - **The ViT's tokens survive the shuffle.** Each 8×8 shuffled block contains exactly four whole 4×4 ViT patches. So the ViT still receives the same patch tokens, only in new positions. After just 10 epochs, its positional embeddings (which start near zero) have learned very little about position. The model therefore behaves almost like a bag of patches, which makes it nearly unaffected by block order.
   - **The CNN's head depends on location.** The CNN uses a linear layer on the flattened 4×4 feature map and has no global pooling. Every weight in that layer is tied to a fixed image location, so moving the blocks breaks the layout the CNN learned. Its local textures survive the shuffle, which is why it stays well above chance (25%) instead of collapsing.
3. **Efficiency:** The Mini-ViT has about one-third as many parameters as the CNN and trained faster here. But its lower accuracy on the original images shows it needs more data or more epochs to catch up.

## How to Run
1. Open the notebook in Google Colab (or any environment with PyTorch and torchvision).
2. Turn on the GPU: *Runtime → Change runtime type → GPU*.
3. Run all cells. CIFAR-10 downloads automatically into `./data`.

**Requirements:** `torch`, `torchvision`, `numpy`, `pandas`, `matplotlib`
