# RiceLeaf Disease Detection

A machine learning project that spots three common rice leaf diseases from leaf photos using Python, TensorFlow/Keras, and Google Colab.

## What This Project Does
Given a photo of a rice leaf, our model tries to tell which sickness it has:
* **Bacterial leaf blight**
* **Brown spot**
* **Leaf smut**

## Dataset & Setup
* **Total images:** 119 rice leaf pictures (`40` Bacterial leaf blight, `40` Brown spot, `39` Leaf smut).
* **Train / Test split:** **95** practice images (80%) and **24** surprise test images (20%, 8 per disease).
* **Where we ran it:** Moved from a local laptop (where heavy runs caused memory/kernel restarts) to **Google Colab**.

## What We Tested & Results
We tried building from scratch, adding picture tricks (flipping, tilting, zooming), and using a pre-trained helper (`MobileNetV2`) across two image sizes (`64x64` and `128x128`):

| Model & Image Size | Test Accuracy | Simple Takeaway |
| :--- | :--- | :--- |
| **Simple CNN (`64x64`)** | **50.0%** | Solid starting baseline on small, low-res images |
| **Simple CNN + Picture Tricks (`64x64`)** | **41.7%** | Extra twists made learning noisier with only 95 practice images |
| **MobileNetV2 (`64x64`)** | **37.5%** | Tiny `64x64` size squished fine leaf spot details |
| **Simple CNN (`128x128`)** | **37.5%** | Small from-scratch model struggled with extra detail on 95 images |
| **MobileNetV2 (`128x128`)** | **58.3%** | **Best result** — sharper `128x128` images helped `MobileNetV2` see leaf patterns better |

### Winning Model (`MobileNetV2` at `128x128`) Highlights
* Caught **6 out of 8** `Brown_spot` test leaves (`0.75` recall).
* Reached **0.80 precision** on `Bacterial_leaf_blight` (right 4 out of 5 times when it guessed that disease).
* Still had some mix-ups between `Brown_spot` and `Leaf_smut`.

## Challenges & Next Steps
* **Small dataset:** With 119 total images (24 in the test set), just a couple of guesses change the accuracy percentage noticeably.
* **Next steps:** Gather more labeled leaf photos per disease, test slightly larger image sizes or gentle fine-tuning, and keep tracking per-disease scores rather than overall accuracy alone.
