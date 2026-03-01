# ⭕ Modular OMR Grader (Legacy Computer Vision)

![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Status](https://img.shields.io/badge/Status-Deprecated-red?style=for-the-badge)

A script-based Optical Mark Recognition (OMR) engine built using traditional Computer Vision techniques (contours, thresholding, and geometric filtering).

> **⚠️ Engineering Retrospective:** This project is archived as a case study in the limitations of "Rule-Based" Computer Vision vs. "Deep Learning."

---

## 🎯 The Goal

To build a grading system that could scan a bubble sheet, detect filled answers, and grade them against a master key without using Neural Networks.

## ⚙️ The Approach (The "Old School" Way)

Instead of training a model, I used **Geometric Constraints**:

1. **Binarization:** Convert image to black & white using Otsu's Thresholding.
2. **Contour Detection:** Find all closed shapes.
3. **Filtering:** Keep shapes that "look like bubbles" based on:
   * `Aspect Ratio` (must be close to 1.0)
   * `Circularity` (must be > 0.7)
   * `Area` (must be between 150-2500 pixels)

## 🐛 Why It Failed (Post-Mortem)

Looking at the debug output `omr_graded_output.jpg`, the fragility of this approach is obvious.

### 1. The "Perfect Circle" Fallacy

* **The Bug:** My code demanded perfect circles (`circularity > 0.7`).
* **The Reality:** Human marking is messy. As seen in **Question 1** (top left), the student filled the bubble, but the ink bled slightly, creating a non-circular blob.
* **The Result:** The code "ignored" the bubble entirely because it failed the geometric test. The student got 0 marks for a correct answer.

### 2. Fragile Row Alignment

* **The Bug:** I used `np.percentile` to slice the image into rows based on Y-coordinates.
* **The Reality:** Because the code missed some bubbles (see point #1), the data distribution changed.
* **The Result:** The "Row Detection" logic drifted. You can see the blue highlight bands are slightly misaligned in the bottom half of the sheet, causing incorrect question mapping.

## 💡 The Pivot to Deep Learning

This failure demonstrated that **hand-crafted features are brittle**. Real-world data (scans, ink bleeds, rotation) requires a system that learns features rather than obeying strict rules.

This experience directly led to my work on the **TB Detection Project**, where I utilized **VGG16 (Transfer Learning)** to handle image noise and variance, achieving **98.5% accuracy** where this script failed.

## 💻 Usage (For testing limitations)

```bash
python modular_omr_grader.py student_sheet.jpg
```
