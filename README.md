# Comparative Clustering and Facial Feature Extraction

CS 670 Artificial Intelligence | NJIT | Fall 2026

Experimental coursework by Alexander Shotayo. The project compares five clustering measures on Wine and Iris, then compares Eigenfaces (PCA) and Fisherfaces (LDA) on the original Yale Face Database. The revised report, executed notebooks, exported Python code, and measured results are included.

## Project structure

| Path | Contents |
| --- | --- |
| [Homework_3_Revised_Report.pdf](Homework_3_Revised_Report.pdf) | Final revised technical report |
| [Homework_3_Question_1_Revised.ipynb](Homework_3_Question_1_Revised.ipynb) | Executed clustering experiment |
| [Homework_3_Question_2_Revised.ipynb](Homework_3_Question_2_Revised.ipynb) | Executed facial feature extraction experiment |
| [src/](src/) | Python source exported from the notebook code cells |
| [Question_1_Results/](Question_1_Results/) | Clustering trials, aggregate metrics, and plots |
| [Question_2_Results/](Question_2_Results/) | Recognition predictions, condition analysis, alignment coordinates, duplicate audit, and plots |
| [requirements.txt](requirements.txt) | Python dependencies |

## Experiment 1: Clustering

The five methods use standardized features and matched initial sample indices across 30 starts per dataset. L1 uses coordinatewise medians; L2 and Mahalanobis use means in their respective spaces; cosine variants use normalized centers. True labels are used only for evaluation. The additional pooled covariance experiment estimates covariance from current predicted cluster residuals, with shrinkage, without reference labels.

Mean matched clustering accuracy (30 starts):

| Measure | Wine | Iris |
| --- | ---: | ---: |
| L1 | 96.39% | 83.18% |
| L2 | 94.81% | 81.07% |
| Global Mahalanobis | 60.58% | 73.71% |
| Cosine | 92.19% | 82.31% |
| Whitened cosine | 67.81% | 76.69% |
| Pooled Mahalanobis (exploratory) | 87.04% | 89.31% |

See the [primary results](Question_1_Results/q1_summary.csv) and [pooled covariance results](Question_1_Results/q1_pooled_summary.csv) for ARI, NMI, variability and convergence. The results are descriptive, not held-out classification scores. Different objectives are not directly comparable. The pooled variant has no general monotonic objective guarantee.

![Wine clustering in a common two-dimensional PCA projection](Question_1_Results/q1_scatter.png)

## Experiment 2: Eigenfaces and Fisherfaces

Five subjects (01, 05, 10, 11, 13), ten distinct images per subject, and all 120 combinations of three held-out photographic conditions. Each split uses 35 training images and 15 test images. Eye centers were located by visual inspection of coordinate grids and entered numerically; these are approximate annotations, not interactive mouse clicks. A similarity transform aligns eyes and crops images to 80 × 100 pixels. Both feature extraction methods are evaluated using nearest-neighbor classification with the same splits.

| Method | Mean recognition accuracy | Lighting conditions |
| --- | ---: | ---: |
| PCA (4) | 86.17% | 70.00% |
| Fisherfaces (4) | 92.56% | 76.85% |
| PCA (30) | 90.89% | 77.59% |

Fisherfaces outperforms four-dimensional PCA on average but does not outperform 30-dimensional PCA on the lighting subset. Each photograph appears in 36 test splits, so repeated predictions are not independent. Results apply to this small duplicate-screened sample.

![Recognition accuracy comparison](Question_2_Results/accuracy.png)

See [condition-level results](Question_2_Results/by_condition.csv), [subject audit](Question_2_Results/subject_audit.csv), and [anchor coordinates](Question_2_Results/anchors.csv).

## Reproduce the experiments

### Google Colab

1. Open [Google Colab](https://colab.research.google.com/) and upload either `.ipynb` notebook.
2. Run all cells in order. Question 1 loads Wine and Iris directly through scikit-learn.
3. For Question 2, download the original Yale A archive from the dataset source below, upload it when prompted, and run all cells. The notebook expects the archive layout used in this experiment, with `subject01.centerlight`-style image names at the ZIP root. If your download uses a different layout, repackage the original images at the ZIP root first. The duplicate audit and image count assertions are intentional.

### Local Jupyter

From the repository root, install dependencies and start Jupyter:

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

For Question 2, place `archive.zip` at the repository root before executing. The exported scripts in `src/` mirror the notebook code for inspection; the notebooks are the canonical executed workflow. Exact runtime measurements vary by machine and library version.

## Data and references

- Wine: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/109/wine).
- Iris: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/53/iris).
- Yale: [official dataset page](https://vision.ucsd.edu/datasets/yale-face-database); [archive source used](https://www.kaggle.com/datasets/olgabelitskaya/yale-face-database). The raw dataset archive is intentionally not redistributed. Some report and notebook figures contain research image examples; review the dataset terms and course policy before making this repository public.
- [Scikit-learn toy datasets](https://scikit-learn.org/stable/datasets/toy_dataset.html).
- Turk and Pentland (1991), [Eigenfaces for Recognition](https://doi.org/10.1162/jocn.1991.3.1.71).
- Belhumeur, Hespanha and Kriegman (1997), [Eigenfaces vs. Fisherfaces](https://doi.org/10.1109/34.598228).
- Liu (2007), [The Bayes decision rule induced similarity measures](https://pubmed.ncbi.nlm.nih.gov/17431305/).

## Scope and limitations

This is a course experiment, not a production face recognition system. Global whitening and the covariance variant are defined explicitly in the report. No general superiority is claimed from two clustering datasets or five face subjects. No open source license is assigned here; respect the course and third-party dataset terms.
