# RELIABLE REJECTION UNDER IMAGE DEGRADATION USING QUALITY AWARE VERIFICATION FRAMEWORK

A lightweight quality-aware face verification framework that improves verification reliability under degraded imaging conditions by combining **ArcFace embeddings**, **MUSIQ image quality assessment**, and a **Multi-Layer Perceptron (MLP)**.

Unlike traditional verification systems that rely on a fixed cosine similarity threshold, this project learns verification confidence from multiple features, resulting in significantly improved performance on degraded, natural, and low-quality face images.

## MOTIVATION

Most modern face recognition systems perform verification using a simple pipeline:

```text
Face Image
    ↓
ArcFace
    ↓
Embedding
    ↓
Cosine Similarity
    ↓
Fixed Threshold
    ↓
Accept / Reject
```

Although effective under controlled conditions, fixed-threshold verification often fails when images suffer from:

- Motion blur
- Low resolution
- Poor illumination
- Compression artifacts
- Natural image degradation

A degraded image may produce the same cosine similarity as a high-quality image, even though the confidence of the prediction is much lower.

This project addresses that limitation by incorporating **image quality** and **similarity margin** into the final decision.

## PROPOSED FRAMEWORK

Instead of relying only on cosine similarity, the proposed framework combines three complementary features:

- **Cosine Similarity** (ArcFace)
- **Similarity Margin** (difference between the best similarity score and second-best similarity score)
- **MUSIQ Quality Score** (perceptual image quality)

These features are provided to a lightweight Multi-Layer Perceptron (MLP), which predicts whether a verification attempt should be **accepted** or **rejected**.

```text
Gallery Images
│
├── ArcFace Embeddings
│
└── Gallery Database
        ↓
    Probe Image
        ↓
    ArcFace Embedding
        ↓
    MUSIQ Quality Score
        ↓
    Cosine Similarity Search
        ↓
    Best Similarity Score
        ↓
    Margin (Best Score - Second Best Score)
        ↓
    Feature Vector (Gives 3-D Vector)
        ↓
    MLP Verification Model
        ↓
    Accept / Reject
        ↓
    Predicted Identity
```

## FEATURES

- ArcFace-based face embeddings
- MUSIQ no-reference image quality assessment
- Similarity margin estimation
- Lightweight MLP verification classifier
- Extensive ablation study
- TinyFace evaluation
- Cross-demographic evaluation (African and Asian Datasets)
- Unknown identity testing
- Confusion matrix generation

## REPOSITORY STRUCTURE

```text
Reliable-Rejection-Under-Degradation/
│
├── verification_mlp/
│   └── multiLayer/
│       └── mlp_multiLayer_fullExtended/
│           ├── clean/
│           ├── degraded/
│           ├── natural/
│           ├── unknown/
│           ├── tinyface/
│           ├── african_dataset/
│           ├── asian_dataset/
│           ├── train_mlp/
│           ├── test_mlp/
│           ├── comapre_magFace/
│           ├── compare_vggNet/
│           ├── save_model/
│           ├── save_scaler/
│           ├── embedding generation/
│           ├── faceCropping/
│           └── csv_generation/
│
├── far_test_calculation/
│   ├── closed_set_calibration/
│   └── open_set_calibration/
│
├── ablation_study/
│   ├── test_A1_sim/
│   ├── test_A2_simMarg/
│   ├── test_A3_simQuali/
│   ├── test_A4_qualiMarg/
│   └── test_A5_all/
│
├── verification_svm/
│   ├── clean/
│   ├── degraded/
│   ├── unknown/
│   ├── tinyface/
│   ├── dataset_split_creation/
│   ├── lfw_dataset/
│   ├── train_svm/
│   ├── test_svm/
│   ├── impostor_testing/
│   ├── hardNegatives_generation/
│   ├── save_model/
│   ├── save_scaler/
│   └── embedding generation/
│       ├── faceCropping/
│
├── figures/
│
├── plotCreation/
│
└── README.md
```

## METHODOLOGY

### 1. FACE DETECTION

Faces are represented using **ArcFace (Buffalo-L)** embeddings.

### 2. IMAGE QUALITY ASSESSMENT

Probe image quality is estimated using the **MUSIQ** no-reference image quality assessment model.

### 3. SIMILARITY SEARCH

Each probe embedding is compared against every gallery embedding using cosine similarity.

For each probe, the framework computes:

- Best similarity
- Second-best similarity
- Similarity margin

### 4. VERIFICATION

The final feature vector:

**[Similarity, Margin, Quality Score]**

is passed to a Multi-Layer Perceptron, which predicts whether the verification should be accepted or rejected.

## DATASETS USED

The framework was evaluated on multiple datasets covering different verification scenarios.

| Dataset | Purpose |
|---|---|
| Clean | Baseline verification |
| Degraded | Synthetic image degradation |
| Natural | Real-world image degradation |
| Unknown | Unknown identity rejection |
| TinyFace like | Low-resolution face verification |
| African Dataset | Cross-demographic evaluation |

## ABLATION STUDY

To evaluate the contribution of each feature, five different models were trained.

| Model | Features |
|---|---|
| A1 | Similarity |
| A2 | Similarity + Margin |
| A3 | Similarity + Quality |
| A4 | Margin + Quality |
| A5 | Similarity + Margin + Quality |

The study demonstrates that incorporating image quality and confidence estimation substantially improves verification performance compared to similarity-only verification.

## RESULTS

The proposed framework consistently outperformed conventional fixed-threshold verification across multiple datasets.

Key observations include:

- Improved verification under degraded images
- Higher robustness on TinyFace like datasets
- Better generalization across demographics
- Reduced false rejections
- Maintained low false acceptance rate

Example evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1 Score
- True Acceptance Rate (TAR)
- False Rejection Rate (FRR)
- True Rejection Rate (TRR)
- False Acceptance Rate (FAR)

## TECHNOLOGIES USED

- Python
- PyTorch
- ArcFace (InsightFace)
- RetinaFace
- MUSIQ (PyIQA)
- NumPy
- Pandas
- Scikit-learn
- OpenCV
- Matplotlib
- Seaborn

---

# BACKBONE-AGNOSTIC EXTENSION

To investigate whether QuAVF depends on a particular face-recognition architecture, the framework was extended to support additional pretrained face-recognition backbones.

Alongside the original ArcFace implementation, two additional backbones were integrated:

- **MagFace**
- **AdaFace**

The objective of this extension is to investigate whether the quality-aware verification mechanism can operate with different embedding extractors while retaining the same underlying verification strategy.

Rather than relying on a particular embedding architecture, QuAVF operates on derived matching and image-quality statistics.

### 1. MAGFACE INTEGRATION

MagFace was integrated as an independent face-embedding extraction pipeline.

- Pretrained backbone: MagFace iResNet100.
- Embedding dimension: 512.
- Face alignment: RetinaFace-based alignment using five facial landmarks.
- Input resolution: 112 × 112.
- Embeddings are extracted independently for gallery and probe images.
- Embedding metadata and magnitude information are retained.

MagFace produces embeddings whose feature magnitude is related to face-image quality. The magnitude information is retained separately for further analysis, while the primary three-feature QuAVF experiment uses the same quality, similarity and margin feature representation.

**MagFace pipeline:**

```text
Aligned Face Images
        ↓
MagFace iResNet100
        ↓
512-D Face Embeddings
        ↓
Gallery Embedding Database
        ↓
Probe-to-Gallery Cosine Similarity
        ↓
Best Similarity + Margin
        ↓
MUSIQ Quality Score
        ↓
3-D QuAVF Feature Vector
        ↓
MagFace-Specific MLP
        ↓
Accept / Reject
```

### 2. ADAFACE INTEGRATION

AdaFace was integrated as another independent embedding extraction pipeline.

- Pretrained backbone: AdaFace IR-101 (R100).
- Pretrained checkpoint: MS1MV2.
- Embedding dimension: 512.
- Input resolution: 112 × 112.
- Official AdaFace preprocessing conventions are followed.
- Gallery and probe embeddings are generated independently.

AdaFace uses quality-adaptive margins during face-recognition training. In this project, its pretrained network is used as an embedding extractor, while the QuAVF classifier is trained separately.

**AdaFace pipeline:**

```text
Aligned Face Images
        ↓
AdaFace IR-101
        ↓
512-D Face Embeddings
        ↓
Gallery Embedding Database
        ↓
Probe-to-Gallery Cosine Similarity
        ↓
Best Similarity + Margin
        ↓
MUSIQ Quality Score
        ↓
3-D QuAVF Feature Vector
        ↓
AdaFace-Specific MLP
        ↓
Accept / Reject
```

### 3. BACKBONE-SPECIFIC QUAVF TRAINING

Each backbone has its own feature-generation and classifier-training pipeline.

The three backbones are not required to share the same embedding space. Instead, their embeddings are independently converted into quality-aware verification features.

For the MagFace and AdaFace extension, the input representation is:

\[
X = [q(x), s^{(1)}, m]
\]

where:

- \(q(x)\) represents the MUSIQ image-quality score.
- \(s^{(1)}\) represents the best cosine similarity.
- \(m\) represents the similarity margin.

A separate scaler and MLP are trained for each backbone.

This ensures that the classifier learns the score distribution and feature characteristics associated with its respective embedding extractor.

### 4. EXPERIMENTAL PIPELINE

Each additional backbone follows five stages:

| Stage | Notebook | Purpose |
|---|---|---|
| 1 | extract_embeddings.ipynb | Extract pretrained face embeddings |
| 2 | generate_features.ipynb | Generate quality-aware verification features |
| 3 | train_mlp.ipynb | Train a backbone-specific QuAVF classifier |
| 4 | evaluate.ipynb | Evaluate test-set verification performance |
| 5 | make_figures.ipynb | Generate evaluation plots and visualizations |

The resulting pipelines are independent:

```text
                 Face Images
                      |
          +-----------+-----------+
          |           |           |
        ArcFace     MagFace     AdaFace
          |           |           |
       Embeddings  Embeddings  Embeddings
          |           |           |
       Features    Features    Features
          |           |           |
       MLP-A       MLP-M       MLP-D
          |           |           |
       Results     Results     Results
          |           |           |
          +-----------+-----------+
                      |
             Backbone Comparison
```

### 5. MAGFACE AND ADAFACE EXPERIMENTAL RESULTS

The following results were obtained from the current MagFace and AdaFace test evaluations.

| Metric | MagFace | AdaFace |
|---|---:|---:|
| Test samples | 60 | 60 |
| Accuracy | 98.33% | 95.00% |
| Precision | 100.00% | 100.00% |
| Recall / TAR | 96.67% | 90.00% |
| F1-score | 98.31% | 94.74% |
| FAR | 0.00% | 0.00% |
| FRR | 3.33% | 10.00% |
| TRR | 100.00% | 100.00% |
| ROC-AUC | 0.9733 | 0.9678 |

**MagFace confusion matrix:**

```text
[[30  0]
 [ 1 29]]
```

**AdaFace confusion matrix:**

```text
[[30  0]
 [ 3 27]]
```

These results demonstrate that the current QuAVF implementation can operate with both MagFace and AdaFace embeddings and produce high verification performance.

The original ArcFace experiments are documented separately in the earlier results section.

The MagFace and AdaFace results are from their respective current experimental configurations. Their test-set sizes and protocols should be considered when interpreting comparisons with the original ArcFace results.

### 6. BACKBONE COMPARISON AND VISUALIZATION

A comparative evaluation was initiated to study QuAVF across ArcFace, MagFace and AdaFace.

The comparison includes:

- Overall accuracy, precision, recall and F1-score.
- False Acceptance Rate (FAR) and False Rejection Rate (FRR).
- True Acceptance Rate (TAR) and True Rejection Rate (TRR).
- ROC-AUC.
- Confusion matrices.
- ROC curves.
- Conventional cosine-similarity verification versus QuAVF.

The main objective is to investigate whether the quality-aware verification mechanism provides consistent performance across different face-recognition backbones.

For a controlled comparison, the same probe/gallery image selection, feature definitions, train/validation/test protocol and evaluation pairs should be used across all three backbones.

---

## CITATION

If you find this repository useful in your research, please consider citing this work.

```bibtex
@misc{reliable_rejection_under_degradation,
  title={Reliable Rejection Under Image Degradation using Quality-Aware Face Verification},
  author={Nandini Jain, Shaurya Sharma},
  year={2026}
}
```

## ACKNOWLEDGMENTS

This project builds upon the following open-source works:

- InsightFace (ArcFace)
- RetinaFace
- PyIQA
- MUSIQ
- PyTorch
- Scikit-learn
- MagFace
- AdaFace

Special thanks to the open-source community for making these tools publicly available.