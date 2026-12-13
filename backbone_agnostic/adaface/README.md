# AdaFace Backbone for QuAVF

This directory contains the AdaFace-based implementation of **QuAVF (Quality-Aware Adaptive Face Verification)**.

The objective of this implementation is to evaluate whether QuAVF can operate with different face-recognition backbones, rather than depending on a particular embedding architecture.

AdaFace is used as the face-embedding extractor, while QuAVF uses the resulting embeddings and image-quality information to make adaptive genuine/impostor verification decisions.

## 1. Overview

The pipeline consists of five stages:

1. **Face alignment and preprocessing:** Prepare aligned face images for AdaFace inference.
2. **Embedding extraction:** Extract 512-dimensional face embeddings using the pretrained AdaFace model.
3. **Feature generation:** Calculate image quality, best cosine similarity, and similarity margin.
4. **QuAVF classifier training:** Train a separate Multi-Layer Perceptron (MLP) using the generated features.
5. **Evaluation and visualization:** Evaluate verification performance and generate experimental figures.

The current implementation uses three QuAVF input features:

\[
X = [q(x), s^{(1)}, m]
\]

where:

- \(q(x)\): MUSIQ image-quality score.
- \(s^{(1)}\): Best cosine similarity between the probe and gallery identities.
- \(m\): Similarity margin, representing the separation between the best and competing gallery matches.

The classifier predicts whether a probe should be accepted as a genuine match or rejected as an impostor.

## 2. Directory Structure

```text
adaface/
│
├── train/
│   ├── gallery/
│   └── probe/
│
├── test/
│   ├── gallery/
│   └── probe/
│
├── unknown/
│   └── clean_images/
│
├── weights/
│   └── adaface_r100_ms1mv2.ckpt
│
├── third_party/
│   └── adaface/
│
├── src/
│   ├── common.py
│   ├── extract_embeddings.ipynb
│   ├── generate_features.ipynb
│   ├── train_mlp.ipynb
│   ├── evaluate.ipynb
│   └── make_figures.ipynb
│
└── outputs/
    ├── aligned/
    ├── embeddings/
    ├── features/
    ├── models/
    ├── logs/
    └── results/
        └── figures/
```

**Note:** Dataset images, pretrained weights, external repositories, and generated outputs are maintained locally and are not necessarily committed to GitHub.

## 3. AdaFace Backbone

This implementation uses the pretrained AdaFace R100 model trained on MS1MV2.

- Backbone: IR-101 / R100
- Embedding dimension: 512
- Pretrained checkpoint: `adaface_r100_ms1mv2.ckpt`
- Official implementation: [mk-minchul/AdaFace](https://github.com/mk-minchul/AdaFace)

AdaFace introduces quality-adaptive margins during face-recognition training. Unlike conventional fixed-margin approaches, it uses feature norms as a proxy for image quality to adapt the margin applied to training samples.

In this project, AdaFace is used as a pretrained feature extractor. QuAVF is trained separately on the resulting verification features.

### Input preprocessing

The official AdaFace inference implementation uses:

- Aligned face images.
- Image dimensions of 112 × 112 × 3.
- BGR channel ordering.
- Pixel normalization using mean = 0.5 and standard deviation = 0.5.

The implementation follows the preprocessing convention of the official AdaFace repository.

## 4. Pipeline Details

### Stage 1: Embedding Extraction

Notebook: `extract_embeddings.ipynb`

This notebook extracts face embeddings from the aligned gallery and probe images.

For each image:

1. Load the aligned face image.
2. Apply AdaFace-compatible preprocessing.
3. Pass the image through the pretrained AdaFace model.
4. Extract the 512-dimensional embedding.
5. Store the embedding and its associated metadata.

The embedding metadata records information such as:

- Dataset split.
- Gallery/probe role.
- Identity.
- Image path.
- Embedding row index.

The extracted embeddings are saved for subsequent feature generation.

### Stage 2: Feature Generation

Notebook: `generate_features.ipynb`

This notebook constructs the QuAVF feature dataset.

**Image-quality feature**

MUSIQ is used as the no-reference image-quality estimator.

\[
q(x) = \operatorname{MUSIQ}(x)
\]

**Best similarity**

For each probe embedding, cosine similarity is computed against gallery embeddings.

For each gallery identity, the maximum similarity among its available gallery templates is retained.

The best matching gallery identity is then identified.

**Similarity margin**

For a genuine probe:

\[
m_{\text{genuine}} =
s_{\text{genuine}} -
s_{\text{best impostor}}
\]

For a hard-negative impostor sample:

\[
m_{\text{impostor}} =
s_{\text{best wrong identity}} -
s_{\text{second-best wrong identity}}
\]

The resulting feature rows contain:

| Feature | Description |
|---|---|
| quality_score | MUSIQ image-quality score |
| best_similarity | Similarity associated with the selected gallery match |
| margin | Separation between competing similarity scores |
| label | 1 for genuine, 0 for impostor |

The generated datasets are:

- `adaface_train_features.csv`
- `adaface_test_features.csv`

### Stage 3: QuAVF MLP Training

Notebook: `train_mlp.ipynb`

A separate MLP is trained using AdaFace-derived features.

The architecture is:

```text
Input: 3 features
       |
Linear(3, 32)
       |
ReLU
       |
Linear(32, 16)
       |
ReLU
       |
Linear(16, 8)
       |
ReLU
       |
Linear(8, 2)
       |
Genuine / Impostor
```

Training configuration:

| Parameter | Value |
|---|---|
| Input features | 3 |
| Hidden layers | 32, 16, 8 |
| Output classes | 2 |
| Optimizer | AdamW |
| Learning rate | 0.0005 |
| Weight decay | 0.0001 |
| Maximum epochs | 300 |
| Batch size | 64 |
| Train/validation split | 80:20 |
| Split strategy | Stratified |
| Feature scaling | StandardScaler |
| Loss function | CrossEntropyLoss |

The scaler is fitted only on the training portion of the data. Validation data is transformed using the same scaler.

The best model is selected using validation accuracy.

The model and scaler are saved separately.

### Stage 4: Evaluation

Notebook: `evaluate.ipynb`

The saved AdaFace QuAVF model is evaluated on the test feature dataset.

The evaluation includes:

- Accuracy
- Precision
- Recall
- F1-score
- True Acceptance Rate (TAR)
- False Rejection Rate (FRR)
- True Rejection Rate (TRR)
- False Acceptance Rate (FAR)
- ROC-AUC
- TAR at fixed FAR operating points

The decision threshold is selected using validation data and then applied to the test data.

The test set is not used for threshold selection.

### Stage 5: Visualization

Notebook: `make_figures.ipynb`

The following visualizations are generated:

1. Training and validation loss.
2. Training and validation accuracy.
3. Confusion matrix.
4. ROC curve.
5. Genuine versus impostor probability distribution.
6. Quality-score distribution.
7. Best-similarity distribution.
8. Similarity-margin distribution.
9. Test performance metrics.
10. TAR at fixed FAR.

These visualizations are used to understand the classifier's behaviour and evaluate its performance.

## 5. Experimental Results

The current AdaFace QuAVF test evaluation produced the following results:

| Metric | Result |
|---|---:|
| Test samples | 60 |
| Accuracy | 95.00% |
| Precision | 100.00% |
| Recall / TAR | 90.00% |
| F1-score | 94.74% |
| FAR | 0.00% |
| FRR | 10.00% |
| TRR | 100.00% |
| ROC-AUC | 0.967778 |

Confusion matrix:

```text
[[30  0]
 [ 3 27]]
```

The results indicate that the current AdaFace-based QuAVF classifier correctly rejects the impostor samples in this test set, while accepting 27 of the 30 genuine samples.

These are results from the current experimental configuration and should be interpreted in the context of its test-set size and evaluation protocol.

## 6. Running the Pipeline

Run the notebooks in the following order:

```text
1. extract_embeddings.ipynb
2. generate_features.ipynb
3. train_mlp.ipynb
4. evaluate.ipynb
5. make_figures.ipynb
```

From the project root:

```bash
cd backbone_agnostic/adaface/src
```

Launch Jupyter:

```bash
jupyter notebook
```

Execute each notebook sequentially.

Ensure that the pretrained checkpoint, datasets, official AdaFace repository, and aligned images are available at the paths configured in `common.py`.

## 7. Dependencies

The implementation uses:

- Python
- PyTorch
- NumPy
- Pandas
- OpenCV
- scikit-learn
- Matplotlib
- MUSIQ through pyiqa
- Jupyter Notebook

Install the required packages in your Python environment as needed.

The official AdaFace repository also provides its own dependency and inference instructions.

## 8. Backbone-Agnostic Evaluation

AdaFace is one of the three face-recognition backbones evaluated in the broader QuAVF project.

The other backbones are:

- ArcFace
- MagFace

For each backbone, embeddings are extracted independently, and a separate QuAVF feature dataset, scaler, and MLP are used.

The objective is to investigate whether QuAVF can operate across different face-recognition embedding architectures while using a common quality-aware verification strategy.

The comparison considers conventional cosine-similarity verification and QuAVF-enhanced verification.

For a controlled backbone comparison, all backbones should use the same probe/gallery identities, image selection, feature definitions, train/validation/test protocol, and evaluation metrics.

## 9. References

**AdaFace**

Minchul Kim, Anil K. Jain, and Xiaoming Liu.

"AdaFace: Quality Adaptive Margin for Face Recognition."

Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022.

- [Official GitHub Repository](https://github.com/mk-minchul/AdaFace)
- [Research Paper](https://arxiv.org/abs/2204.00964)

**QuAVF**

Quality-Aware Adaptive Face Verification.

See the main project repository for the QuAVF methodology and experimental details.

---

**Note:** This implementation is intended for research experimentation. Refer to the official AdaFace repository and its license before redistributing pretrained weights or using the model commercially.