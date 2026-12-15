# MAMG figures and equations

[Model implementation](../src/mamg/models.py) · [Masking](../src/mamg/masking.py) · [Paired comparisons](../src/mamg/compare.py) · [Native Word equations](MAMG_equations.docx)

## Figure guide

| Figure | Interpretation |
|---|---|
| [Architecture](../figures/diagrams/MAMG_architecture.png) | The questionnaire embedding queries the image tokens. The gate scales the attention update. An empty form still permits a nonzero gate. |
| [Baselines](../figures/diagrams/MAMG_baselines.png) | The four models train separate encoders of the same architecture. |
| [Test masking curves](../figures/fig_masking_test.png) | All images and initially near-complete images (at most two fields missing). The bands span one sample standard deviation over three training seeds. Zero additional masking uses the original records. Other rates use five masks per image. |
| [Paired drop reductions](../figures/fig_drop_reduction_test.png) | Positive differences favour MAMG. Bars show 95% patient-clustered bootstrap intervals for each seed. |
| [Gate curves](../figures/fig_gate_test.png) | Compare training on all rows with training on near-complete rows. The later [no-ratio variant](../figures/fig_gate_val.png) has validation results only. |
| [Validation heatmaps](../figures/fig_gradcam_examples.png) | Grad-CAM++ targets the predicted class, which can change under masking. |
| [Faithfulness](../figures/fig_xai_faithfulness.png) | Insertion and deletion on 100 validation images, with random ordering for comparison. |

See [the results index](../results/README.md) for the underlying tables. The Word file uses the same equation numbering. Its generator requires Python, python-docx, lxml and the Office MathML conversion stylesheet.

### Visual tokens and global image vector
```math
V = \mathrm{flatten}\left( W_{1\times 1} * \mathrm{EffNet}(x) \right) \in \mathbb{R}^{N \times d}, \quad N = 49,\; d = 256 \qquad (1)
```
```math
z_{\mathrm{img}} = \frac{1}{N} \sum_{i=1}^{N} v_i \in \mathbb{R}^{d} \qquad (2)
```

### Encoded answers, questionnaire embedding and missing-field ratio
```math
t = \left[ E_1(c_1); \dots; E_{18}(c_{18});\; u;\; m \right] \in \mathbb{R}^{150}, \quad c_j = 0 \ \text{if field } j \text{ is not recorded} \qquad (3)
```
```math
q = W_3\, \phi\!\left( W_2\, \phi\!\left( W_1 t + b_1 \right) + b_2 \right) + b_3 \in \mathbb{R}^{d}, \quad \phi = \mathrm{GELU} \qquad (4)
```
```math
r = \frac{1}{F} \sum_{f=1}^{F} \left( 1 - o_f \right), \quad F = 21 \qquad (5)
```

### Gated cross-attention fusion
```math
\mathrm{head}_k = \mathrm{softmax}\!\left( \frac{(q W_k^{Q})(V W_k^{K})^{T}}{\sqrt{d_h}} \right) V W_k^{V}, \quad k = 1,\dots,4,\; d_h = 64 \qquad (6)
```
```math
a = \left[ \mathrm{head}_1; \dots; \mathrm{head}_4 \right] W^{O} \in \mathbb{R}^{d} \qquad (7)
```
```math
g = \sigma\!\left( w^{T} [\, q; r \,] + b \right) \in (0, 1) \qquad (8)
```
```math
h = z_{\mathrm{img}} + g \cdot a \qquad (9)
```
```math
\hat{p} = \mathrm{softmax}\!\left( W_c\, \mathrm{Dropout}(h) + b_c \right), \quad W_c \in \mathbb{R}^{6 \times d} \qquad (10)
```
When the gate is explicitly forced to zero at evaluation, Eq. 9 gives *h* = *z*<sub>img</sub>, so the logits are exactly those of the image path, *W*<sub>c</sub>*z*<sub>img</sub> + *b*<sub>c</sub> (verified by a unit test to within 10⁻⁶).

### Baselines
```math
\hat{p} = \mathrm{softmax}\!\left( W_c'\, \mathrm{Dropout}\!\left( [\, z_{\mathrm{img}}; q \,] \right) + b_c' \right), \quad W_c' \in \mathbb{R}^{6 \times 2d} \qquad (11)
```
The imputation baseline uses Eq. 11 with *t* built without the flags *m*, and with each unrecorded categorical answer replaced by its training-set mode and each unrecorded number by its training-set mean.

### Training
```math
\mathcal{L} = \frac{\sum_{i=1}^{B} w_{y_i} \left( 1 - \hat{p}_{i, y_i} \right)^{\gamma} \left( -\log \hat{p}_{i, y_i} \right)}{\sum_{i=1}^{B} w_{y_i}}, \quad \gamma = 2 \qquad (12)
```
*w*<sub>k</sub> is proportional to 1/*n*<sub>k</sub> (*n*<sub>k</sub> = training images of class *k* after oversampling), scaled so the six weights average 1.

### Evaluation
```math
k_i(\rho) = \left\lfloor \rho\, n_i^{\mathrm{obs}} + \tfrac{1}{2} \right\rfloor, \quad \rho \in \{0, 0.1, 0.3, 0.5\} \qquad (13)
```
```math
\Delta_A(\rho) = F1_A(0) - F1_A(\rho) \qquad (14)
```
```math
D_{A,B}(\rho) = \Delta_B(\rho) - \Delta_A(\rho) \qquad (15)
```
Equation 13 rounds the number of observed fields to hide for each image. Equation 14 measures the drop in macro-F1 from the unmasked condition. In Equation 15 a positive value means model A loses less than model B.

### Explainability
```math
\mathrm{AUC} = \int_{0}^{1} p_c\!\left( x^{(\tau)} \right) d\tau \approx \sum_{s=1}^{S} \frac{p_c\!\left( x^{(s-1)} \right) + p_c\!\left( x^{(s)} \right)}{2S}, \quad S = 20 \qquad (16)
```
```math
G_{\mathrm{ins}} = \mathrm{AUC}_{\mathrm{ins}}^{\mathrm{sal}} - \mathrm{AUC}_{\mathrm{ins}}^{\mathrm{rand}}, \qquad G_{\mathrm{del}} = \mathrm{AUC}_{\mathrm{del}}^{\mathrm{rand}} - \mathrm{AUC}_{\mathrm{del}}^{\mathrm{sal}} \qquad (17)
```
*x*<sup>(s)</sup> is the image after *s* of *S* steps, with pixels deleted (replaced by the channel mean) or inserted (revealed on a blurred copy) in order of saliency; *p*<sub>c</sub> is the predicted class score. A positive gain means the map beats a random pixel order.

### Macro-F1 and malignant sensitivity
```math
\mathrm{Macro\text{-}F1} = \frac{1}{K} \sum_{k=1}^{K} \frac{2 P_k R_k}{P_k + R_k}, \quad K = 6 \qquad (18)
```
```math
\mathrm{Sens}_{\mathrm{mal}} = \frac{\left| \{\, i : y_i \in \mathcal{M},\ \hat{y}_i \in \mathcal{M} \,\} \right|}{\left| \{\, i : y_i \in \mathcal{M} \,\} \right|}, \quad \mathcal{M} = \{\mathrm{BCC}, \mathrm{MEL}, \mathrm{SCC}\} \qquad (19)
```

### Notation

| Symbol | Meaning |
|---|---|
| *x* | input image, 224 × 224 × 3 |
| *V*, *v*<sub>i</sub> | 49 visual tokens of dimension *d* = 256 (1 × 1 conv on the 7 × 7 × 1280 EfficientNet-B0 map) |
| *z*<sub>img</sub> | global image vector (mean of the tokens) |
| *c*<sub>j</sub>, *E*<sub>j</sub> | index of categorical answer *j* (0 = not recorded) and its 8-dimensional embedding table |
| *u*, *m* | 3 standardised numeric answers (0 when missing) and their 3 missing flags |
| *t*, *q* | questionnaire input vector (150 values) and its 256-dimensional embedding |
| *o*<sub>f</sub>, *r* | 1 if field *f* is recorded; fraction of the 21 fields that are missing |
| *a* | output of 4-head cross-attention, query *q*, keys and values *V* |
| *g* | gate value per input, *h* = fused vector |
| *W*, *b* | learned weights and biases (attention biases omitted) |
| ρ | share of observed fields per image hidden at inference |
