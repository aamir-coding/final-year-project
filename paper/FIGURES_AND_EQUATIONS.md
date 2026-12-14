# Figures, tables and equations: where each goes and how

Companion to `WRITING_BRIEF.md`. Section numbers follow the brief. Every equation below was
checked against the code (`src/mamg/models.py`, `masking.py`, `data.py`, `train.py`,
`xai_eval.py`, `compare.py`); the file names say where each figure and number comes from.

---

## A. Figure and table plan

### Core figures (in this order; number them by first mention in the text)

| No. | Section | File (paper) | Width | Caption must state |
|---|---|---|---|---|
| Fig. 1 | §3.6 Gated cross-attention fusion | `figures/diagrams/MAMG_architecture.pdf` (Word: `.svg`) | 0.75–0.85 × text width (it is portrait) | the two branches; that *g* scales the attention output and *g* = 0 gives the image-only logits; symbols match Eq. 1–9 |
| Fig. 2 | §5.2 Degradation under missing answers | `figures/fig_masking_test.pdf` | full text width | **test** split; macro-F1 vs share of each patient's *recorded* answers hidden; left all patients, right complete questionnaires; line = mean of 3 training seeds, band = ±1 SD across seeds; 5 random masks per rate |
| Fig. 3 | §5.3 Paired comparisons | `figures/fig_drop_reduction_test.pdf` | full text width | **test** split; each row is one MAMG run vs the baseline trained with the same seed, on the same images and masks; point = drop reduction (Eq. 15), bar = 95% patient-clustered bootstrap CI (1,000 resamples); filled orange = CI above 0, filled grey = CI below 0 |
| Fig. 4 | §5.4 Gate and the missingness shortcut | `figures/fig_gate_test.pdf` | full text width | **test** split; mean gate value vs share hidden; solid = trained on all rows, dashed = trained on complete questionnaires only; band = ±1 SD across 3 seeds |
| Fig. 5 | §5.5 Explainability (qualitative) | `figures/fig_gradcam_examples.pdf` | 0.75–0.8 × text width (tall) | **validation** images, one per class, chosen by a fixed seed; Grad-CAM++ for the predicted class; MAMG and late fusion, 0% and 50% of answers hidden; "pred" = predicted class, *g* = gate value; includes misclassified examples |
| Fig. 6 | §5.5 Explainability (quantitative) | `figures/fig_xai_faithfulness.pdf` | full text width | **validation** split, 100 fixed images; left deletion AUC (lower = better), right insertion AUC (higher = better); points = mean over 3 seeds, error bars = ±1 SD; dotted = random pixel order |

### Optional figures (use only if the page limit allows)

| Where | File | Note |
|---|---|---|
| Start of §3 (overview) | `figures/diagrams/MAMG_methodology.pdf` | If used, it becomes Fig. 1 and every number above shifts by one. Then open `MAMG_baselines.drawio` and change "(d) MAMG (Fig. 1)" to the architecture's new number. |
| §3.7 Baselines | `figures/diagrams/MAMG_baselines.pdf` | Panels (a)–(d); good when reviewers may ask how the baselines differ. |
| Appendix or supplement | `figures/fig_masking_val.pdf`, `fig_drop_reduction_val.pdf`, `fig_gate_val.pdf` | Validation versions; show that the test pattern matches validation. Never mix them into the main results. |

### Tables

| No. | Section | Source | Content |
|---|---|---|---|
| Table 1 | §3.1 Dataset | brief §3.1, `results/missingness_profile.csv`, `results/missingness_by_class.csv` | classes, images, malignant/benign, share with a blank questionnaire |
| Table 2 | §3.2 Split | `splits/split_summary_seed42.csv` | images, patients, lesions and class counts per split |
| Table 3 | §5.1 Overall performance | `results/paper/results_test.csv`, `per_class_test.csv` | test, 0% hidden: macro-F1, balanced accuracy, malignant sensitivity, per-class recall; mean ± SD over 3 seeds |
| Table 4 | §5.2 Degradation | `results/paper/drop_test.csv` | drop 0→50% per model and subset (Eq. 14) |
| Table 5 | §5.5 Faithfulness | `results/paper/xai_gain.csv` | insertion and deletion gains (Eq. 17), share of images with a positive gain |
| Table 6 | §5.6 Cost | `results/efficiency.csv` | parameters, GMACs, CPU latency |

### How to insert them

**General rules (all publishers):**
1. Mention every figure and table in the text **before** it appears ("Fig. 2 shows…").
2. Place it at the top or bottom of the page after its first mention, never in the middle of a paragraph.
3. Figure captions go **below** figures; table captions go **above** tables.
4. A caption starts with a one-line title, then says what is plotted, on which split, how many seeds, and what bands or bars mean. The reader must understand the figure without the text.
5. Resize proportionally only; never stretch. Keep one width per kind (all two-panel plots full width).
6. Do not put a title inside the figure; the caption is the title.

**Word (most book templates):**
- Diagrams: Insert > Pictures > `figures/diagrams/*.svg` (stays vector and sharp).
- Plots: insert the 300-dpi PNG (`figures/*.png`). Word cannot place PDFs as images.
- Set *Layout Options > In Line with Text*, centre the paragraph, then add the caption with References > Insert Caption so numbers update automatically; cross-reference them with References > Cross-reference.

**LaTeX (if the template is LaTeX):**
```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=0.8\textwidth]{figures/diagrams/MAMG_architecture.pdf}
  \caption{...}
  \label{fig:architecture}
\end{figure}
```

**Colour:** the diagrams are black and white. The result plots (Figs. 2–4, 6) use colour, with the models distinguished by colour; Fig. 4 also uses solid vs dashed lines. Check whether the book prints in colour. If it prints in greyscale, ask for greyscale versions with distinct markers and line styles.

**Print size:** at a 16 cm text width the plots print at about 7.7 pt and the diagrams at 8.6–9 pt. At a narrower 12.2 cm width the diagrams drop to 6.5–7 pt; re-check once the template is known.

---

## B. Equations

**Writing in Word: do not paste the LaTeX below.** Word's LaTeX converter handles only part of
it, and pasted text stays raw. Use **`paper/MAMG_equations.docx`** instead: all 19 equations
are already native Word equations, display-style and numbered. Each one is a one-row borderless
table (empty | equation | number), the usual way to number equations in Word. Select the row,
copy it, and paste it into the chapter on its own line, directly after the sentence that
introduces it, never inside a sentence. Regenerate it with `python paper/make_equations_docx.py`.

**Writing in LaTeX:** the code blocks below work as they are. Numbers in brackets are suggested
equation numbers; renumber if you leave some out.

**Notation must match Fig. 1:** the global image vector is *z*<sub>img</sub> (not v̄), the
tokens are *v*<sub>1</sub> … *v*<sub>49</sub> (rows of *V*), the questionnaire embedding is *q*,
the missing-field ratio is *r*, the gate is *g*, the fused vector is *h*.

### Core (Methodology §3.4–3.6): put these in the chapter

Image branch (§3.4): visual tokens and the global image vector.
```latex
V = \mathrm{flatten}\left( W_{1\times 1} * \mathrm{EffNet}(x) \right) \in \mathbb{R}^{N \times d}, \quad N = 49,\; d = 256 \qquad (1)
```
```latex
z_{\mathrm{img}} = \frac{1}{N} \sum_{i=1}^{N} v_i \in \mathbb{R}^{d} \qquad (2)
```

Questionnaire branch (§3.3, §3.5): encoded answers, the MLP, and the missing-field ratio.
```latex
t = \left[ E_1(c_1); \dots; E_{18}(c_{18});\; u;\; m \right] \in \mathbb{R}^{150}, \quad c_j = 0 \ \text{if field } j \text{ is not recorded} \qquad (3)
```
```latex
q = W_3\, \phi\!\left( W_2\, \phi\!\left( W_1 t + b_1 \right) + b_2 \right) + b_3 \in \mathbb{R}^{d}, \quad \phi = \mathrm{GELU} \qquad (4)
```
```latex
r = \frac{1}{F} \sum_{f=1}^{F} \left( 1 - o_f \right), \quad F = 21 \qquad (5)
```

Gated cross-attention fusion (§3.6): the core of the method.
```latex
\mathrm{head}_k = \mathrm{softmax}\!\left( \frac{(q W_k^{Q})(V W_k^{K})^{T}}{\sqrt{d_h}} \right) V W_k^{V}, \quad k = 1,\dots,4,\; d_h = 64 \qquad (6)
```
```latex
a = \left[ \mathrm{head}_1; \dots; \mathrm{head}_4 \right] W^{O} \in \mathbb{R}^{d} \qquad (7)
```
```latex
g = \sigma\!\left( w^{T} [\, q; r \,] + b \right) \in (0, 1) \qquad (8)
```
```latex
h = z_{\mathrm{img}} + g \cdot a \qquad (9)
```
```latex
\hat{p} = \mathrm{softmax}\!\left( W_c\, \mathrm{Dropout}(h) + b_c \right), \quad W_c \in \mathbb{R}^{6 \times d} \qquad (10)
```
State in the text after Eq. 10: with *g* = 0, Eq. 9 gives *h* = *z*<sub>img</sub>, so the logits are exactly those of the image path, *W*<sub>c</sub>*z*<sub>img</sub> + *b*<sub>c</sub> (verified by a unit test to within 10⁻⁶).

### Baselines (§3.7): one equation is enough
```latex
\hat{p} = \mathrm{softmax}\!\left( W_c'\, \mathrm{Dropout}\!\left( [\, z_{\mathrm{img}}; q \,] \right) + b_c' \right), \quad W_c' \in \mathbb{R}^{6 \times 2d} \qquad (11)
```
In the text: the imputation baseline uses Eq. 11 with *t* built without the flags *m*, and with each unrecorded categorical answer replaced by its training-set mode and each unrecorded number by its training-set mean.

### Training (§3.8): optional but common
```latex
\mathcal{L} = \frac{\sum_{i=1}^{B} w_{y_i} \left( 1 - \hat{p}_{i, y_i} \right)^{\gamma} \left( -\log \hat{p}_{i, y_i} \right)}{\sum_{i=1}^{B} w_{y_i}}, \quad \gamma = 2 \qquad (12)
```
In the text: *w*<sub>k</sub> is proportional to 1/*n*<sub>k</sub> (*n*<sub>k</sub> = training images of class *k* after oversampling), scaled so the six weights average 1.

### Evaluation (§4.1–4.2): optional, but Eq. 13–15 make the protocol unambiguous
```latex
k_i(\rho) = \left\lfloor \rho\, n_i^{\mathrm{obs}} + \tfrac{1}{2} \right\rfloor, \quad \rho \in \{0, 0.1, 0.3, 0.5\} \qquad (13)
```
```latex
\Delta_A(\rho) = F1_A(0) - F1_A(\rho) \qquad (14)
```
```latex
D_{A,B}(\rho) = \Delta_B(\rho) - \Delta_A(\rho) \qquad (15)
```
In the text: Eq. 13 is the number of a patient's *n*<sub>i</sub><sup>obs</sup> recorded answers hidden at rate ρ; Eq. 14 is model A's drop in macro-F1; Eq. 15 is the drop reduction, positive when model A (MAMG) loses less than baseline B on the same images.

Macro-F1 and malignant sensitivity (include only if the book expects metric definitions):
```latex
\mathrm{Macro\text{-}F1} = \frac{1}{K} \sum_{k=1}^{K} \frac{2 P_k R_k}{P_k + R_k}, \quad K = 6
```
```latex
\mathrm{Sens}_{\mathrm{mal}} = \frac{\left| \{\, i : y_i \in \mathcal{M},\ \hat{y}_i \in \mathcal{M} \,\} \right|}{\left| \{\, i : y_i \in \mathcal{M} \,\} \right|}, \quad \mathcal{M} = \{\mathrm{BCC}, \mathrm{MEL}, \mathrm{SCC}\}
```

### Explainability (§3.9): optional
```latex
\mathrm{AUC} = \int_{0}^{1} p_c\!\left( x^{(\tau)} \right) d\tau \approx \sum_{s=1}^{S} \frac{p_c\!\left( x^{(s-1)} \right) + p_c\!\left( x^{(s)} \right)}{2S}, \quad S = 20 \qquad (16)
```
```latex
G_{\mathrm{ins}} = \mathrm{AUC}_{\mathrm{ins}}^{\mathrm{sal}} - \mathrm{AUC}_{\mathrm{ins}}^{\mathrm{rand}}, \qquad G_{\mathrm{del}} = \mathrm{AUC}_{\mathrm{del}}^{\mathrm{rand}} - \mathrm{AUC}_{\mathrm{del}}^{\mathrm{sal}} \qquad (17)
```
In the text: *x*<sup>(s)</sup> is the image after *s* of *S* steps, with pixels deleted (replaced by the channel mean) or inserted (revealed on a blurred copy) in order of saliency; *p*<sub>c</sub> is the probability of the predicted class. A positive gain means the map beats a random pixel order.

### Notation table (put it near Eq. 1, or as a short table)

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
| *g* | gate value per patient; *h* = fused vector |
| *W*, *b* | learned weights and biases (attention biases omitted) |
| ρ | share of a patient's recorded answers hidden at inference |
