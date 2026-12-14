"""Generate the MAMG paper diagrams as native draw.io files.

    python figures/diagrams/make_diagrams.py figures/diagrams

Monochrome (black on white), Times New Roman, no titles inside the figures (captions go in the
chapter). Conventions: square boxes = layers/operations, rounded boxes = inputs/outputs,
circles = element-wise operations, dashed frames = modules, parallelograms = data sets,
cylinder = dataset.

Print size: a figure W px wide placed at a text width of T cm prints its F px text at
F * 0.75 * (T / 2.54 * 96) / W points. The script prints that for 16 cm and 12.2 cm (Springer
book text width): about 8.5-9 pt at 16 cm and 6.5-7 pt at 12.2 cm.
"""
import sys
from pathlib import Path
from xml.sax.saxutils import quoteattr

LINE = "strokeColor=#000000;strokeWidth=1.3;"


def styles(fs: int) -> dict:
    font = f"fontFamily=Times New Roman;fontColor=#000000;fontSize={fs};"
    shape = "whiteSpace=wrap;html=1;fillColor=#FFFFFF;" + LINE + font
    return {
        "box": "rounded=0;" + shape,
        "data": "rounded=1;arcSize=18;" + shape,
        "set": "shape=parallelogram;perimeter=parallelogramPerimeter;fixedSize=1;size=14;" + shape,
        "db": "shape=cylinder3;boundedLbl=1;backgroundOutline=1;size=12;" + shape,
        "op": "ellipse;aspect=fixed;" + shape.replace(f"fontSize={fs};", f"fontSize={fs + 6};"),
        "frame": ("rounded=0;whiteSpace=wrap;html=1;fillColor=none;strokeColor=#000000;strokeWidth=1;dashed=1;"
                  "dashPattern=6 4;verticalAlign=top;align=left;spacingLeft=8;spacingTop=2;fontStyle=1;" + font),
        "text": "text;html=1;align=left;verticalAlign=top;whiteSpace=wrap;" + font,
        "edge": ("edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;endSize=7;" + LINE
                 + font.replace(f"fontSize={fs};", f"fontSize={fs - 1};") + "labelBackgroundColor=#FFFFFF;"),
    }


class Diagram:
    def __init__(self, name: str, width: int, height: int, fs: int):
        self.name, self.width, self.height, self.fs, self.cells = name, width, height, fs, []
        self.s = styles(fs)

    def node(self, cid, value, kind, x, y, w, h):
        self.cells.append(f'<mxCell id="{cid}" value={quoteattr(value)} style="{self.s[kind]}" vertex="1" '
                          f'parent="1"><mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')

    def edge(self, cid, src, dst, value="", extra="", dashed=False, lx=None, points=None):
        """lx: label position along the edge (-1 start .. 1 end); points: fixed bend points [(x, y), ...]."""
        style = self.s["edge"] + ("dashed=1;dashPattern=6 4;" if dashed else "") + extra
        pts = ("" if not points else '<Array as="points">'
               + "".join(f'<mxPoint x="{x}" y="{y}"/>' for x, y in points) + "</Array>")
        xattr = "" if lx is None else f' x="{lx}"'
        self.cells.append(f'<mxCell id="{cid}" value={quoteattr(value)} style="{style}" edge="1" parent="1" '
                          f'source="{src}" target="{dst}"><mxGeometry{xattr} relative="1" as="geometry">{pts}'
                          f'</mxGeometry></mxCell>')

    def print_pt(self, text_width_cm: float) -> float:
        return self.fs * 0.75 * (text_width_cm / 2.54 * 96) / self.width

    def model_xml(self) -> str:
        return (f'<mxGraphModel dx="0" dy="0" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" '
                f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{self.width}" pageHeight="{self.height}" '
                f'math="0" shadow="0" background="#FFFFFF"><root><mxCell id="0"/><mxCell id="1" parent="0"/>'
                + "".join(self.cells) + "</root></mxGraphModel>")

    def file_xml(self) -> str:
        return (f'<mxfile host="app.diagrams.net"><diagram id="{self.name}" name="{self.name}">'
                + self.model_xml() + "</diagram></mxfile>")


def R(sup):
    return f"ℝ<sup>{sup}</sup>"


Z = "<i>z</i><sub>img</sub>"


def fig_architecture() -> Diagram:
    """Two-stream layout: image branch left, questionnaire branch right, fusion and classifier centre."""
    d = Diagram("MAMG_architecture", 1020, 975, fs=20)
    L, M, Rx, W = 40, 390, 710, 240
    d.node("fr_img", "Image branch", "frame", 25, 15, 270, 510)
    d.node("fr_meta", "Questionnaire branch", "frame", 695, 15, 270, 385)
    d.node("fr_fus", "Gated cross-attention fusion", "frame", 365, 415, 600, 320)
    d.node("img", "Clinical image<br>224 × 224 × 3", "data", L, 55, W, 75)
    d.node("bb", "EfficientNet-B0<br>(ImageNet-pretrained)<br>7 × 7 × 1280", "box", L, 170, W, 95)
    d.node("conv", f"1 × 1 Conv, flatten<br><i>V</i> ∈ {R('49×256')}", "box", L, 305, W, 80)
    d.node("pool", f"Mean over tokens<br>{Z} ∈ {R('256')}", "box", L, 430, W, 80)
    d.node("qin", "Questionnaire<br>18 categorical,<br>3 numeric fields", "data", Rx, 55, W, 95)
    d.node("enc", "Field encoding<br>missing → index 0;<br>8-d embeddings, flags", "box", Rx, 175, W, 95)
    d.node("mlp", f"MLP (3 layers, GELU)<br><i>q</i> ∈ {R('256')}", "box", Rx, 305, W, 80)
    d.node("attn", f"Multi-head<br>cross-attention<br>(4 heads), <i>a</i> ∈ {R('256')}", "box", M, 455, W, 100)
    d.node("gate", "Gate (linear + sigmoid)<br>inputs <i>q</i> and <i>r</i><br><i>g</i> ∈ (0, 1)", "box",
           Rx, 455, W, 100)
    d.node("mul", "×", "op", 488, 584, 44, 44)
    d.node("add", "+", "op", 488, 672, 44, 44)
    d.node("head", "Dropout (<i>p</i> = 0.2)<br>Linear 256 → 6", "box", M, 770, W, 80)
    d.node("out", "Softmax<br>6 class probabilities", "data", M, 885, W, 75)
    d.node("eq", f"<i>h</i> = {Z} + <i>g</i> · <i>a</i><br>"
                 "<i>g</i> = σ(<i>w</i><sup>T</sup>[<i>q</i> ; <i>r</i>] + <i>b</i>)<br>"
                 "<i>r</i>: fraction of missing fields<br>"
                 "<i>g</i> = 0 ⇒ image-only logits", "text", Rx, 775, 290, 130)
    d.edge("e1", "img", "bb")
    d.edge("e2", "bb", "conv")
    d.edge("e3", "conv", "pool")
    d.edge("e4", "qin", "enc")
    d.edge("e5", "enc", "mlp")
    d.edge("e6", "conv", "attn", "<i>K</i>, <i>V</i>", "exitX=1;exitY=0.5;entryX=0;entryY=0.3;",
           points=[(330, 345), (330, 485)], lx=-0.28)
    d.edge("e7", "mlp", "attn", "<i>Q</i>", "exitX=0;exitY=0.5;entryX=1;entryY=0.7;",
           points=[(670, 345), (670, 525)], lx=0.08)
    d.edge("e8", "mlp", "gate", "<i>q</i>", lx=0.43)
    d.edge("e9", "enc", "gate", "<i>r</i>", "exitX=1;exitY=0.5;entryX=1;entryY=0.5;",
           points=[(992, 222), (992, 505)])
    d.edge("e10", "attn", "mul")
    d.edge("e11", "gate", "mul", "<i>g</i>", "exitX=0.5;exitY=1;entryX=1;entryY=0.5;")
    d.edge("e12", "mul", "add", "<i>g</i> · <i>a</i>")
    d.edge("e13", "pool", "add", Z, "exitX=0.5;exitY=1;entryX=0;entryY=0.5;")
    d.edge("e14", "add", "head", "<i>h</i>", lx=0.4)
    d.edge("e15", "head", "out")
    return d


def fig_baselines() -> Diagram:
    d = Diagram("MAMG_baselines", 1060, 850, fs=20)
    xs = {"in": 40, "enc": 240, "fuse": 550, "head": 820}
    ws = {"in": 150, "enc": 220, "fuse": 220, "head": 220}

    def box(cid, col, y, value, kind="box", h=70):
        d.node(cid, value, kind, xs[col], y, ws[col], h)

    enc_txt = "Image encoder<br>(EfficientNet-B0)"
    head_txt = "Dropout, Linear<br>{} → 6, softmax"
    d.node("fa", "(a) Image-only", "frame", 15, 15, 1040, 125)
    box("a_img", "in", 55, "Clinical image", "data")
    box("a_enc", "enc", 55, enc_txt)
    box("a_head", "head", 55, head_txt.format(256))
    d.edge("a1", "a_img", "a_enc")
    d.edge("a2", "a_enc", "a_head", Z)

    panels = [
        ("b", 160, "(b) Late fusion", "Tabular encoder<br>(embeddings, missing<br>flags, MLP)",
         f"Concatenate<br>[{Z} ; <i>q</i>] ∈ {R('512')}", head_txt.format(512), Z, "<i>q</i>"),
        ("c", 380, "(c) Imputation", "Mean / mode<br>imputation, MLP<br>(no missing flags)",
         f"Concatenate<br>[{Z} ; <i>q</i>] ∈ {R('512')}", head_txt.format(512), Z, "<i>q</i>"),
        ("d", 600, "(d) MAMG (Fig. 2)", "Tabular encoder<br>(embeddings, missing<br>flags, MLP)",
         f"Gated<br>cross-attention<br>{Z} + <i>g</i> · Attn(<i>q</i>, <i>V</i>)", head_txt.format(256),
         f"<i>V</i>, {Z}", "<i>q</i>, <i>r</i>"),
    ]
    for p, y0, title, tab, fuse, head, lab_img, lab_q in panels:
        d.node(f"f{p}", title, "frame", 15, y0, 1040, 205)
        box(f"{p}_img", "in", y0 + 40, "Clinical image", "data", 65)
        box(f"{p}_enc", "enc", y0 + 40, enc_txt, "box", 65)
        box(f"{p}_q", "in", y0 + 115, "Questionnaire<br>(incomplete)", "data", 80)
        box(f"{p}_tab", "enc", y0 + 115, tab, "box", 80)
        box(f"{p}_fuse", "fuse", y0 + 40, fuse, "box", 155)
        box(f"{p}_head", "head", y0 + 82, head)
        d.edge(f"{p}1", f"{p}_img", f"{p}_enc")
        d.edge(f"{p}2", f"{p}_q", f"{p}_tab")
        # straight inputs: enc centre y0+72.5 -> (72.5-40)/155; tab centre y0+155 -> (155-40)/155
        d.edge(f"{p}3", f"{p}_enc", f"{p}_fuse", lab_img, "exitX=1;exitY=0.5;entryX=0;entryY=0.2097;")
        d.edge(f"{p}4", f"{p}_tab", f"{p}_fuse", lab_q, "exitX=1;exitY=0.5;entryX=0;entryY=0.7419;")
        d.edge(f"{p}5", f"{p}_fuse", f"{p}_head")
    d.node("note", "The image encoder (EfficientNet-B0 and a 1 × 1 convolution to 256 channels) is identical "
                   "in all four models.", "text", 15, 812, 1040, 30)
    return d


def fig_methodology() -> Diagram:
    d = Diagram("MAMG_methodology", 1000, 1010, fs=19)
    col = {"tr": 30, "va": 360, "te": 690}
    w = 280
    d.node("data", "PAD-UFES-20<br>2,298 images, 1,373 patients,<br>6 diagnostic classes", "db",
           col["va"], 15, w, 110)
    d.node("split", "Patient-level split<br>(grouped by patient and lesion;<br>no overlap between splits)", "box",
           col["va"], 170, w, 90)
    d.node("s_tr", "Training set<br>1,589 images, 960 patients", "set", col["tr"], 305, w, 65)
    d.node("s_va", "Validation set<br>364 images, 214 patients", "set", col["va"], 305, w, 65)
    d.node("s_te", "Test set<br>345 images, 199 patients", "set", col["te"], 305, w, 65)
    d.node("prep", "Preprocessing fitted on the training set only (statistics, vocabularies), applied to every split;"
                   "<br>unrecorded answers → index 0; images resized to 224 × 224",
           "box", col["tr"], 420, 940, 75)
    d.node("train", "Training<br>4 models × 3 seeds;<br>ablation: 2 models × 3 seeds;<br>focal loss, oversampling,"
                    "<br>modality dropout", "box", col["tr"], 545, w, 140)
    d.node("sel", "Model selection<br>early stopping on<br>validation macro-F1", "box", col["va"], 565, w, 100)
    d.node("test", "One-time test evaluation<br>18 pre-registered<br>checkpoints, analyses fixed<br>"
                   "before test access", "box", col["te"], 555, w, 120)
    d.node("valan", "Validation analysis<br>masking 0–50% of answers,<br>paired bootstrap, gate,<br>"
                    "Grad-CAM++ faithfulness", "box", col["va"], 735, w, 125)
    d.node("res", "Reported results<br>(validation and test)", "data", col["va"], 915, w, 80)
    # bar spans x 30..970: column centres 170, 500, 830
    d.edge("e1", "data", "split")
    d.edge("e2", "split", "s_tr", "", "exitX=0.5;exitY=1;entryX=0.5;entryY=0;")
    d.edge("e3", "split", "s_va")
    d.edge("e4", "split", "s_te", "", "exitX=0.5;exitY=1;entryX=0.5;entryY=0;")
    d.edge("e5", "s_tr", "prep", "", "entryX=0.1489;entryY=0;")
    d.edge("e6", "s_va", "prep", "", "entryX=0.5;entryY=0;")
    d.edge("e7", "s_te", "prep", "", "entryX=0.8511;entryY=0;")
    d.edge("e8", "prep", "train", "", "exitX=0.1489;exitY=1;")
    d.edge("e9", "prep", "sel", "", "exitX=0.5;exitY=1;")
    d.edge("e10", "prep", "test", "", "exitX=0.8511;exitY=1;")
    d.edge("e11", "train", "sel")
    d.edge("e12", "sel", "test")
    d.edge("e13", "sel", "valan")
    d.edge("e14", "valan", "res")
    d.edge("e15", "test", "res", "", "exitX=0.5;exitY=1;entryX=1;entryY=0.5;")
    return d


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    for d in (fig_architecture(), fig_baselines(), fig_methodology()):
        (out / f"{d.name}.drawio").write_text(d.file_xml(), encoding="utf-8")
        print(f"wrote {out / (d.name + '.drawio')}: text prints at {d.print_pt(16):.1f} pt at 16 cm, "
              f"{d.print_pt(12.2):.1f} pt at 12.2 cm")
