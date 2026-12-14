"""Build paper/MAMG_equations.docx: every chapter equation as a native, numbered Word equation.

    python paper/make_equations_docx.py

Equations are written as MathML (exactly, no LaTeX parsing) and converted to Word's OMML with
Microsoft Office's own stylesheet MML2OMML.XSL. Same content as paper/FIGURES_AND_EQUATIONS.md.
"""
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT
from docx.enum.text import WD_PARAGRAPH_ALIGNMENT
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from lxml import etree

XSL = Path(r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL")
OUT = Path(__file__).with_name("MAMG_equations.docx")
MML = "http://www.w3.org/1998/Math/MathML"


# ---------------------------------------------------------------- tiny MathML builder
def mi(x, upright=False):
    return f'<mi mathvariant="normal">{x}</mi>' if upright else f"<mi>{x}</mi>"


def fn(name):            # upright multi-letter name: softmax, GELU, AUC, ...
    return mi(name, upright=True)


def mo(x):
    return f"<mo>{x}</mo>"


def mn(x):
    return f"<mn>{x}</mn>"


def row(*parts):
    return "<mrow>" + "".join(parts) + "</mrow>"


def sub(b, s):
    return f"<msub>{b}{s}</msub>"


def sup(b, s):
    return f"<msup>{b}{s}</msup>"


def subsup(b, s, p):
    return f"<msubsup>{b}{s}{p}</msubsup>"


def frac(n, d):
    return f"<mfrac>{n}{d}</mfrac>"


def sqrt(x):
    return f"<msqrt>{x}</msqrt>"


def fence(x, o="(", c=")"):
    return f'<mfenced open="{o}" close="{c}" separators="">{x}</mfenced>'


def nary(op, lo, hi):
    return f"<munderover>{mo(op)}{lo}{hi}</munderover>"


def hat(x):
    return f'<mover accent="true">{x}{mo("^")}</mover>'


def text(s):
    return f"<mtext>{s}</mtext>"


QUAD = text("\u2003\u2003")
CSP = row(mo(","), text("\u2009"))       # comma followed by a thin space (numeric lists)
R = mi("\u211d", upright=True)          # double-struck R
IN, TIMES, SEMI, COMMA, DOTS = mo("\u2208"), mo("\u00d7"), mo(";"), mo(","), mo("\u2026")
Z = sub(mi("z"), fn("img"))
PHAT = hat(mi("p"))


def Rd(*exp):
    return sup(R, row(*exp))


def eqs():
    d, N = mi("d"), mi("N")
    tok = [
        ("Visual tokens (§3.4)",
         row(mi("V"), mo("="), fn("flatten"),
             fence(row(sub(mi("W"), row(mn("1"), TIMES, mn("1"))), mo("\u2217"), fn("EffNet"), fence(mi("x")))),
             IN, Rd(N, TIMES, d), QUAD, N, mo("="), mn("49"), COMMA, d, mo("="), mn("256"))),
        ("Global image vector (§3.4)",
         row(Z, mo("="), frac(mn("1"), N), nary("\u2211", row(mi("i"), mo("="), mn("1")), N), sub(mi("v"), mi("i")),
             IN, Rd(d))),
        ("Encoded questionnaire (§3.3)",
         row(mi("t"), mo("="),
             fence(row(sub(mi("E"), mn("1")), fence(sub(mi("c"), mn("1"))), SEMI, DOTS, SEMI,
                       sub(mi("E"), mn("18")), fence(sub(mi("c"), mn("18"))), SEMI, mi("u"), SEMI, mi("m")), "[", "]"),
             IN, Rd(mn("150")), QUAD, sub(mi("c"), mi("j")), mo("="), mn("0"),
             text("\u2002if field\u2002"), mi("j"), text("\u2002is not recorded"))),
        ("Questionnaire embedding (§3.5)",
         row(mi("q"), mo("="), sub(mi("W"), mn("3")), mi("\u03c6"),
             fence(row(sub(mi("W"), mn("2")), mi("\u03c6"),
                       fence(row(sub(mi("W"), mn("1")), mi("t"), mo("+"), sub(mi("b"), mn("1")))),
                       mo("+"), sub(mi("b"), mn("2")))),
             mo("+"), sub(mi("b"), mn("3")), IN, Rd(d), QUAD, mi("\u03c6"), mo("="), fn("GELU"))),
        ("Missing-field ratio (§3.5)",
         row(mi("r"), mo("="), frac(mn("1"), mi("F")), nary("\u2211", row(mi("f"), mo("="), mn("1")), mi("F")),
             fence(row(mn("1"), mo("\u2212"), sub(mi("o"), mi("f")))), QUAD, mi("F"), mo("="), mn("21"))),
        ("Attention head k (§3.6)",
         row(sub(fn("head"), mi("k")), mo("="), fn("softmax"),
             fence(frac(row(fence(row(mi("q"), subsup(mi("W"), mi("k"), mi("Q")))),
                            sup(fence(row(mi("V"), subsup(mi("W"), mi("k"), mi("K")))), mi("T"))),
                        sqrt(sub(mi("d"), mi("h"))))),
             mi("V"), subsup(mi("W"), mi("k"), mi("V")), QUAD,
             mi("k"), mo("="), mn("1"), CSP, DOTS, CSP, mn("4"), COMMA, sub(mi("d"), mi("h")), mo("="), mn("64"))),
        ("Attention output (§3.6)",
         row(mi("a"), mo("="),
             fence(row(sub(fn("head"), mn("1")), SEMI, DOTS, SEMI, sub(fn("head"), mn("4"))), "[", "]"),
             sup(mi("W"), mi("O")), IN, Rd(d))),
        ("Gate (§3.6)",
         row(mi("g"), mo("="), mi("\u03c3"),
             fence(row(sup(mi("w"), mi("T")), fence(row(mi("q"), SEMI, mi("r")), "[", "]"), mo("+"), mi("b"))),
             IN, fence(row(mn("0"), CSP, mn("1"))))),
        ("Fusion (§3.6)",
         row(mi("h"), mo("="), Z, mo("+"), mi("g"), mo("\u00b7"), mi("a"))),
        ("Classifier (§3.6)",
         row(PHAT, mo("="), fn("softmax"),
             fence(row(sub(mi("W"), mi("c")), fn("Dropout"), fence(mi("h")), mo("+"), sub(mi("b"), mi("c")))),
             QUAD, sub(mi("W"), mi("c")), IN, Rd(mn("6"), TIMES, d))),
        ("Late-fusion and imputation baselines (§3.7)",
         row(PHAT, mo("="), fn("softmax"),
             fence(row(subsup(mi("W"), mi("c"), mo("\u2032")), fn("Dropout"),
                       fence(fence(row(Z, SEMI, mi("q")), "[", "]")), mo("+"), subsup(mi("b"), mi("c"), mo("\u2032")))),
             QUAD, subsup(mi("W"), mi("c"), mo("\u2032")), IN, Rd(mn("6"), TIMES, mn("2"), d))),
        ("Class-weighted focal loss (§3.8)",
         row(mi("\u2112"), mo("="),
             frac(row(nary("\u2211", row(mi("i"), mo("="), mn("1")), mi("B")), sub(mi("w"), sub(mi("y"), mi("i"))),
                      sup(fence(row(mn("1"), mo("\u2212"), sub(PHAT, row(mi("i"), COMMA, sub(mi("y"), mi("i")))))),
                          mi("\u03b3")),
                      fence(row(mo("\u2212"), fn("log"), text("\u2009"),
                                sub(PHAT, row(mi("i"), COMMA, sub(mi("y"), mi("i"))))))),
                  row(nary("\u2211", row(mi("i"), mo("="), mn("1")), mi("B")), sub(mi("w"), sub(mi("y"), mi("i"))))),
             QUAD, mi("\u03b3"), mo("="), mn("2"))),
        ("Answers hidden at rate \u03c1 (§4.1)",
         row(sub(mi("k"), mi("i")), fence(mi("\u03c1")), mo("="),
             fence(row(mi("\u03c1"), subsup(mi("n"), mi("i"), fn("obs")), mo("+"), frac(mn("1"), mn("2"))),
                   "\u230a", "\u230b"),
             QUAD, mi("\u03c1"), IN,
             fence(row(mn("0"), CSP, mn("0.1"), CSP, mn("0.3"), CSP, mn("0.5")), "{", "}"))),
        ("Drop in macro-F1 (§4.2)",
         row(sub(mi("\u0394", upright=True), mi("A")), fence(mi("\u03c1")), mo("="),
             sub(fn("F1"), mi("A")), fence(mn("0")), mo("\u2212"), sub(fn("F1"), mi("A")), fence(mi("\u03c1")))),
        ("Drop reduction (§4.2)",
         row(sub(mi("D"), row(mi("A"), COMMA, mi("B"))), fence(mi("\u03c1")), mo("="),
             sub(mi("\u0394", upright=True), mi("B")), fence(mi("\u03c1")), mo("\u2212"),
             sub(mi("\u0394", upright=True), mi("A")), fence(mi("\u03c1")))),
        ("Deletion / insertion AUC (§3.9)",
         row(fn("AUC"), mo("="), subsup(mo("\u222b"), mn("0"), mn("1")),
             sub(mi("p"), mi("c")), fence(sup(mi("x"), fence(mi("\u03c4")))), mi("d", upright=True), mi("\u03c4"),
             mo("\u2248"), nary("\u2211", row(mi("s"), mo("="), mn("1")), mi("S")),
             frac(row(sub(mi("p"), mi("c")), fence(sup(mi("x"), fence(row(mi("s"), mo("\u2212"), mn("1"))))),
                      mo("+"), sub(mi("p"), mi("c")), fence(sup(mi("x"), fence(mi("s"))))),
                  row(mn("2"), mi("S"))),
             QUAD, mi("S"), mo("="), mn("20"))),
        ("Faithfulness gains (§3.9)",
         row(sub(mi("G"), fn("ins")), mo("="), subsup(fn("AUC"), fn("ins"), fn("sal")), mo("\u2212"),
             subsup(fn("AUC"), fn("ins"), fn("rand")), COMMA, QUAD,
             sub(mi("G"), fn("del")), mo("="), subsup(fn("AUC"), fn("del"), fn("rand")), mo("\u2212"),
             subsup(fn("AUC"), fn("del"), fn("sal")))),
        ("Macro-F1 (§4.2, optional)",
         row(text("Macro-F1"), mo("="), frac(mn("1"), mi("K")), nary("\u2211", row(mi("k"), mo("="), mn("1")), mi("K")),
             frac(row(mn("2"), sub(mi("P"), mi("k")), sub(mi("R"), mi("k"))),
                  row(sub(mi("P"), mi("k")), mo("+"), sub(mi("R"), mi("k")))),
             QUAD, mi("K"), mo("="), mn("6"))),
        ("Malignant sensitivity (§4.2, optional)",
         row(sub(fn("Sens"), fn("mal")), mo("="),
             frac(fence(fence(row(mi("i"), mo(":"), sub(mi("y"), mi("i")), IN, mi("\u2133"), COMMA,
                                  sub(hat(mi("y")), mi("i")), IN, mi("\u2133")), "{", "}"), "|", "|"),
                  fence(fence(row(mi("i"), mo(":"), sub(mi("y"), mi("i")), IN, mi("\u2133")), "{", "}"), "|", "|")),
             QUAD, mi("\u2133"), mo("="),
             fence(row(fn("BCC"), COMMA, fn("MEL"), COMMA, fn("SCC")), "{", "}"))),
    ]
    return tok


def to_omml_para(transform, mathml_body: str):
    """Display-style equation: <m:oMathPara> (centred) wrapping the converted <m:oMath>."""
    tree = etree.fromstring(f'<math xmlns="{MML}">{mathml_body}</math>')
    omath = transform(tree).getroot()
    m = "http://schemas.openxmlformats.org/officeDocument/2006/math"
    para = etree.Element(f"{{{m}}}oMathPara", nsmap={"m": m})
    pr = etree.SubElement(para, f"{{{m}}}oMathParaPr")
    etree.SubElement(pr, f"{{{m}}}jc").set(f"{{{m}}}val", "center")
    para.append(omath)
    return para


def no_borders(table):
    borders = etree.SubElement(table._tbl.tblPr, qn("w:tblBorders"))
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        etree.SubElement(borders, qn(f"w:{edge}")).set(qn("w:val"), "nil")


def main():
    transform = etree.XSLT(etree.parse(str(XSL)))
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    sec.left_margin = sec.right_margin = Cm(2.5)
    style = doc.styles["Normal"]
    style.font.name, style.font.size = "Times New Roman", Pt(11)

    title = doc.add_paragraph().add_run("MAMG chapter equations (native Word equations)")
    title.bold, title.font.size = True, Pt(14)
    doc.add_paragraph(
        "How to use: each equation is a one-row borderless table (empty | equation | number), the usual "
        "way to number display equations in Word. Select the whole row (hover just left of the row "
        "and click), copy, and paste it into the chapter directly after the sentence that introduces it. "
        "If you leave some equations out, renumber the rest by editing the number. Symbols match Fig. 1: "
        "use z_img (not v-bar) for the global image vector. Same content as "
        "paper/FIGURES_AND_EQUATIONS.md.")
    widths = (Cm(1.5), Cm(13.0), Cm(1.5))
    for i, (label, body) in enumerate(eqs(), start=1):
        cap = doc.add_paragraph()
        r = cap.add_run(f"Eq. {i}: {label}")
        r.bold, r.font.size = True, Pt(9)
        cap.paragraph_format.space_before, cap.paragraph_format.space_after = Pt(8), Pt(0)
        t = doc.add_table(rows=1, cols=3)
        t.autofit = False
        no_borders(t)
        for cell, w in zip(t.rows[0].cells, widths):
            cell.width = w
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        eq_p = t.rows[0].cells[1].paragraphs[0]
        eq_p.alignment = WD_PARAGRAPH_ALIGNMENT.CENTER
        eq_p._p.append(to_omml_para(transform, body))
        num_p = t.rows[0].cells[2].paragraphs[0]
        num_p.alignment = WD_PARAGRAPH_ALIGNMENT.RIGHT
        num_p.add_run(f"({i})")
    doc.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
