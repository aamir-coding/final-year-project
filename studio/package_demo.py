"""Pack just the presentation assets. Never include training files, IDs or questionnaires."""
import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from inference import ROOT, RUN

WEB = ROOT / "studio/web"
PUBLIC = ("base.css", "tokens.css", "studio.css", "cases.js", "studio.js", "index.html")
PRIVATE = ("streamlit_app.py", "inference.py", "requirements.txt", "server.py", "start.ps1", "README.md")
MODULES = "__init__ config data demo engine evaluate masking metrics models stats utils xai_eval".split()


def pack(include_model):
    dest = ROOT / "output"
    dest.mkdir(exist_ok=True)
    html = (WEB / "index.html").read_text(encoding="utf-8")
    css = (WEB / "studio.css").read_text(encoding="utf-8")
    for style in ["tokens", "base"]:
        css = css.replace(f'@import url("./{style}.css");', (WEB / f"{style}.css").read_text(encoding="utf-8"))
    html = html.replace('<link rel="stylesheet" href="studio.css">', f"<style>{css}</style>")
    for script in ["cases.js", "studio.js"]:
        html = html.replace(f'<script defer src="{script}"></script>', "")
        code = (WEB / script).read_text(encoding="utf-8")
        assert "</script" not in code.lower()
        html = html.replace("</body>", f"<script>{code}</script></body>")
    (dest / "Lesion-Lab-Offline.html").write_text(html, encoding="utf-8")
    if not include_model:
        return
    weights = ROOT / "checkpoints" / RUN / "inference.pt"
    if not weights.is_file():
        raise SystemExit(f"Missing {weights}")
    paths = [weights, ROOT / "configs/demo.yaml", *(WEB / name for name in PUBLIC),
             *(ROOT / "studio" / name for name in PRIVATE),
             *(ROOT / "src/mamg" / (name + ".py") for name in MODULES)]
    with ZipFile(dest / "Lesion-Lab-Private.zip", "w", ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(ROOT).as_posix())
        archive.writestr(".gitattributes", "* text=auto eol=lf\n*.pt binary\n")
        # New files stay local unless explicitly added to the package manifest.
        allowed = set()
        for name in [*archive.namelist(), ".gitignore", "README.md"]:
            path = Path(name)
            allowed.add("!/" + name)
            allowed.update("!/" + p.as_posix() + "/" for p in path.parents if p != Path("."))
        archive.writestr(".gitignore", "*\n" + "\n".join(sorted(allowed)) + "\n")
        archive.writestr("README.md", """# Lesion Lab

Private presentation build for Team 26PB67. This repository includes the trained inference export.
Keep the repository and the Streamlit app private. Use de-identified sample images only.

Deploy `studio/streamlit_app.py` from `main` with Python 3.12 on Streamlit Community Cloud.
No secrets or external model downloads are required. Invite teammates as viewers through Share.
See [the presentation guide](studio/README.md) for setup, limitations and image credits.
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--include-model", action="store_true", help="Also create a private archive with weights.")
    pack(parser.parse_args().include_model)
