"""Build the v10 CrossCameraEvidenceRanker architecture diagram with PlotNeuralNet."""

import argparse
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]
NAME = "cross_camera_ranker_v10_architecture"
FRAME = ROOT / "data/processed/TACK_Tunnel_B/full_frames/images/TB_Camera8_001935.png"


def slab(name, x, y, height, widths, channel_label, color, band=None):
    """Create a PlotNeuralNet 3D Box/RightBandedBox with a single non-overlapping channel label."""
    widths_tex = ",".join(f"{w:g}" for w in widths)
    shape = "RightBandedBox" if band else "Box"
    options = [
        f"name={name}",
        f"width={{{widths_tex}}}",
        f"height={height}",
        f"depth={height}",
        rf"fill=\{color}",
        rf'xlabel={{{{"\textbf{{{channel_label}}}",""}}}}',
    ]
    if band:
        options.append(rf"bandfill=\{band}")
    return (
        rf"\pic at ({x:.2f},{y:.2f},0) {{{shape}={{{','.join(options)}}}}};"
        + "\n"
        + rf"\coordinate ({name}-in) at ({name}-nearwest |- {name}-west);"
        + "\n"
        + rf"\coordinate ({name}-out) at ({name}-fareast |- {name}-east);"
    )


def slab_labels(x, y, height, widths, top_title, bottom_detail, top_dy=0.50, bot_dy=-0.92):
    """Place functional title cleanly above the true isometric top and tensor shape below xlabel."""
    cx = x + 0.1 * sum(widths)
    ty = y + 0.171 * height + top_dy
    tx = cx + 0.05 * height
    by = y - 0.171 * height + bot_dy
    bx = cx - 0.071 * height
    return (
        rf"\node[btitle] at ({tx:.2f},{ty:.2f}) {{{top_title}}};"
        + "\n"
        + rf"\node[bdetail] at ({bx:.2f},{by:.2f}) {{{bottom_detail}}};"
    )


def connect(source, target, label="", pos=0.50, side="above"):
    annotation = rf" node[op,{side}=4pt,pos={pos:.2f}] {{{label}}}" if label else ""
    return rf"\draw[connection] ({source}) -- node {{\midarrow}}{annotation} ({target});"


def make_layout() -> str:
    frame_path = FRAME.as_posix()
    tile_names = "A/0/0,B/1/0,C/2/0,D/3/0,E/0/1,F/1/1,G/2/1,H/3/1,I/0/2,L/1/2,M/2/2,N/3/2"

    y1 = 9.40
    y2 = -0.55
    y2_upper = 1.65
    y2_lower = -2.65

    parts = [
        rf"""
% ---------- Row 1 Header & Background Module Containers ----------
\node[sec] at (-2.00,14.55) {{(a) Shared Per-Camera LocalCrackEncoder (N = 12 synchronized tiles, 866,174 params)}};

\draw[groupbox,fill=orange!4] (2.60,5.55) rectangle (24.30,13.95);
\node[grouptag,fill=orange!12] at (2.85,13.95) {{MobileNetV3-Large Backbone \& Multi-Scale FPN (Encoder)}};

\draw[groupbox,fill=magenta!3] (24.85,5.55) rectangle (35.20,13.95);
\node[grouptag,fill=magenta!10] at (25.10,13.95) {{Dense Crack Evidence Head}};

% Input 3x4 tile grid
\begin{{scope}}[cm={{.71,.71,0,1,(-0.20,{y1:.2f})}},transform shape]
    \node[inner sep=0pt] at (0,0) {{\includegraphics[width=3.20cm,height=2.40cm]{{{frame_path}}}}};
    \foreach \column in {{-0.8,0,0.8}}
      \draw[white,opacity=.65,line width=.55pt] (\column,-1.2) -- (\column,1.2);
    \foreach \row in {{-.4,.4}}
      \draw[white,opacity=.65,line width=.55pt] (-1.6,\row) -- (1.6,\row);
    \foreach \tile/\col/\row in {{{tile_names}}}
      \node[white,font=\scriptsize\bfseries] at ({{-.8*1.5+.8*\col}},{{.8-.8*\row}}) {{\tile}};
\end{{scope}}
\coordinate (frame-out) at (1.08,{y1:.2f});
\node[btitle] at (0.20,11.95) {{Input Frame}};
\node[bdetail] at (-0.35,6.35) {{3×4 RGB tiles\\12 × 3 × 512²}};
""",
        # Tap 3 (1/4)
        slab("tap3", 4.30, y1, 11.5, (2.2, 1.6), "24", "ConvColor", "ConvReluColor"),
        slab_labels(4.30, y1, 11.5, (2.2, 1.6), r"Stage 1/4 (Tap 3)", r"12 × 24 × 128²", top_dy=0.52, bot_dy=-0.95),
        # Tap 6 (1/8)
        slab("tap6", 8.60, y1, 8.6, (2.4, 1.6), "40", "ConvColor", "ConvReluColor"),
        slab_labels(8.60, y1, 8.6, (2.4, 1.6), r"Stage 1/8 (Tap 6)", r"12 × 40 × 64²", top_dy=0.52, bot_dy=-0.95),
        # Tap 12 (1/16)
        slab("tap12", 12.90, y1, 6.0, (2.8, 1.6), "112", "ConvColor", "ConvReluColor"),
        slab_labels(12.90, y1, 6.0, (2.8, 1.6), r"Stage 1/16 (Tap 12)", r"12 × 112 × 32²", top_dy=0.52, bot_dy=-0.95),
        # LiteDilatedContext + H/V Strip
        slab("strip", 17.20, y1, 6.0, (2.2, 2.2), "24", "DcnvColor", "DcnvBand"),
        slab_labels(17.20, y1, 6.0, (2.2, 2.2), r"Dilated + H/V Strip", r"d=1,3,7 + (3×1, 1×3)", top_dy=0.52, bot_dy=-0.95),
        # FPN Concat (fused)
        rf"\pic at (20.75,{y1:.2f}) {{Ball={{name=fpn-cat,fill=\SumColor,opacity=.65,radius=2.35,logo=C}}}};",
        slab("fused", 22.55, y1, 11.5, (2.6,), "72", "ConvColor"),
        rf"\node[btitle] at (23.38,11.88) {{Fused FPN (1/4)}};",
        rf"\node[bdetail] at (20.95,6.48) {{12 × 72 × 128²}};",
        # Dense Evidence
        slab("dense", 27.35, y1, 11.5, (2.0, 1.8), "2", "SoftmaxColor", "ConvReluColor"),
        slab_labels(27.35, y1, 11.5, (2.0, 1.8), r"Dense Evidence", r"Presence (P) \& Density (D)\\12 × 2 × 128²", top_dy=0.52, bot_dy=-0.95),
        # Coarse AvgPool8 branch cleanly above fused -> dense
        rf"\node[auxbox] (coarse) at (25.40,13.15) {{Coarse Context: AvgPool$_8$ → Conv$_{{3×3, 1×1}}$ → Up$_{{8×}}$}};",
        rf"\draw[skip,->] (fused-north) -- (fused-north |- coarse.south);",
        rf"\draw[skip,->] (dense-north |- coarse.south) -- (dense-north) node[pos=.22,right,op] {{+ residual}};",
        # Training-only Distractor Head
        rf"\node[auxbox,dashed] (distractor) at (32.35,{y1:.2f}) {{\textbf{{Distractor Head}}\\(train-only aux)\\12 × 2 × 128²}};",
        rf"\draw[skip,dashed,->] (fused-out) -- ++(0.65,0) |- (distractor.west);",
        # Row 1 Connections
        connect("frame-out", "tap3-in", "Norm"),
        connect("tap3-out", "tap6-in"),
        connect("tap6-out", "tap12-in"),
        connect("tap12-out", "strip-in", r"1×1 (24)"),
        connect("strip-out", "fpn-cat-west", r"Up 4×"),
        connect("fpn-cat-east", "fused-in"),
        connect("fused-out", "dense-in", r"3×3+1×1"),
        # FPN skip arrows from tap3 and tap6
        rf"\draw[skip,->] (tap3-north) -- ++(0,2.35) -| node[pos=.25,above,op] {{1×1 lateral (24 ch)}} (fpn-cat-north);",
        rf"\draw[skip,->] (tap6-south) -- ++(0,-2.15) -| node[pos=.25,below,op] {{1×1 lateral + Up 2× (24 ch)}} (fpn-cat-south);",
    ]

    # Row 2: Evidence Aggregation, Dual-Head Scoring & Cascade Routing
    parts.extend([
        rf"""
% ---------- Divider & Row 2 Header ----------
\draw[draw=black!22,dashed,line width=.7pt] (-2.00,4.25) -- (35.20,4.25);
\node[sec] at (-2.00,3.82) {{(b) Evidence Aggregation, Dual-Head Cross-Camera Scoring \& Cascade Routing (195,948 params)}};

% ---------- Background Module Containers (Row 2) ----------
\draw[groupbox,fill=red!3] (-0.45,-4.65) rectangle (10.90,3.30);
\node[grouptag,fill=red!10] at (-0.20,3.30) {{Evidence-Guided Camera Tokenizer}};

\draw[groupbox,fill=purple!3] (11.75,-0.20) rectangle (26.40,3.30);
\node[grouptag,fill=purple!10] at (12.00,3.30) {{Independent Probability Branch (No Cross-Camera Mixing)}};

\draw[groupbox,fill=blue!3] (11.75,-4.65) rectangle (28.35,-0.65);
\node[grouptag,fill=blue!10] at (12.00,-0.65) {{Cross-Camera Ranking Branch (Joint 12-Camera Attention)}};
""",
        # Feature Pooling (from fused) & Evidence Stats (from dense)
        slab("pool-feat", 2.00, 1.25, 4.6, (2.4,), "216", "PoolColor"),
        slab_labels(2.00, 1.25, 4.6, (2.4,), r"Spatial Pool (fused)", r"GAP + GMP + Attn (3×72)", top_dy=0.42, bot_dy=-0.85),
        slab("ev-stats", 2.00, -2.60, 3.6, (1.8,), "14", "FcColor"),
        slab_labels(2.00, -2.60, 3.6, (1.8,), r"Evidence Stats", r"Top-k \& mean (P, D, M)", top_dy=0.42, bot_dy=-0.85),
        # Concat & Camera Token Projection
        rf"\pic at (5.65,{y2:.2f}) {{Ball={{name=tok-cat,fill=\SumColor,opacity=.65,radius=2.35,logo=C}}}};",
        slab("proj", 8.50, y2, 5.4, (2.4, 2.0), "96", "FcColor", "FcReluColor"),
        slab_labels(8.50, y2, 5.4, (2.4, 2.0), r"Token Proj (T$_{\text{abs}}$)", r"LN → 230→96 → GELU", top_dy=0.48, bot_dy=-0.90),
        # Fork to Dual Heads
        rf"\coordinate (tok-fork) at (11.30,{y2:.2f});",
        connect("proj-out", "tok-fork"),
        # Upper Branch: Independent Probability Head
        slab("prob-mlp", 15.10, y2_upper, 4.0, (2.0, 1.8), "48", "FcColor", "FcReluColor"),
        slab_labels(15.10, y2_upper, 4.0, (2.0, 1.8), r"Prob MLP Head", r"LN → 96→48→1 + skip", top_dy=0.40, bot_dy=-0.78),
        rf"\node[gatebox,fill=purple!6] (platt) at (22.10,{y2_upper:.2f}) {{\textbf{{Platt Calibration}}\\$\sigma(0.202\,z - 0.209)$\\$p_c \in [0, 1]^{{12}}$}};",
        # Lower Branch: Frame-Relative + 2x CrossCameraBlock + Rank Head
        slab("rel-proj", 14.30, y2_lower, 4.0, (2.2,), "96", "FcReluColor"),
        slab_labels(14.30, y2_lower, 4.0, (2.2,), r"Frame-Relative", r"[T$_{\text{abs}}$, T$_{\text{abs}} - \bar{\text{T}}$] → 96", top_dy=0.40, bot_dy=-0.85),
        slab("attn1", 18.60, y2_lower, 4.4, (2.2, 2.0), "96", "DcnvColor", "DcnvBand"),
        slab("attn2", 21.80, y2_lower, 4.4, (2.2, 2.0), "96", "DcnvColor", "DcnvBand"),
        rf"\node[btitle] at (20.55,-1.35) {{2× CrossCameraBlock}};",
        rf"\node[bdetail] at (19.85,-4.20) {{4-head MHSA + FFN (d = 96)}};",
        slab("rank-head", 26.00, y2_lower, 3.6, (1.8,), "1", "SoftmaxColor"),
        slab_labels(26.00, y2_lower, 3.6, (1.8,), r"Rank Head", r"LN → 1 + skip", top_dy=0.40, bot_dy=-0.85),
        # Final Cascade Routing Gate
        rf"\node[gatebox,minimum width=4.4cm] (gate) at (32.00,{y2:.2f}) {{\textbf{{Cascade Gate}}\\$p_c \ge 0.03,\; \Delta s \ge 5.0$\\K $\le$ 6 cameras → Stage-2 Seg}};",
        # Connections from Row 1 to Row 2
        rf"\draw[skip,->] (fused-south) |- (-2.05,5.05) |- (pool-feat-west);",
        rf"\node[op,fill=white,inner sep=2pt] at (11.50,5.05) {{fused [12, 72, 128²]}};",
        rf"\draw[skip,->] (dense-south) |- (-2.45,4.55) |- (ev-stats-west);",
        rf"\node[op,fill=white,inner sep=2pt] at (11.50,4.55) {{dense [12, 2, 128²] → spatial softmax attn + 14-D stats}};",
        # Spatial attn arrow from ev-stats to pool-feat
        rf"\draw[skip,->] (ev-stats-west) -- ++(-1.75,0) |- node[pos=.25,left,op] {{attn}} (pool-feat-west);",
        # Row 2 internal connections
        connect("pool-feat-east", "tok-cat-west"),
        connect("ev-stats-east", "tok-cat-west"),
        connect("tok-cat-east", "proj-in", "230-D"),
        rf"\draw[connection] (tok-fork) |- node[pos=.80] {{\midarrow}} (prob-mlp-in);",
        rf"\draw[connection] (tok-fork) |- node[pos=.80] {{\midarrow}} (rel-proj-in);",
        connect("prob-mlp-out", "platt.west", "logits"),
        connect("rel-proj-out", "attn1-in"),
        connect("attn1-out", "attn2-in"),
        connect("attn2-out", "rank-head-in"),
        # 14-D evidence skip routed cleanly around captions
        rf"\draw[skip,->] (ev-stats-west) -- ++(-0.70,0) |- (12.15,-5.35) -| node[pos=.25,below,op] {{14-D evidence skip (0.25× to Prob \& Rank heads)}} (27.45,-5.35) |- (rank-head-east);",
        rf"\draw[skip,->] (12.15,-5.35) -- (12.15,0.68) -| (prob-mlp-south);",
        # Outputs into Cascade Gate
        rf"\draw[connection] (platt.east) -| node[pos=.25,above,op] {{probs [1, 12]}} (gate.north);",
        rf"\draw[connection] (rank-head-out) -| node[pos=.25,below,op] {{scores [1, 12]}} (gate.south);",
        # Footer legend
        rf"""
\node[subtitle] at (-2.00,-6.25) {{Legend:\; Orange = Conv/FPN \quad
    Blue = Dilated/Strip Context \& Cross-Camera MHSA \quad
    Red = Pooling \quad
    Purple = MLP/Proj \quad
    Pink = Output Head \quad
    Dashed = Skip / Train-only}};
""",
    ])
    return "\n".join(parts)


def compile_pdf(tex_path: Path, build_dir: Path) -> Path:
    xelatex = shutil.which("xelatex") or r"D:\TinyTeX\bin\windows\xelatex.exe"
    subprocess.run(
        [xelatex, "-interaction=nonstopmode", "-halt-on-error", f"-output-directory={build_dir}", str(tex_path)],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    return build_dir / f"{tex_path.stem}.pdf"


def render_pdf_to_png_and_svg(pdf_path: Path, png_path: Path, svg_path: Path | None = None):
    import pymupdf

    doc = pymupdf.open(str(pdf_path))
    page = doc[0]
    pix = page.get_pixmap(dpi=220)
    pix.save(str(png_path))
    if svg_path is not None:
        svg_path.write_text(page.get_svg_image(), encoding="utf-8")
    doc.close()


def main():
    parser = argparse.ArgumentParser(description="Build the v10 CrossCameraEvidenceRanker architecture diagram.")
    parser.add_argument("--preview", action="store_true", help="Render to tmp/pdfs/model_architecture without exporting.")
    args = parser.parse_args()

    backend = ROOT / ".tools/PlotNeuralNet"
    if not (backend / "pycore/tikzeng.py").is_file():
        parser.error("Missing .tools/PlotNeuralNet backend.")
    if not FRAME.is_file():
        parser.error(f"Missing sample frame image: {FRAME}")

    sys.path.insert(0, str(backend))
    from pycore.tikzeng import to_cor, to_end, to_generate

    temporary = ROOT / "tmp/pdfs"
    temporary.mkdir(parents=True, exist_ok=True)
    output = (temporary if args.preview else ROOT / "outputs/reports") / "model_architecture"
    output.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(dir=temporary, prefix="v10-arch-") as directory:
        build = Path(directory)
        tex = build / f"{NAME}.tex"
        preamble = rf"""% Generated by scripts/draw_v10_architecture.py.
\documentclass[border=10pt,tikz]{{standalone}}
\usepackage{{amsmath}}
\usepackage{{fontspec}}
\setmainfont{{Arial}}
\setsansfont{{Arial}}
\usepackage{{import}}
\subimport{{{(backend / 'layers').as_posix()}/}}{{init}}
\usetikzlibrary{{calc,positioning}}
\renewcommand{{\familydefault}}{{\sfdefault}}
\def\ConvColor{{rgb:yellow,5;red,2.5;white,5}}
\def\ConvReluColor{{rgb:yellow,5;red,5;white,5}}
\def\PoolColor{{rgb:red,1;black,0.3}}
\def\FcColor{{rgb:blue,5;red,2.5;white,5}}
\def\FcReluColor{{rgb:blue,5;red,5;white,4}}
\def\SoftmaxColor{{rgb:magenta,5;black,7}}
\def\SumColor{{rgb:blue,5;green,15}}
\def\DcnvColor{{rgb:blue,5;green,2.5;white,5}}
\def\DcnvBand{{rgb:blue,5;cyan,3;white,2}}
\definecolor{{ink}}{{HTML}}{{141A19}}
\definecolor{{note}}{{HTML}}{{263331}}
\begin{{document}}
\begin{{tikzpicture}}[
    z={{(-.71cm,-.71cm)}},text=ink,font=\sffamily,
    connection/.style={{ultra thick,draw=\edgecolor,opacity=.76,
        every node/.style={{sloped,allow upside down}}}},
    skip/.style={{draw=\edgecolor,line width=1.15pt,opacity=.82}},
    sec/.style={{anchor=west,font=\sffamily\Large\bfseries,inner sep=0pt,text=ink}},
    subtitle/.style={{anchor=west,font=\sffamily\normalsize\bfseries,inner sep=0pt,text=note}},
    btitle/.style={{align=center,font=\sffamily\large\bfseries,inner sep=1.5pt,text=ink}},
    bdetail/.style={{align=center,font=\sffamily\normalsize\bfseries,text=note,inner sep=1.5pt}},
    op/.style={{font=\sffamily\small\bfseries,text=note,inner sep=1.5pt}},
    auxbox/.style={{draw=note,line width=.9pt,rounded corners=3pt,fill=white,align=center,font=\sffamily\normalsize\bfseries,inner sep=6pt,text=ink}},
    gatebox/.style={{draw=ink,very thick,rounded corners=4pt,fill=blue!4,align=center,font=\sffamily\normalsize,inner sep=7pt,text=ink}},
    groupbox/.style={{draw=black!28,dashed,rounded corners=5pt,line width=.8pt}},
    grouptag/.style={{anchor=west,font=\sffamily\normalsize\bfseries,text=ink,draw=black!28,rounded corners=2pt,inner xsep=6pt,inner ysep=2.5pt}},
]
"""
        with redirect_stdout(StringIO()):
            to_generate([preamble, to_cor(), make_layout(), to_end()], tex)

        pdf = compile_pdf(tex, build)
        png = build / f"{NAME}.png"
        svg = None if args.preview else (build / f"{NAME}.svg")
        render_pdf_to_png_and_svg(pdf, png, svg)

        formats = [".tex", ".pdf", ".png"] + ([] if args.preview else [".svg"])
        for suffix in formats:
            artifact = f"{NAME}{suffix}"
            shutil.move(str(build / artifact), str(output / artifact))
            print(output / artifact)


if __name__ == "__main__":
    main()
