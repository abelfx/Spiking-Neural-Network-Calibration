"""Write Section 4, the unified Sections 3+4 manuscript, and the Overleaf submission zip.

Every empirical numeral in Section 4 is produced directly from the saved 30-seed
JSON logs and verified by `audit` / `audit_body` in `src/report.py`.
"""

from __future__ import annotations

import json
import os
import platform
import shutil
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / "docs"
sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from report import audit, audit_body, build_summary, write_figures, write_section4_body, write_tex  # noqa: E402


def machine_record():
    mem_kib = None
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemTotal:"):
            mem_kib = int(line.split()[1])
    return {
        "cpu_count": os.cpu_count(),
        "numpy": np.__version__,
        "mem_total_gib": mem_kib / (1024**2),
        "platform": platform.platform(),
    }


UNIFIED_BIB = r"""\begin{thebibliography}{35}
\bibitem[3]{che2024}
Che, K., Zhou, Z., Ma, Z., Fang, W., Chen, Y., Shen, S., Yuan, L., Tian, Y.: Auto-Spikformer: Spikformer architecture search. Frontiers in Neuroscience (2024).

\bibitem[7]{firmin2024}
Firmin, T., Boulet, P., Talbi, E.G.: Parallel hyperparameter optimization of spiking neural networks. Neurocomputing (2024).

\bibitem[14]{mazurek2026}
Mazurek, S., et al.: Operational manifolds in spiking neural networks. Frontiers in Neuroscience (2026).

\bibitem[15]{moro2026}
Moro, F., et al.: Temporal hierarchy in spiking neural networks. Neuromorphic Computing and Engineering (2026).

\bibitem[20]{thousif2024}
Thousif, M., Dora, S., Sundaram, S.: A particle swarm optimization-based interpretable spiking neural classifier with time-varying weights. Mathematics (2024).

\bibitem[26]{amir2017}
Amir, A., Taba, B., Berg, D., Melano, T., McKinstry, J., Di Nolfo, C., Nayak, T., Andreopoulos, A., Garreau, G., Mendoza, M., Kusnitz, J., Debole, M., Esser, S., Delbruck, T., Flickner, M., Modha, D.: A low power, fully event-based gesture recognition system. In: Proc. IEEE Conference on Computer Vision and Pattern Recognition (CVPR), pp.~7243--7252 (2017).

\bibitem[27]{orchard2015}
Orchard, G., Jayawant, A., Cohen, G.K., Thakor, N.: Converting static image datasets to spiking neuromorphic datasets using saccades. Frontiers in Neuroscience 9, 437 (2015).

\bibitem[29]{storn1997}
Storn, R., Price, K.: Differential evolution -- a simple and efficient heuristic for global optimization over continuous spaces. Journal of Global Optimization 11(4), 341--359 (1997).

\bibitem[30]{das2011}
Das, S., Suganthan, P.N.: Differential evolution: a survey of the state-of-the-art. IEEE Transactions on Evolutionary Computation 15(1), 4--31 (2011).

\bibitem[32]{deb2000}
Deb, K.: An efficient constraint handling method for genetic algorithms. Computer Methods in Applied Mechanics and Engineering 186(2--4), 311--338 (2000).

\bibitem[31]{kennedy1995}
Kennedy, J., Eberhart, R.: Particle swarm optimization. In: Proc. IEEE International Conference on Neural Networks, vol.~4, pp.~1942--1948 (1995).
\end{thebibliography}"""


def extract_section3_body(sec3_tex_path: Path) -> str:
    raw = sec3_tex_path.read_text()
    start = raw.index("\n\\section{Proposed Methodology and Mathematical Formulation}") + 1
    end = raw.index("\\begin{thebibliography}")
    body = raw[start:end].strip()
    body = body.replace(
        "The budget of \\(620\\) validation forward passes is the figure a later comparison has to hold constant across solvers.",
        "The budget of \\(620\\) validation forward passes is the figure Section~\\ref{sec:experiments} holds constant across every solver.",
    )
    body = body.replace(
        "The procedure can return the checkpoint, and an experimental section has to count that outcome rather than replace it.",
        "The procedure can return the checkpoint, and Section~\\ref{sec:experiments} counts that outcome directly rather than replacing it.",
    )
    return body


def build_unified_main(sec3_input: str, sec4_input: str) -> str:
    return f"""\\documentclass[11pt,a4paper]{{article}}
\\usepackage[margin=1in]{{geometry}}
\\usepackage{{amsmath,amssymb,mathtools}}
\\usepackage{{booktabs,array,float,graphicx,enumitem}}
\\usepackage{{tikz}}
\\usetikzlibrary{{positioning,arrows.meta}}
\\usepackage{{algorithm}}
\\usepackage{{algpseudocode}}
\\setlist[enumerate]{{itemsep=0.35em,topsep=0.4em}}
\\setlist[itemize]{{itemsep=0.3em,topsep=0.35em}}
\\algrenewcommand\\algorithmicrequire{{\\textbf{{Input:}}}}
\\algrenewcommand\\algorithmicensure{{\\textbf{{Output:}}}}
\\DeclareMathOperator{{\\Clip}}{{clip}}
\\newcommand{{\\ckpt}}{{\\mathrm{{ckpt}}}}
\\newcommand{{\\evalcost}}{{C_{{\\mathrm{{eval}}}}}}
\\newcommand{{\\Dval}}{{D_{{\\mathrm{{val}}}}}}
\\newcommand{{\\Tsim}}{{T_{{\\mathrm{{sim}}}}}}
\\emergencystretch=1.5em

\\title{{Derivative-Free Calibration of Spiking Neural Network\\\\
Thresholds and Leak\\\\[0.55em]
\\large Proposed Methodology and Experimental Evaluation (Sections 3 \\& 4)}}
\\author{{Feven Issayas, Abel Tesfa, Abenezer Solomon, Dagmawi Kassa,\\\\
Eyasu Getaneh, Tsedeke Techane\\\\[0.3em]
\\small School of Information Technology and Engineering, Addis Ababa University, Addis Ababa, Ethiopia}}
\\date{{}}

% Continue section, figure, and table counters directly after Section 2 (PRISMA review: Fig. 1, Table 1)
\\setcounter{{section}}{{2}}
\\setcounter{{figure}}{{1}}
\\setcounter{{table}}{{1}}

\\begin{{document}}
\\maketitle

{sec3_input}

{sec4_input}

{UNIFIED_BIB}

\\end{{document}}
"""


MERGE_SNIPPET = r"""% ============================================================================
% HOW TO USE THIS OVERLEAF PACKAGE (TWO OPTIONS)
% ============================================================================
%
% OPTION A (Standalone Milestone 2 Overleaf Project — Zero Setup):
%   Upload `Overleaf_Sections_3_4_Submission.zip` directly into Overleaf via:
%   New Project -> Upload Project -> select `Overleaf_Sections_3_4_Submission.zip`.
%   `main.tex` compiles Sections 3 & 4 immediately with continuous numbering
%   (Section 3, Section 4, Fig. 2+, Table 2+) matching your Milestone 1 PRISMA PDF.
%   Share edit access with: beakal.gizachew@aau.edu.et
%
% OPTION B (Merge Directly Into Your Existing Section 2 PRISMA Overleaf Project):
%   1. Upload `section3_methodology.tex`, `section4_experiments.tex`, and the
%      `figures/` folder into your existing PRISMA Overleaf project.
%   2. Ensure these packages/macros are in your preamble:
%        \usepackage{amsmath,amssymb,mathtools,booktabs,array,float,graphicx,enumitem}
%        \usepackage{tikz} \usetikzlibrary{positioning,arrows.meta}
%        \usepackage{algorithm,algpseudocode}
%        \algrenewcommand\algorithmicrequire{\textbf{Input:}}
%        \algrenewcommand\algorithmicensure{\textbf{Output:}}
%        \DeclareMathOperator{\Clip}{clip}
%        \newcommand{\ckpt}{\mathrm{ckpt}}
%        \newcommand{\evalcost}{C_{\mathrm{eval}}}
%        \newcommand{\Dval}{D_{\mathrm{val}}}
%        \newcommand{\Tsim}{T_{\mathrm{sim}}}
%   3. Right after the end of Section 2 (before \begin{thebibliography}), add:
%        \input{section3_methodology}
%        \input{section4_experiments}
%   4. In Section 2 Table 1, update the bottom `Proposed (ours)` row from
%      design-target circles (\circ) to verified checkmarks (\checkmark) for P1--P5.
%   5. Append these three new bibliography entries ([29]--[31]) to your
%      existing \thebibliography (entries [1]--[28] already match our keys):
%
\bibitem[29]{storn1997}
Storn, R., Price, K.: Differential evolution -- a simple and efficient heuristic for global optimization over continuous spaces. Journal of Global Optimization 11(4), 341--359 (1997).

\bibitem[30]{das2011}
Das, S., Suganthan, P.N.: Differential evolution: a survey of the state-of-the-art. IEEE Transactions on Evolutionary Computation 15(1), 4--31 (2011).

\bibitem[31]{kennedy1995}
Kennedy, J., Eberhart, R.: Particle swarm optimization. In: Proc. IEEE International Conference on Neural Networks, vol.~4, pp.~1942--1948 (1995).
"""


def main():
    raise SystemExit(
        "docs/section4_experiments.tex now reports the convolutional DVS128 Gesture "
        "calibration. This generator still reads the fully connected logs in results/dvs "
        "and would overwrite that section, so it does not run."
    )
    summary = build_summary(
        ROOT / "data" / "processed",
        ROOT / "checkpoints",
        ROOT / "results",
        machine_record(),
    )
    fig_dir = ROOT / "figures"
    write_figures(fig_dir, summary)
    DOCS.mkdir(parents=True, exist_ok=True)

    # 1. Standalone Section 4 TeX. The manuscript lives in docs/, so figures are one level up.
    tex_path = DOCS / "section4_experiments.tex"
    allowed = write_tex(tex_path, summary, fig_prefix="../figures")
    found = audit(tex_path, allowed)

    # 2. Save slim JSON summary
    slim = json.loads(json.dumps(summary, default=lambda o: None))
    for block in slim["datasets"].values():
        block.pop("curves", None)
    (ROOT / "results" / "summary.json").write_text(json.dumps(slim, indent=2))

    # 3. Unified Sections 3 + 4 TeX
    sec3_body = extract_section3_body(DOCS / "section3_proposed_methodology.tex")
    sec4_root_body, sec4_root_tokens = write_section4_body(summary, fig_prefix="../figures")
    audit_body(sec4_root_body, sec4_root_tokens)
    unified_root_tex = build_unified_main(
        sec3_body,
        "\\section{Experimental Evaluation}\n\\label{sec:experiments}\n\n" + sec4_root_body,
    )
    unified_path = DOCS / "Proposed_Solution_and_Experimentation_Sections_3_4.tex"
    unified_path.write_text(unified_root_tex)

    # 4. Overleaf package folder & zip (`figures/` relative paths inside the zip)
    pkg_dir = DOCS / "Overleaf_Sections_3_4_Submission"
    if pkg_dir.exists():
        shutil.rmtree(pkg_dir)
    (pkg_dir / "figures").mkdir(parents=True, exist_ok=True)

    sec4_pkg_body, sec4_pkg_tokens = write_section4_body(summary, fig_prefix="figures")
    audit_body(sec4_pkg_body, sec4_pkg_tokens)

    (pkg_dir / "section3_methodology.tex").write_text(sec3_body + "\n")
    (pkg_dir / "section4_experiments.tex").write_text(
        "\\section{Experimental Evaluation}\n\\label{sec:experiments}\n\n" + sec4_pkg_body + "\n"
    )
    (pkg_dir / "main.tex").write_text(
        build_unified_main("\\input{section3_methodology}", "\\input{section4_experiments}")
    )
    (pkg_dir / "merge_into_prisma_project.tex").write_text(MERGE_SNIPPET)

    for fig_file in sorted(fig_dir.glob("*")):
        if fig_file.suffix in {".pdf", ".svg"}:
            shutil.copy2(fig_file, pkg_dir / "figures" / fig_file.name)

    zip_path = DOCS / "Overleaf_Sections_3_4_Submission.zip"
    if zip_path.exists():
        zip_path.unlink()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(pkg_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, file_path.relative_to(pkg_dir))

    print(f"wrote {tex_path} ({len(found)} distinct numerals, all traced to logs)")
    print(f"wrote {unified_path} and {zip_path}")


if __name__ == "__main__":
    main()
