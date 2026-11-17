"""Build the standalone English LaTeX report for the frozen post-hoc probes.

The source of truth is the two completed results.json files. This builder only
formats recorded values; it does not rerun, tune, or select any experiment.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
EXP = REPO / "experiments/meta_diffusion_officehome_crc"
OFFICE = EXP / "officehome/semantic_bottleneck_probe_v1/results.json"
CIFAR = REPO / "artifacts/cifar_z_bottleneck_probe_v1/results.json"
OUTPUT = EXP / "report/semantic_bottleneck_diagnostic_en.tex"

office = json.loads(OFFICE.read_text(encoding="utf-8"))
cifar = json.loads(CIFAR.read_text(encoding="utf-8"))
assert len(office["rows"]) == 70 and len(cifar["rows"]) == 140
assert office["config"]["ddim_steps"] == cifar["config"]["ddim_steps"] == 50

OLABEL = {
    "source_direct_16": r"Direct $z_S$, 16 Product",
    "source_direct_32": r"Direct $z_S$, 32 Product",
    "source_direct_all": r"Direct $z_S$, all Product",
    "correct_transport_16": r"\textbf{Correct + transport, 16 Product}",
    "correct_transport_all": r"Correct + transport, all Product",
    "target_direct_10": r"Direct $z_T$, 10 Clipart",
    "target_direct_all": r"Direct $z_T$, all Clipart support",
}
CLABEL = {
    "source_direct_16": r"Direct $z_S$, 16 clean",
    "source_direct_32": r"Direct $z_S$, 32 clean",
    "source_direct_300": r"Direct $z_S$, all 300 clean",
    "correct_transport_16": r"\textbf{Correct + transport, 16 clean}",
    "correct_transport_300": r"Correct + transport, all 300 clean",
    "target_direct_20": r"Direct $z_T$, 20 blurred",
    "target_direct_200": r"Direct $z_T$, 200 blurred",
}
OORDER = ["source_direct_16", "source_direct_32", "source_direct_all",
          "correct_transport_16", "correct_transport_all",
          "target_direct_10", "target_direct_all"]
CORDER = ["source_direct_16", "source_direct_32", "source_direct_300",
          "correct_transport_16", "correct_transport_300",
          "target_direct_20", "target_direct_200"]
OSHORT = dict(zip(OORDER, ("S16", "S32", "Sall", "CT16", "CTall", "T10", "Tall")))
CSHORT = dict(zip(CORDER, ("S16", "S32", "Sall", "CT16", "CTall", "T20", "T200")))


def esc(value: object) -> str:
    return str(value).replace("_", r"\_").replace("&", r"\&").replace("%", r"\%")


def point(summary: dict, key: str) -> float:
    return float(summary[key]["mean"])


def interval(summary: dict, key: str) -> tuple[float, float]:
    d = summary[key]
    return (float(d["ci_lo"]), float(d["ci_hi"])) if "ci_lo" in d else tuple(map(float, d["ci95"]))


def statistic(summary: dict, key: str, scale: float, digits: int) -> str:
    m = point(summary, key) * scale
    lo, hi = interval(summary, key)
    return f"{m:.{digits}f} [{lo * scale:.{digits}f}, {hi * scale:.{digits}f}]"


lines: list[str] = []


def add(*items: str):
    lines.extend(items)


def table(headers: list[str], rows: list[list[str]], align: str | None = None,
          resize: bool = True):
    align = align or ("l" + "r" * (len(headers) - 1))
    add(r"\begin{center}", r"\scriptsize")
    if resize:
        add(r"\resizebox{\linewidth}{!}{%")
    add(r"\begin{tabular}{" + align + "}", r"\toprule",
        " & ".join(headers) + r" \\", r"\midrule")
    for row in rows:
        add(" & ".join(row) + r" \\")
    add(r"\bottomrule", r"\end{tabular}")
    if resize:
        add("}")
    add(r"\end{center}")


def abs_rows(data: dict, order: list[str], labels: dict, office_mode: bool):
    gen = data["summary"]["generation"]
    rows = []
    for route in order:
        s = gen[route]
        row = [labels[route], f"{100 * point(s, 'semantic_fraction'):.2f}",
               f"{point(s, 'sw'):.5f}", f"{point(s, 'mmd'):.5f}"]
        if office_mode:
            row.append(f"{100 * point(s, 'clipart_share'):.1f}")
            row.append(f"{point(s, 'feature_diversity'):.3f}")
        rows.append(row)
    return rows


def retrieval_rows(data: dict, entries: list[tuple[str, str]]):
    s = data["summary"]["retrieval"]
    result = []
    for key, label in entries:
        d = s[key]
        result.append([label, str(d["n_classes"]),
                       f"{100 * d['top1_l2_mean' if 'top1_l2_mean' in d else 'top1_l2']:.1f}",
                       f"{100 * d['top1_cosine_mean' if 'top1_cosine_mean' in d else 'top1_cosine']:.1f}",
                       f"{d['l2_margin_mean' if 'l2_margin_mean' in d else 'margin']:.4f}"])
    return result


def paired_rows(data: dict, labels: dict, office_mode: bool):
    rows = []
    short = OSHORT if office_mode else CSHORT
    for name, s in data["summary"]["paired_comparisons"].items():
        after, before = name.split("_vs_")
        skey = "semantic_gain_after_minus_before" if office_mode else "semantic_after_minus_before"
        dkey = "sw_gain_before_minus_after" if office_mode else "sw_before_minus_after"
        sm = point(s, skey) * 100
        slo, shi = interval(s, skey)
        dm = point(s, dkey)
        dlo, dhi = interval(s, dkey)
        sstar = r"$^{*}$" if slo > 0 or shi < 0 else ""
        dstar = r"$^{*}$" if dlo > 0 or dhi < 0 else ""
        rows.append([short[after] + " vs. " + short[before],
                     f"{sm:+.2f}{sstar} [{100*slo:+.2f}, {100*shi:+.2f}]",
                     f"{dm:+.5f}{dstar} [{dlo:+.5f}, {dhi:+.5f}]"])
    return rows


def per_class_rows(data: dict, order: list[str], metric: str, scale: float,
                   digits: int, office_mode: bool):
    by = {(r["class"], r["route"]): r for r in data["rows"]}
    classes = data["config"]["classes"]
    result = []
    for cls in classes:
        first = by[(cls, order[0])]
        name = cls if office_mode else first["name"]
        result.append([esc(name)] + [f"{scale * by[(cls, route)][metric]:.{digits}f}"
                                      for route in order])
    return result


add(r"\documentclass[11pt]{article}",
    r"\usepackage[margin=0.78in]{geometry}",
    r"\usepackage[T1]{fontenc}",
    r"\usepackage{lmodern,booktabs,array,graphicx,hyperref}",
    r"\usepackage{amsmath,amssymb}",
    r"\hypersetup{colorlinks=true,linkcolor=blue,urlcolor=blue}",
    r"\setlength{\parskip}{0.35em}",
    r"\setlength{\parindent}{0pt}",
    r"\title{Where Is Object Identity Lost?\\\large Frozen-Checkpoint Post-hoc Diagnostics on Office-Home and CIFAR-100}",
    r"\author{Meta-diffusion mechanism analysis}",
    r"\date{23 September 2026}",
    r"\begin{document}", r"\maketitle",
    r"\begin{abstract}",
    r"We probe whether requested-object identity is lost in the set encoder, during learned transport, or because the diffusion generator uses task coordinates mainly for non-semantic variation. We use frozen 50,000-step EMA FiLM-plus-linear-transport checkpoints, disjoint evaluation queries, paired initial sampling noise, and independent held-out support-set retrieval. Correct + transport is an inference route within each checkpoint, not a separate checkpoint. On Office-Home, 16-image Product z-space retrieval is 91.0\%, yet correct + transport identifies the requested object in only 1.25\% of generated images; direct generation from all available Clipart support reaches 1.56\%. CIFAR shows the same broad dissociation, although its semantic instrument has a low real-image ceiling. These are exploratory diagnostics, not a replacement for the prespecified experimental report.",
    r"\end{abstract}",
    r"\textbf{Reading the tables.} Identity and domain fractions are higher-is-better; sliced Wasserstein (SW) and energy MMD are lower-is-better. In a paired comparison ``B vs. A'', $\Delta_{\rm id}=\operatorname{id}(B)-\operatorname{id}(A)$ in percentage points and $\Delta_{\rm SW}=\operatorname{SW}(A)-\operatorname{SW}(B)$. Thus a positive delta favours B. A star marks an unadjusted 10,000-resample class-bootstrap 95\% interval excluding zero; exploratory multiplicity is not adjusted.",
    r"\section{Scope, checkpoints, and safeguards}",
    r"The Office-Home run reuses the validation-selected, effective-batch-64, step-50,000 EMA checkpoint. Its 10 held-out classes were never used for checkpoint choice or baseline tuning. The CIFAR comparison reuses the frozen step-50,000 EMA \texttt{a8\_film\_linear\_step50000.pt}. ``FiLM + linear transport'' names each model architecture; \textbf{correct + transport} means encode the correct source class and apply its learned transport, with no target-time refinement. Direct $z_S$ skips transport; direct $z_T$ encodes target-domain images and skips transport. No route here updates model parameters. The report records one fixed post-hoc support choice per class for generation, not the eight-repeat formal Office evaluation; its absolute values must not be mixed with the prespecified result matrix.",
    r"Office generation uses 96 samples per class and route, CIFAR 64; both use DDIM-50 with $\eta=0$ and the same initial-noise stream across paired routes. The Office target reference is the frozen 20-image Clipart query set per class, disjoint from all direct-target supports. The CIFAR post-hoc target pool is repartitioned into 200 oracle-support images and 50 evaluation images per class; all routes use those same 50 evaluation images. The CIFAR 200-image oracle is \emph{not} a protocol-compliant original 20-shot benchmark arm.")

add(r"\section{D1. Independent held-out retrieval directly in z-space}",
    r"For each repeat, two disjoint same-class image sets were encoded independently. We matched the first set against all second sets by raw 16-dimensional Euclidean distance (primary) and cosine similarity (secondary), without any learned retrieval head. The chance rate is $1/C$, where $C$ is the number of eligible classes in that row. Each row averages 20 independently randomized repetitions. A positive L2 margin means the nearest wrong class is farther than the matching class on average.")
table(["Office-Home pairing", "$C$", r"L2 top-1 (\%)", r"Cosine top-1 (\%)", "L2 margin"],
      retrieval_rows(office, [("Product_10", "Product 10/10"),
                              ("Product_16", "Product 16/16"),
                              ("Clipart_10", "Clipart 10/10"),
                              ("Clipart_16", "Clipart 16/16"),
                              ("Product_to_Clipart_10", "Product 10 to Clipart 10")]))
add(r"Product 16/16 retrieves 91.0\% across all 10 classes, so the encoder has substantial within-Product class signal. Clipart 10/10 retrieves 62.0\% across 10 classes; Clipart 16/16 reaches 86.7\% but only 6 classes have enough disjoint frozen Clipart supports, so these two Clipart rows are not a controlled support-size comparison. Raw cross-domain Product-to-Clipart matching is only 18.0\% against 10\% chance. The coordinate retains some object information but is not naturally domain-aligned.")

add(r"\section{D2. Direct generation from source \texorpdfstring{$z_S$}{zS} and the correct-transport reference}",
    r"The Product source set sizes are 16, 32, and all available images. Where the frozen Product support pool has fewer than 32 images, the 32/all diagnostic adds frozen Product query images; it never adds Clipart evaluation queries. The 16-image correct + transport row is the no-refinement main inference route. All cells generate from the same initial noise.")
table(["Office-Home route", r"Identity (\%)", "DINO-SW", "DINO-MMD", r"Clipart (\%)", "DINO diversity"],
      abs_rows(office, OORDER[:5], OLABEL, True))
add(r"Increasing the number of Product images supplied to direct $z_S$ changes requested-object identity only from 0.94\% to 1.15\%. Correct + transport (16 Product) yields 1.25\%, while improving Clipart share from 65.3\% to 89.5\% and DINO-SW from 0.04108 to 0.03859 relative to direct $z_S$ (16). The paired SW gain for correct + transport is 0.00249, with 95\% class-bootstrap interval [0.00202, 0.00293]; its identity gain is only 0.31 percentage points, interval [-0.73, 1.35]. This supports domain/distributional alignment, not reliable object-identity transfer.")

add(r"\section{D3. Target-coordinate oracle without transport}",
    r"To test whether the learned coordinate and generator can represent a held-out object without transport error, we generated directly from $z_T$ encoded from 10 and from all available non-query Clipart supports. Their reference remains the same 20 disjoint Clipart queries per class.")
table(["Office-Home route", r"Identity (\%)", "DINO-SW", "DINO-MMD", r"Clipart (\%)", "DINO diversity"],
      abs_rows(office, OORDER[3:], OLABEL, True))
add(r"The direct all-Clipart oracle identifies the requested object in 1.56\% of samples, compared with 1.25\% for correct + transport (16); the paired identity difference is +0.31 percentage points with interval [-0.63, 1.35]. The corresponding SW values, 0.03878 and 0.03859, are close. The frozen 65-way CLIP instrument identifies the real Clipart queries of these 10 classes with mean 52.0\% accuracy (65-way chance 1.54\%); its imperfect ceiling limits the absolute reading, but both generated rates are near chance and far below real-image performance. The five-class same-noise grid below illustrates route-dependent appearance shifts while requested-class shape remains poorly differentiated.",
    r"\begin{center}",
    r"\includegraphics[width=\linewidth]{../officehome/semantic_bottleneck_probe_v1/generation_grid.png}",
    r"\small Figure 1. Frozen real Product and Clipart references followed by same-noise generations. One sample per cell is illustrative; all reported metrics use 96 samples per cell.",
    r"\end{center}")

add(r"\section{D4. Matching CIFAR-100 diagnostic}",
    r"The CIFAR clean-to-Gaussian-blur counterpart covers all 20 held-out fine classes. For the large-target oracle, 20 original support images plus 180 images drawn from the former target-query pool form 200 blurred supports; the remaining 50 images are held out as a common evaluation set for every route. Thus target-direct 200 is a post-hoc representational upper-bound probe, not the original benchmark's 20-shot arm. Source support sizes are 16, 32, and all 300 clean images. CIFAR identity uses a separately trained 20-way real-image classifier as an instrument, never to tune the generator; it scores 29.6\% on its own held-out blurred images and 28.3\% on these 50 real target-evaluation images per class (chance 5\%). CIFAR feature-SW uses this instrument's features and is not numerically comparable to Office DINO-SW.")
table(["CIFAR pairing", "$C$", r"L2 top-1 (\%)", r"Cosine top-1 (\%)", "L2 margin"],
      retrieval_rows(cifar, [("clean_10", "Clean 10/10"),
                             ("clean_16", "Clean 16/16"),
                             ("blurred_10", "Blurred 10/10"),
                             ("blurred_16", "Blurred 16/16"),
                             ("clean_to_blurred_10", "Clean 10 to blurred 10")]))
table(["CIFAR route", r"Identity (\%)", "Feature-SW", "Feature-MMD"],
      abs_rows(cifar, CORDER, CLABEL, False))
add(r"CIFAR within-domain retrieval is above chance (clean 16/16: 45.3\%; blurred 16/16: 42.3\%) but weaker than Office Product. Correct + transport (16) yields 10.23\% identity, direct source 16 yields 11.48\%, and direct target 200 yields 9.69\%. The paired class-bootstrap intervals for both the transport-versus-source and 200-versus-20 target-identity contrasts include zero. More target supports do not reliably rescue requested-class generation here either.")

add(r"\section{Mechanistic conclusion and limits}",
    r"The experiments reject a simple claim that the set encoder erases \emph{all} task identity: independent z-space support retrieval is well above chance in both datasets. Raw source-to-target coordinates are poorly aligned, and transport changes the rendered domain/appearance. However, transport error alone cannot explain the low requested-object identity, because an oracle target coordinate fed directly to the same generator does not recover it. The generator responds to z in pixel space---between-class same-noise image differences correlate with z-distance---yet this response need not carry the requested semantic identity. The strongest supported diagnosis is a downstream semantic bottleneck at the coordinate-to-generation interface, possibly compounded by incomplete semantic encoding; these tests cannot uniquely assign responsibility to the encoder or denoiser. The Office 65-way text classifier and CIFAR 20-way trained classifier have different, imperfect real-image ceilings, so their raw percentages cannot be compared across datasets as if measured on one scale.",
    r"Only one frozen checkpoint per dataset, one source-set realization per class for generation, and one shared DDIM noise stream were used. Bootstrap units are held-out classes (10 Office, 20 CIFAR), not generated images. Bootstrap stars below are exploratory and uncorrected for multiple comparisons. This report does not revise or replace the planned Office-Home/CRC report.")

add(r"\appendix", r"\section{Complete aggregate absolute results and uncertainty}",
    r"The following intervals are 95\% class-bootstrap percentile intervals around class-mean route metrics. Per-class values appear in Appendix~\ref{app:class}.")
for title, data, order, labels, is_office in (("Office-Home", office, OORDER, OLABEL, True),
                                              ("CIFAR-100", cifar, CORDER, CLABEL, False)):
    add(r"\subsection{" + title + "}")
    body = []
    for route in order:
        g = data["summary"]["generation"][route]
        row = [labels[route], statistic(g, "semantic_fraction", 100, 2),
               statistic(g, "sw", 1, 5), f"{point(g, 'mmd'):.5f}"]
        if is_office:
            row.append(f"{100*point(g, 'clipart_share'):.1f}")
        body.append(row)
    heads = ["Route", r"Identity (\%) [95\% CI]", r"SW [95\% CI]", "MMD mean"]
    if is_office:
        heads.append(r"Clipart (\%) mean")
    table(heads, body)
    add(r"All MMD and, for Office, Clipart-share class-bootstrap intervals are retained in the companion machine-readable results JSON. The body tables above report their absolute route means without omitting any route.")

add(r"\section{Complete script-defined paired post-hoc contrasts}",
    r"S16, S32, Sall, CT16, CTall, T10/T20, and Tall/T200 denote the direct-source, correct-plus-transport, and direct-target routes in the body tables. For ``B vs. A'', positive identity and positive SW gain both favour B. $^{*}$ denotes a 95\% class-bootstrap interval strictly excluding zero; no family-wise multiplicity adjustment was applied.")
add(r"\subsection{Office-Home}")
table(["B vs. A", r"$\Delta_{\rm id}$ (pp) [95\% CI]", r"$\Delta_{\rm SW}$ [95\% CI]"],
      paired_rows(office, OLABEL, True))
add(r"\subsection{CIFAR-100}")
table(["B vs. A", r"$\Delta_{\rm id}$ (pp) [95\% CI]", r"$\Delta_{\rm SW}$ [95\% CI]"],
      paired_rows(cifar, CLABEL, False))

add(r"\clearpage", r"\section{Per-class absolute values}\label{app:class}",
    r"Columns S16, S32, Sall, CT16, CTall, T10/T20, and Tall/T200 correspond to the direct-source, correct-plus-transport, and direct-target routes in the body tables. Values are absolute, not effects. Complete per-class MMD, domain fractions, coordinates, and support/query provenance are in the companion JSON files.")
for title, data, order, is_office in (("Office-Home", office, OORDER, True),
                                      ("CIFAR-100", cifar, CORDER, False)):
    add(r"\subsection{" + title + "}")
    heads = ["Class", "S16", "S32", "Sall", "CT16", "CTall",
             "T10" if is_office else "T20", "Tall" if is_office else "T200"]
    add(r"\begin{minipage}{\linewidth}", r"\textbf{Requested-class identity (\%).}")
    table(heads, per_class_rows(data, order, "semantic_fraction", 100, 2, is_office))
    add(r"\end{minipage}\par\medskip")
    add(r"\begin{minipage}{\linewidth}", r"\textbf{Feature-space sliced Wasserstein (lower is better).}")
    table(heads, per_class_rows(data, order, "sw", 1, 5, is_office))
    add(r"\end{minipage}\par\medskip")

add(r"\section{Same-noise between-class coordinate sensitivity}",
    r"For each route, the first eight generated samples per class use the same initial noise. Pixel MAE is averaged across all class pairs. The correlation compares each pair's z-distance with its pixel MAE; it measures conditioning sensitivity, not semantic correctness. Office z-distance means are also recorded in its results JSON.")
for title, data, order, labels in (("Office-Home", office, OORDER, OLABEL),
                                   ("CIFAR-100", cifar, CORDER, CLABEL)):
    add(r"\subsection{" + title + "}")
    ss = data["summary"]["same_noise_sensitivity"]
    body = []
    for route in order:
        d = ss[route]
        mae = d.get("same_noise_between_class_pixel_mae_mean",
                    d.get("same_noise_between_class_pixel_mae"))
        corr = d["z_to_pixel_distance_correlation"]
        body.append([labels[route], f"{mae:.4f}", f"{corr:.3f}" if corr is not None else "N/A"])
    table(["Route", "Pairwise pixel MAE", "z-distance/MAE correlation"], body)

add(r"\section{Reproducibility and source artifacts}",
    r"Office EMA SHA-256:\par\noindent\texttt{" + office["config"]["checkpoint_sha256"] + r"}. The Office manifest hash, exact checkpoint path, and all run settings are in \nolinkurl{../officehome/semantic_bottleneck_probe_v1/config.json}. The frozen full Office results, per-class rows, 70 snapshot tensors, and figure are in \nolinkurl{../officehome/semantic_bottleneck_probe_v1/}. The corresponding CIFAR results, per-class rows, and 140 snapshot tensors are in \nolinkurl{../../../artifacts/cifar_z_bottleneck_probe_v1/}. Generation and retrieval code is in \nolinkurl{../scripts/probe_office_z_bottlenecks.py} and \nolinkurl{../../../scripts/probe_cifar_z_bottlenecks.py}. This report is generated only from the two completed \texttt{results.json} files by \nolinkurl{../scripts/build_semantic_bottleneck_diagnostic.py}.",
    r"\end{document}")

OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(OUTPUT)
