"""Create every result table and figure and most quoted results of the report from the saved result files (report/generated/*.tex)."""
import json
from pathlib import Path
import numpy as np

O = Path("report/generated"); O.mkdir(parents=True, exist_ok=True); J = lambda p: json.load(open(p))
T, V1, V3, R, E, D, X = J("results/test_final.json"), J("results/val_v1.json"), J("results/val_v3.json"), J("results/robustness_test.json"), J("results/error_breakdown.json"), J("results/demo_check.json"), J("results/external_check.json")
P = np.load("results/test_predictions.npz"); C = J("results/error_cases.json"); t = T["results"]; d = T["difference_95ci"]
NAME = dict(zero_shot_siglip="Zero-shot SigLIP2", metadata_rule="Archive rule", text_only="Text only", no_archive="Photo + caption, no archive", standard="Standard (photo + caption + archive)", robust="\\textbf{Robust (proposed)}", mislabel_training_only="Wrong-record training only", removal_training_only="Missing-record training only", three_class="Three-class first design")
f1 = lambda x: f"{x:.1f}"; pm = lambda r: f1(r[0]) if r[1] == 0 else f"{r[0]:.1f}\\,{{\\scriptsize$\\pm${r[1]:.1f}}}"; w = lambda n, s: (O / n).write_text(s + "\n")


def table(name, head, rows, align):
    w(name, "\\begin{tabular}{" + align + "}\n\\toprule\n" + " & ".join(head) + " \\\\\n\\midrule\n" + "\n".join("\\addlinespace" if r is None else " & ".join(r) + " \\\\" for r in rows) + "\n\\bottomrule\n\\end{tabular}")


main = ["zero_shot_siglip", "metadata_rule", "text_only", "no_archive", "standard", "robust"]; abl = ["standard", "removal_training_only", "mislabel_training_only", "robust"]
table("main.tex", ["System", "AUC", "Acc. all", "Acc.@60", "AURC $\\downarrow$", "Decided", "Acc. decided"], [[NAME[k]] + [pm(t[k][m]) for m in ("auc", "acc_all", "acc@60", "aurc", "cited_decided", "cited_acc")] for k in main], "lrrrrrr")
table("conditions.tex", ["System", "Clean", "Wrong caption$^\\ast$", "1 wrong record", "3 wrong records"], [[NAME[k]] + [pm(t[k][m]) for m in ("auc_clean", "auc_wrongcap", "auc_bad1", "auc_bad3")] for k in main], "lrrrr")
table("support.tex", ["System", "Clean", "Wrong caption$^\\ast$", "1 wrong record", "3 wrong records"], [[NAME[k]] + [pm(t[k]["false_support_" + m]) for m in ("clean", "wrongcap", "bad1", "bad3")] for k in main], "lrrrr")
table("ablation.tex", ["Training mix", "AUC, clean (all)", "Records removed", "1 wrong record", "3 wrong records"], [[NAME[k]] + [pm(t[k][m]) for m in ("auc", "auc_removed", "auc_bad1", "auc_bad3")] for k in abl], "lrrrr")
ci = lambda v: f"{v[0]:+.1f} [{v[1]:+.1f}, {v[2]:+.1f}]".replace("-", "$-$")
table("differences.tex", ["AUC difference", "Clean (all)", "Wrong caption$^\\ast$", "1 wrong record", "3 wrong records"], [[l] + [ci(d[k][m]) for m in ("auc", "auc_wrongcap", "auc_bad1", "auc_bad3")] for l, k in (("Robust $-$ standard", "robust - standard"), ("Robust $-$ no archive", "robust - no_archive"), ("Robust $-$ wrong-record only", "robust - mislabel_training_only"), ("Standard $-$ no archive", "standard - no_archive"), ("Robust $-$ text only", "robust - text_only"))], "lrrrr")
v = V1["results"]; table("first_design.tex", ["Validation", "AUC", "Acc.@60", "Decides without evidence (\\%)"], [[l, pm(v[k]["auc"]), pm(v[k]["acc@60"]), pm(v[k]["decided_removed"])] for l, k in (("Archive rule", "metadata_rule"), ("Two classes, confidence threshold", "binary_confidence"), ("Three classes, no missing-record training", "no_evidence_removal"), ("Three classes + missing-record training (first idea)", "full"))], "lrrr")
DEG = dict(clean="Original", mirror="Mirrored", news_banner="News banner added", dark="Dark", crop="Cropped", blur="Blurred", low_quality_jpeg="Low-quality JPEG", blank_photo="Blank photo"); r = R["results"]
table("degraded.tex", ["Query photo", "Robust AUC", "Standard AUC", "No-archive AUC", "Robust decided", "Robust acc. decided"], [[DEG[c], *[pm(r[c][k]["auc"]) for k in ("robust", "standard", "no_archive")], pm(r[c]["robust"]["decided"]), pm(r[c]["robust"]["acc_decided"])] for c in DEG], "lrrrrr")
rows, last = [], None
for b in E["rows"]:
    if last and b["group"] != last: rows.append(None)
    rows.append([b["group"] if b["group"] != last else "", b["name"].replace("-", "--"), f"{b['claims']:,}", f1(b["accuracy_all"]), f1(b["decided"]), "--" if b["accuracy_decided"] is None else f1(b["accuracy_decided"])]); last = b["group"]
table("errors.tex", ["", "", "Claims", "Acc. all", "Decided", "Acc. decided"], rows, "llrrrr")
f = J("results/filter_test.json")["results"]; L = {"standard": "Standard", "standard + rerank": "Standard + re-ranking", "standard + consistency filter": "Standard + consistency filter", "robust": "\\textbf{Robust (proposed)}"}
table("filter.tex", ["System", "Clean (all)", "Wrong caption$^\\ast$", "1 wrong record", "3 wrong records"], [[L[k]] + [pm(f[k][m]) for m in ("auc_all", "auc_wrong_caption", "auc_mislabeled1", "auc_mislabeled3")] for k in L], "lrrrr")

# figures (pgfplots)
COL = dict(robust="cRobust", standard="cStandard", no_archive="cNoarch", metadata_rule="cRule"); MK = dict(robust="*", standard="square*", no_archive="triangle*", metadata_rule="diamond*"); LB = dict(robust="Robust (proposed)", standard="Standard", no_archive="No archive", metadata_rule="Archive rule")
s = "\\begin{tikzpicture}\n\\begin{axis}[report axis,width=.92\\linewidth,height=6.2cm,ymin=15,ymax=95,xmin=-.2,xmax=3.2,xtick={0,1,2,3},xticklabels={Clean archive,Wrong caption$^\\ast$,1 wrong record,3 wrong records},ylabel={AUC (\\%)},legend style={at={(0.5,1.04)},anchor=south,legend columns=4}]\n"
for k in COL:
    s += f"\\addplot[{COL[k]},line width=1.2pt,mark={MK[k]},mark size=2.6pt] coordinates {{" + " ".join(f"({i},{t[k][m][0]})" for i, m in enumerate(("auc_clean", "auc_wrongcap", "auc_bad1", "auc_bad3"))) + f"}};\\addlegendentry{{{LB[k]}}}\n"
for k, p in (("robust", "below"), ("standard", "below left"), ("metadata_rule", "above")): s += f"\\node[font=\\scriptsize,{p}=2pt] at (axis cs:3,{t[k]['auc_bad3'][0]}) {{{f1(t[k]['auc_bad3'][0])}}};\n"
w("fig_conditions.tex", s + "\\end{axis}\n\\end{tikzpicture}")
y = P["y"]; grid = np.arange(.05, 1.001, .05)
def curve(k):
    out = []
    for i in range(5):
        if f"{k}__{i}__conf" not in P: continue
        o = np.argsort(-P[f"{k}__{i}__conf"], kind="stable"); c = np.cumsum((P[f"{k}__{i}__label"] == y)[o]) / np.arange(1, len(y) + 1); out.append([100 * c[int(round(g * len(y))) - 1] for g in grid])
    return np.mean(out, 0)
s = "\\begin{tikzpicture}\n\\begin{axis}[report axis,width=.92\\linewidth,height=6cm,xmin=0,xmax=105,ymin=55,ymax=100,xlabel={Share of claims decided, most confident first (\\%)},ylabel={Accuracy (\\%)},legend style={at={(0.5,1.04)},anchor=south,legend columns=4}]\n"
for k in COL: s += f"\\addplot[{COL[k]},line width=1.2pt,mark={MK[k]},mark size=2.2pt,mark repeat=4,mark phase=2] coordinates {{" + " ".join(f"({100 * g:.0f},{c:.2f})" for g, c in zip(grid, curve(k))) + f"}};\\addlegendentry{{{LB[k]}}}\n"
w("fig_coverage.tex", s + "\\end{axis}\n\\end{tikzpicture}")

# numbers quoted in the text
# averaged robust model on all test claims; the archive rule has confidence only where a record contains the name
ens = np.mean([np.where(P[f"robust__{i}__label"] == 1, P[f"robust__{i}__conf"], 1 - P[f"robust__{i}__conf"]) for i in range(5)], 0); flag = (ens > .5) & (ens >= C["threshold"] - 1e-6) & (P["metadata_rule__0__conf"] > 1e-5)
alarm, found = flag[y == 0].mean(), flag[y == 1].mean(); assert int(flag[y == 0].sum()) == C["wrong_total"] - C["wrong_false_support"]
prec = lambda q: 100 * q * found / (q * found + (1 - q) * alarm); rob, std = t["robust"], t["standard"]; big = X["large_archive_53077"]; small = X["mini_archive_52"]; ok = [x for x in big if x["robust"] != "cannot_verify"]; N = {
    "TestPhotos": f"{T['photos']:,}", "TestClaims": f"{T['examples']:,}", "ValPhotos": f"{V3['photos']:,}", "BadPhotos": f"{T['photos_with_corruptible_archive']:,}", "WrongcapPhotos": f"{T['photos_with_wrong_caption']:,}", "NamedPct": f1(T["claims_named_in_archive_pct"]),
    "RobAuc": f1(rob["auc"][0]), "StdAuc": f1(std["auc"][0]), "NoaAuc": f1(t["no_archive"]["auc"][0]), "TxtAuc": f1(t["text_only"]["auc"][0]), "RuleAuc": f1(t["metadata_rule"]["auc"][0]), "ZeroAuc": f1(t["zero_shot_siglip"]["auc"][0]),
    "RobBad": f1(rob["auc_bad1"][0]), "StdBad": f1(std["auc_bad1"][0]), "NoaBad": f1(t["no_archive"]["auc_bad1"][0]), "RobCap": f1(rob["auc_wrongcap"][0]), "StdCap": f1(std["auc_wrongcap"][0]), "RobThree": f1(rob["auc_bad3"][0]), "StdThree": f1(std["auc_bad3"][0]), "StdClean": f1(std["auc_clean"][0]), "RobClean": f1(rob["auc_clean"][0]),
    "GainBad": f1(d["robust - standard"]["auc_bad1"][0]), "GainCap": f1(d["robust - standard"]["auc_wrongcap"][0]), "CostClean": f1(-d["robust - standard"]["auc"][0]), "ArchGain": f1(d["robust - no_archive"]["auc"][0]), "ThreeLoss": f1(-d["robust - no_archive"]["auc_bad3"][0]), "BadOverNoa": f1(d["robust - no_archive"]["auc_bad1"][0]), "CostSubset": f1(std["auc_clean"][0] - rob["auc_clean"][0]), "RobFs": f1(rob["false_support_bad1"][0]), "StdFs": f1(std["false_support_bad1"][0]), "RuleFs": f1(t["metadata_rule"]["false_support_bad1"][0]), "StdFsClean": f1(std["false_support_clean"][0]), "RobFsClean": f1(rob["false_support_clean"][0]),
    "RobDecided": f1(rob["cited_decided"][0]), "RobCited": f1(rob["cited_acc"][0]), "EnsDecided": f1(C["decided_pct"]), "EnsAcc": f1(C["accuracy_decided"]), "WrongTotal": f"{C['wrong_total']:,}", "WrongSupport": f"{C['wrong_false_support']:,}", "WrongConflict": f"{C['wrong_total'] - C['wrong_false_support']:,}", "BlankDecided": f1(r["blank_photo"]["robust"]["decided"][0]), "BlankAcc": f1(r["blank_photo"]["robust"]["acc_decided"][0]),
    "FiltBad": f1(f["standard + consistency filter"]["auc_mislabeled1"][0]), "FiltCap": f1(f["standard + consistency filter"]["auc_wrong_caption"][0]), "FiltFs": f1(f["standard + consistency filter"]["false_support_mislabeled1"][0]), "FalseAlarm": f1(100 * alarm), "Found": f1(100 * found), "PrecFive": f"{prec(.05):.0f}", "PrecTwenty": f"{prec(.2):.0f}", "LatMedian": f"{D['latency_ms']['total']['median'] / 1000:.1f}", "LatHigh": f"{D['latency_ms']['total']['p95'] / 1000:.1f}", "LoadSec": f"{D['load_seconds']:.0f}", "Rss": f"{D['peak_rss_gb']:.1f}", "Mps": f"{D['mps_driver_gb']:.1f}", "SameVerdict": str(D["same_verdict"]), "Compared": str(D["compared"]), "ConfGap": f"{D['confidence_gap_max']:.3f}",
    "ExtClaims": str(len(big)), "ExtDecided": str(len(ok)), "ExtRight": str(sum(x["robust"] == x["truth"] for x in ok)), "MiniWrong": str(sum(x["truth"] == "conflict" and x["robust"] == "supported" for x in small))}
w("numbers.tex", "\n".join(f"\\newcommand{{\\n{k}}}{{{v}}}" for k, v in N.items())); print(json.dumps(N, indent=0))
