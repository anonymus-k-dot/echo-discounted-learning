"""Build the two venue copies from the locked Plan 27 evidence. No network or training."""
import csv
import hashlib
import json
import re
from pathlib import Path
from statistics import median
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / "output" / "submission"
NAME = "Shaik Mohammed Navab Alisha"
EMAIL = "skmdnavabalisha@gmail.com"
ORCID = "0009-0006-9225-6549"
AFFIL = "Independent Researcher, Hyderabad, Telangana, India"
TITLE = "Echo-discounted learning for modular addition with held-out operand pairs"
REPO = "https://github.com/anonymus-k-dot/echo-discounted-learning/tree/457747b4815c4567e921434268018d55ac9240f4"
WORDS = "Delayed generalization, grokking, gradient history, neural network optimization, modular arithmetic"
ABSTRACT = {
    "Purpose": "A network can memorize training examples long before it learns a rule that generalizes. This study asks whether a separate gradient history for each example helps a network generalize to unseen operand pairs in modular addition.",
    "Methods": "Echo-discounted learning (EDL) evaluates each gradient at weights shifted by a decayed sum of that example's earlier gradients. Twelve training rules were compared on addition modulo 97 using a shared-embedding neural network. Both orders of each operand pair were assigned to the same partition. Two development seeds determined the settings for eight paired confirmation seeds.",
    "Results": "Full EDL reached three consecutive 99% validation checks on five seeds. Three retained at least 99% accuracy on validation and test 200 updates later. No comparator qualified. At 1,000 updates, full EDL achieved 59.92% median validation accuracy, compared with 1.86% for the strongest alternative at that checkpoint. Median elapsed time was 24.69 seconds for full EDL and 1.08 seconds for ordinary gradient descent.",
    "Conclusion": "Full EDL improved validation accuracy per update in this setting. Neither the prespecified reliability criterion nor the compressed method's efficiency criterion was met. The study could not establish a speedup at equal accuracy."
}
LABELS = {"SGD":"SGD", "LS":"Smoothed SGD", "EMA":"EMA", "SAM":"SAM",
          "individual":"1-SAM", "fresh":"Fresh", "previous":"Previous", "shared":"Shared",
          "full":"Full EDL", "LS400":"Switch only", "exact400":"Exact window", "B1":"B1 window"}
SEEDS = range(27101, 27109)


def archive(file, items):
    with ZipFile(file, "w") as z:
        for name, data in items.items():
            info = ZipInfo(name, (2027, 1, 2, 0, 0, 0))
            info.external_attr = 0o644 << 16
            z.writestr(info, data, compress_type=ZIP_DEFLATED)
    with ZipFile(file) as z:
        assert z.testzip() is None and set(z.namelist()) == set(items)


def figure(data, path):
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.45))
    fig.subplots_adjust(left=.164, right=.996, top=.84, bottom=.02, wspace=.07)
    for panel, field, title in zip(axes, ("val1000","final_val"),
                                   ("(a)  After 1,000 updates","(b)  At the final check")):
        panel.set_title(title, fontsize=10, fontweight="bold", loc="left", pad=8)
        panel.set(xlim=(-.5,7.5), ylim=(11.5,-.5))
        panel.spines[:].set_visible(False)
        panel.xaxis.tick_top()
        panel.tick_params(length=0, pad=3)
        panel.set_xticks(range(8), [str(s)[-2:] for s in SEEDS], fontsize=9)
        panel.set_yticks([])
        panel.axhline(8.5, lw=1, color="#364653")
        for i, key in enumerate(LABELS):
            for j, r in enumerate(data[key]):
                v = int(r[field])/37.64
                color = "#154e53" if v >= 90 else "#28646b" if v >= 70 else "#b4d7d6" if v >= 40 else "#d5e6e6" if v >= 10 else "#eff3f6"
                panel.add_patch(plt.Rectangle((j-.49,i-.48), .98,.96, color=color,lw=0))
                if field=="final_val" and r["good"]=="True":
                    panel.add_patch(plt.Rectangle((j-.46,i-.43),.92,.86,fill=False,ec="#ffc76b",lw=1.6))
                panel.text(j,i,f"{v:.1f}",va="center",ha="center",fontsize=8.1,
                           color="white" if v>=70 else "#142535")
    axes[0].set_yticks(range(12), LABELS.values(), fontsize=8.3)
    fig.savefig(path,metadata={"CreationDate":None,"Title":"Validation accuracy by seed","Author":NAME})
    plt.close(fig)


def table(rows):
    return "\n".join(" & ".join(map(str, row))+r"\\" for row in rows)


def pct(count):
    return f"{float(count)/37.64:.2f}"


def records():
    file, = (ROOT/"results/final").glob("*s27101-8.csv")
    with file.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    summary = json.loads(file.with_suffix(".json").read_text(encoding="utf-8"))
    assert len(rows) == 152 and not summary["history"] and not summary["efficiency"]
    assert not any(r["failure"] for r in rows)
    data = {k: sorted([r for r in rows if r["phase"]=="test" and r["method"]==k],
                      key=lambda r: int(r["seed"])) for k in LABELS}
    costs, seeds, dev = [], [], []
    for key, group in data.items():
        assert [int(r["seed"]) for r in group] == list(SEEDS)
        def mid(k):
            return median(float(r[k]) for r in group)
        if key != "full":
            assert not any(r["hit"] for r in group)
        costs.append([LABELS[key],f"{mid('fit'):,.0f}",pct(mid("val1000")),pct(mid("final_val")),
                      f"{mid('time1000'):.2f}",f"{mid('TF1000'):.3f}",f"{mid('peak_MiB'):,.1f}"])
    for r in data["full"]:
        result = "Retained" if r["good"]=="True" else ("Failed test" if r["test"] else "Miss")
        seeds.append([r["seed"],f"{int(r['hit']):,}" if r["hit"] else "---",f"{int(r['end_step']):,}",
                      pct(r["final_val"]),pct(r["test"]) if r["test"] else "---",result])
    assert sum(bool(r["hit"]) for r in data["full"]) == 5
    assert sum(r["good"]=="True" for r in data["full"]) == 3
    for key in ("full","SAM","individual","shared","previous","fresh","EMA","LS"):
        v = summary["chosen"][key]
        runs = [r for r in rows if r["phase"]=="dev" and r["method"]==key and float(r["value"])==v]
        assert [r["seed"] for r in runs] == ["27001","27002"]
        dev.append([LABELS[key],f"{v:g}",*[pct(r["final_val"]) for r in runs]])
    return data, {"SEEDS":table(seeds),"DEV":table(dev),"COST":table(costs)}, file


def render(src, fields):
    out = re.sub(r"@@([A-Z]+)@@",lambda m: fields[m[1]],src)
    assert "@@" not in out
    return out


def main():
    data, tables, file = records()
    common = dict(TITLE=TITLE,AUTHOR=NAME,AFFIL=AFFIL,EMAIL=EMAIL,ORCID=ORCID,**tables)
    template = (HERE/"manuscript.tex").read_text(encoding="utf-8")
    abstract = " ".join(ABSTRACT.values())
    assert 150 <= len(abstract.split()) <= 250 and len(abstract)<1920
    for name in ("arxiv", "journal"):
        folder = OUT/name
        folder.mkdir(parents=True,exist_ok=True)
        journal = name=="journal"
        raw = "\n\n".join(r"\noindent\textbf{"+k+".} "+v for k,v in ABSTRACT.items()) if journal else abstract
        availability = (r"The training code, split generator, protocol, raw logs and scored results are available in the "
                        r"\href{"+REPO+r"}{public EDL repository at revision \texttt{457747b}}.")
        if journal:
            availability += " Online Resource 1 also supplies the primary study files."
        fields = dict(**common,ABSTRACT=raw.replace("%",r"\%"),AVAILABILITY=availability,
                      CONTACT="Corresponding author: " if journal else "",
                      KEYWORDS=(r"\noindent\textbf{Keywords.} "+WORDS if journal else ""),
                      SUPPLEMENT=(r"\section*{Supplementary information}"+"\n"+r"\noindent\textbf{Online Resource 1.} "
                                  "Executable comparison and analysis code, recorded protocol, raw trajectories, "
                                  "individual run outcomes and summary statistics for grouped addition." if journal else ""))
        tex = folder/"main.tex"
        tex.write_text(render(template,fields),encoding="ascii")
        fig = folder/"Fig1.pdf"
        figure(data,fig)
        archive(folder/("SN-Computer-Science-source.zip" if journal else "arXiv-source.zip"),
                {x.name:x.read_bytes() for x in (tex,fig)})
        meta = [TITLE,NAME,AFFIL,"ORCID "+ORCID,EMAIL,"",("Original Research" if journal else "Primary category: cs.LG"),
                "",("Keywords: "+WORDS if journal else "Comments: Code and run data at "+REPO),"",
                "Abstract","",("\n\n".join(k+". "+v for k,v in ABSTRACT.items()) if journal else abstract)]
        (folder/"metadata.txt").write_text("\n".join(meta)+"\n",encoding="utf-8")
    (OUT/"journal"/"cover-letter.tex").write_text(render((HERE/"letter.tex").read_text(encoding="utf-8"),common),encoding="ascii")
    # Only the named, publicly archived experiment belongs in Online Resource 1.
    paths = ["LICENSE","requirements.txt","docs/24_comparison.md"]
    paths += ["experiments/"+n+".py" for n in ("final_compare","analyze_final","test_final_compare",
                                              "factor_grok","layer_grok","window_grok")]
    paths += [f"src/{n}.py" for n in ("models","data","loo_toy")]
    paths += [file.with_suffix(ext).relative_to(ROOT).as_posix() for ext in (".jsonl",".json",".csv")]
    items = {p:(ROOT/p).read_bytes() for p in paths}
    header = f"{TITLE}\nSN Computer Science | Online Resource 1\n{NAME}\n{AFFIL}\n{EMAIL}\n\n"
    readme = header+"""The grouped addition study uses generated inputs. No outside data are required.
The raw JSONL header includes the study protocol and the development grid.
The CSV has one row per scored run. Validation and test counts use denominator 3764.
Empty test cells mean the test split was not scored. The JSON summarizes decisions.

Use Python 3.11 with the dependencies in requirements.txt. From the extracted root:
python -B experiments/test_final_compare.py
python -B experiments/analyze_final.py

Optional training replay on CUDA, in PowerShell:
$env:CUBLAS_WORKSPACE_CONFIG = ':4096:8'
python -B experiments/final_compare.py --tag replay1
python -B experiments/analyze_final.py --tag replay1 --export

The included study note links to ancillary material in the complete repository:
"""+REPO+"\n\nSHA-256 checksums\n"+"\n".join(hashlib.sha256(v).hexdigest()+"  "+p for p,v in items.items())
    archive(OUT/"journal"/"ESM_1.zip",{"README.txt":readme.encode(),**items})
    print("Abstract:",len(abstract.split()),"words.",len(items),"study files.")


if __name__=="__main__":
    main()
