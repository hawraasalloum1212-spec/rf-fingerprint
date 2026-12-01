"""Step 8: aggregate every result over the folds, apply the pre-registered selection rule, write tables and figures.

Reads <out_dir>/results/** and writes results/ in the repository (committed): tables.md, summary.json,
selection.json, figures/*.png. Run it after run_cv.py and run_attack.py (the other steps are optional additions).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from _common import ROOT, setup
from rffa.io import save_json
from rffa.metrics import paired_folds
from rffa.pipeline import out_dir

SIMPLICITY = {"crnn_cos": 2, "spec_cos": 2, "crnn_plda": 3, "spec_plda": 3, "fusion_cos": 4, "fusion_plda": 5}


def load_all(d: Path) -> list:
    return [json.load(open(p)) for p in sorted(d.glob("fold*.json"))] if d.exists() else []


def ms(v):
    v = np.asarray(v, float)
    return f"{100 * np.nanmean(v):.2f} ± {100 * np.nanstd(v):.2f}"


def main():
    args, cfg, log = setup(__doc__, lambda ap: ap.add_argument("--dest", default=str(ROOT / "results")))
    src = out_dir(cfg) / "results"
    dest = Path(args.dest)
    (dest / "figures").mkdir(parents=True, exist_ok=True)
    cv = load_all(src / "cv")
    assert cv, f"no cross-validation results in {src / 'cv'}: run scripts/run_cv.py first"
    att = {r["fold"]: r for r in load_all(src / "attack")}
    folds = [r["fold"] for r in cv]
    m_list = cfg["protocol"]["m_list"]
    out = {"folds": folds, "config_gate": cv[0]["gate"], "candidates": {}, "baselines": {}, "ablations": {}, "attack": {}}
    lines = [f"# Results ({len(folds)} folds: {folds})", "",
             "EER and TAR in percent, mean ± sd over folds. Main = mean of the two week-later protocols (seen and unseen receivers), "
             f"unseen claimed devices against unseen attackers, matched two-session templates, quality check `{cv[0]['gate']}`.", ""]

    # ---- candidates and comparators
    lines += ["## Systems and comparators", "", "| system | packets | main EER | TAR@1%FAR | FAR at the 1% threshold | look-alike FAR at 1% | week/seen-rx EER | week/unseen-rx EER | same-day/seen-rx EER |",
              "|---|---|---|---|---|---|---|---|---|"]
    table = {}
    for group, key in (("candidates", "candidates"), ("baselines", "baselines")):
        names = sorted({n.split("|")[0] for n in cv[0][key] if "|m" in n})
        for name in names:
            for m in m_list:
                k = f"{name}|m{m}"
                rs = [r[key][k] for r in cv if k in r[key]]
                if not rs:
                    continue
                main = [x["main_EER"] for x in rs]
                tar = [x["main_TAR@1%FAR"] for x in rs]
                far = [x["main_FAR@thr1%"] for x in rs]
                look = [np.mean([x["protocols"][p].get("look_alike_FAR", {}).get("0.01", np.nan) for p in x["main_protocols"]]) for x in rs]
                per = {p: [x["protocols"][p]["EER"] for x in rs] for p in rs[0]["protocols"]}
                out[group][k] = {"main_EER": main, "TAR@1%FAR": tar, "FAR_at_thr1%": far, "look_alike_FAR": look,
                                 "per_protocol": per, "boot90": [x.get("main_EER_boot90") for x in rs]}
                table[k] = main
                lines.append(f"| {name} | {m} | {ms(main)} | {ms(tar)} | {ms(far)} | {ms(look)} | {ms(per['week/seen-rx'])} | "
                             f"{ms(per['week/unseen-rx'])} | {ms(per['same-day/seen-rx'])} |")
    w_chosen = [r["baselines"].get("nonml_tuning", {}).get("chosen_w") for r in cv]
    if any(w is not None for w in w_chosen):
        out["nonml_chosen_w"] = w_chosen
        lines += ["", f"`nonml`: the weight w of the CFO distance was tuned on training devices only; chosen per fold: {w_chosen}. "
                      "w = 1000 means CFO only (the spectrum template made the training-device EER worse), so when it is chosen in "
                      "every fold the `nonml` and `nonml_cfo_only` rows are identical by construction."]
    # ---- attack
    if att:
        lines += ["", "## Spectrum-copy attack (accepted at the calibrated 1% FAR threshold, among packets that pass the check)", "",
                  "| system | no attack | shift | shift+exact | shift+band | strongest |", "|---|---|---|---|---|---|"]
        for name in cv[0]["candidates"]:
            name = name.split("|")[0]
            if name in out["attack"] or name not in next(iter(att.values()))["systems"]:
                continue
            lv = {}
            for level in ("no attack", "shift", "shift+exact", "shift+band"):
                lv[level] = [np.mean([a["systems"][name][p][level]["accepted_at_1%FAR_threshold"] for p in ("week/seen-rx", "week/unseen-rx")
                                      if level in a["systems"][name][p]]) for a in att.values()]
            lv["strongest"] = [a["systems"][name]["strongest_accept"] for a in att.values()]
            out["attack"][name] = lv
            lines.append(f"| {name} | " + " | ".join(ms(lv[x]) for x in ("no attack", "shift", "shift+exact", "shift+band", "strongest")) + " |")

    # ---- selection rule (PREREGISTRATION.md section 4)
    sel = cfg["selection"]
    cands = {n.split("|")[0] for n in cv[0]["candidates"]}
    rows = []
    for n in sorted(cands):
        eer1 = float(np.mean(table[f"{n}|m1"]))
        acc = float(np.mean(out["attack"][n]["strongest"])) if n in out["attack"] else float("nan")
        rows.append({"system": n, "main_EER_m1": eer1, "strongest_attack_accept": acc,
                     "eligible": bool(acc <= sel["max_attack_accept"]) if acc == acc else None, "simplicity": SIMPLICITY.get(n, 9)})
    eligible = [r for r in rows if r["eligible"]]
    decision = {"rule": "eligible if the strongest copy attack is accepted at most max_attack_accept of the time; among eligible, lowest "
                        "main EER (1 packet); a simpler eligible system within simpler_margin of the best wins", "settings": sel, "table": rows}
    if eligible:
        best = min(eligible, key=lambda r: r["main_EER_m1"])
        close = [r for r in eligible if r["main_EER_m1"] <= best["main_EER_m1"] + sel["simpler_margin"]]
        chosen = min(close, key=lambda r: (r["simplicity"], r["main_EER_m1"]))
        decision.update({"lowest_EER_eligible": best["system"], "selected": chosen["system"]})
    else:
        decision["selected"] = None
        decision["note"] = "no candidate met the attack bar (or the attack was not run): report this; the lockbox then tests the lowest-EER system"
        decision["fallback"] = min(rows, key=lambda r: r["main_EER_m1"])["system"]
    out["selection"] = decision
    lines += ["", "## Selection (pre-registered rule)", "", "| system | main EER (m=1) | strongest attack accepted | eligible |", "|---|---|---|---|"]
    lines += [f"| {r['system']} | {100 * r['main_EER_m1']:.2f} | {100 * r['strongest_attack_accept']:.1f} | {r['eligible']} |" for r in rows]
    lines += ["", f"**Selected: {decision.get('selected')}**", ""]

    # ---- paired comparisons against the selected system
    ref = decision.get("selected") or decision.get("fallback")
    lines += [f"## Paired fold differences against {ref} (main EER, m=1; negative = the other is lower)", "", "| other | mean diff (points) | folds lower | paired t p |", "|---|---|---|---|"]
    for k, v in {**out["candidates"], **out["baselines"]}.items():
        if k.endswith("|m1") and not k.startswith(ref + "|"):
            pf = paired_folds(table[f"{ref}|m1"], v["main_EER"])
            lines.append(f"| {k[:-3]} | {100 * pf['mean_diff']:+.2f} | {pf['folds_b_lower']}/{pf['n_folds']} | {pf['p_paired_t']:.3f} |")

    # ---- scoring ablations of the selected system
    lines += ["", f"## One-at-a-time ablations of {ref} (change of main EER in points against the final design; positive = worse)", "",
              "| change | packets | mean diff | folds worse | TAR@1%FAR diff |", "|---|---|---|---|---|"]
    for key in cv[0]["ablations"]:
        name, mm, change = key.split("|")
        if name != ref:
            continue
        a = [r["ablations"][key]["main_EER"] for r in cv]
        b = [r["candidates"][f"{name}|{mm}"]["main_EER"] for r in cv]
        ta = [r["ablations"][key]["main_TAR@1%FAR"] for r in cv]
        tb = [r["candidates"][f"{name}|{mm}"]["main_TAR@1%FAR"] for r in cv]
        d = np.asarray(a) - np.asarray(b)
        out["ablations"][key] = {"diff": d.tolist(), "tar_diff": (np.asarray(ta) - np.asarray(tb)).tolist()}
        lines.append(f"| {change} | {mm[1:]} | {100 * d.mean():+.2f} | {int((d > 0).sum())}/{len(d)} | {100 * np.mean(np.asarray(ta) - np.asarray(tb)):+.1f} |")

    # ---- optional steps
    for step, title in (("train_ablation", "Training-recipe ablations"), ("ris", "RIS constraint"), ("edge", "8-bit edge deployment"),
                        ("explain", "Band occlusion")):
        rs = load_all(src / step)
        if rs:
            out[step] = rs
            lines += ["", f"## {title}", "", f"{len(rs)} fold file(s); full numbers in summary.json under `{step}`."]
            if step == "ris":
                conds = list(rs[0]["conditions"])
                lines += ["", f"Main EER of {ref}, one packet. Only the tested packets pass through the RIS; templates and thresholds "
                              "are those set without it. 'all packets' scores every packet; 'packets that pass' scores only those the "
                              "quality check accepts (the others are sent again).", "",
                          f"| condition | all packets | packets that pass | pass rate of the check |", "|---|---|---|---|"]
                for c in conds:
                    wc = [r["conditions"][c][ref].get("with_check", {}).get("EER", np.nan) for r in rs]
                    wc_txt = ms(wc) if np.isfinite(np.asarray(wc, float)).any() else "none pass"
                    lines.append(f"| {c} | {ms([r['conditions'][c][ref]['main_EER'] for r in rs])} | {wc_txt} | "
                                 f"{ms([r['conditions'][c]['pass_rate'] for r in rs])} |")
            if step == "train_ablation":
                lines += ["", "One CRNN (seed 0), each arm retrained without one part of the recipe.", "",
                          "| arm | crnn_plda m=1 main EER | diff vs base (points) | folds worse |", "|---|---|---|---|"]
                for arm in rs[0]["arms"]:
                    v = np.asarray([r["arms"][arm]["crnn_plda|m1"]["main_EER"] for r in rs])
                    b = np.asarray([r["arms"]["base"]["crnn_plda|m1"]["main_EER"] for r in rs])
                    lines.append(f"| {arm} | {ms(v)} | {100 * np.mean(v - b):+.2f} | {int((v > b).sum())}/{len(v)} |")
                # one network against the two of the candidate (same folds, same trials)
                cvf = {r["fold"]: r for r in cv}
                lines += ["", "One CRNN (the base arm, seed 0) against the two CRNNs of the candidate systems (same folds and trials).", "",
                          "| system | packets | 1 CRNN | 2 CRNN | gain of the second network (points) | folds where 2 are better |",
                          "|---|---|---|---|---|---|"]
                one_two = {}
                for sname in ("crnn_cos", "crnn_plda"):
                    for m in m_list:
                        k = f"{sname}|m{m}"
                        pairs = [(r["arms"]["base"][k]["main_EER"], cvf[r["fold"]]["candidates"][k]["main_EER"])
                                 for r in rs if r["fold"] in cvf and k in r["arms"]["base"]]
                        if not pairs:
                            continue
                        one, two = np.asarray(pairs).T
                        one_two[k] = {"one": one.tolist(), "two": two.tolist()}
                        lines.append(f"| {sname} | {m} | {ms(one)} | {ms(two)} | {100 * np.mean(one - two):+.2f} | {int((two < one).sum())}/{len(one)} |")
                out["one_vs_two_crnn"] = one_two
            if step == "edge":
                for r in rs:
                    lines += ["", f"Fold {r['fold']}: dynamic 8-bit quantization of the dense and LSTM layers, CPU, one thread.", "",
                              "| network | MB 32-bit | MB 8-bit | ms/packet 32-bit (1 / batch 256) | ms/packet 8-bit (1 / batch 256) |",
                              "|---|---|---|---|---|"]
                    for n, v in r["networks"].items():
                        lines.append(f"| {n} | {v['MB_fp32']:.2f} | {v['MB_int8']:.2f} | {v['ms_per_packet_fp32_b1']:.2f} / "
                                     f"{v['ms_per_packet_fp32_b256']:.2f} | {v['ms_per_packet_int8_b1']:.2f} / {v['ms_per_packet_int8_b256']:.2f} |")
                    lines += ["", "| system | main EER 32-bit | main EER 8-bit | change (points) | TAR@1%FAR 32-bit | TAR@1%FAR 8-bit |",
                              "|---|---|---|---|---|---|"]
                    for n, v in r["systems"].items():
                        lines.append(f"| {n} | {100 * v['main_EER_fp32']:.2f} | {100 * v['main_EER_int8']:.2f} | "
                                     f"{100 * (v['main_EER_int8'] - v['main_EER_fp32']):+.2f} | {100 * v['TAR@1%FAR_fp32']:.1f} | "
                                     f"{100 * v['TAR@1%FAR_int8']:.1f} |")
            if step == "explain":
                for r in rs:
                    names = list(r["EER_rise"])
                    e = r["bands_mhz"]
                    lines += ["", f"Fold {r['fold']}: rise of the main EER (points, one packet, no quality check) when one band is removed "
                                  "from templates and tested packets. Base EER: " +
                              ", ".join(f"{n} {100 * r['base_EER'][n]:.2f}" for n in names) + ".", "",
                              "| band (MHz) | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
                    for i in range(len(e) - 1):
                        lines.append(f"| {e[i]:+.2f} to {e[i + 1]:+.2f} | " + " | ".join(f"{100 * r['EER_rise'][n][i]:+.2f}" for n in names) + " |")
    # ---- the locked test (written by run_lockbox.py; read only, nothing here is tuned on it)
    lb = load_all(src / "lockbox")
    if lb:
        out["lockbox"] = lockbox_section(lb, out, ref, m_list, lines)
    save_json(out, dest / "summary.json")
    save_json(decision, dest / "selection.json")
    (dest / "tables.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        figures(out, dest / "figures", ref)
    except Exception as e:  # figures are a convenience; never block the tables
        log(f"figures skipped: {e}")
    log(f"selected system: {decision.get('selected')} | tables in {dest / 'tables.md'}")


def lockbox_section(lb: list, out: dict, ref: str, m_list, lines: list) -> dict:
    """Locked-test table and the H4 check of PREREGISTRATION.md (band = development device-bootstrap interval, mean over
    folds of each fold's 5 % and 95 % points, widened by 2 points)."""
    primary = lb[0]["primary"]
    systems = sorted({k.split("|")[0] for k in lb[0]["systems"]}, key=lambda n: (n != primary, n))
    lines += ["", f"## Locked test ({len(lb)} fold run(s), receivers and transmitters outside the development data)", "",
              f"Primary system (pre-registered): `{primary}`. Thresholds re-estimated at the new receivers from known-device "
              "calibration impostors (section 5); 'FAR at dev. threshold' applies the development threshold instead.", "",
              "| system | packets | EER | TAR@1%FAR | FAR at the 1% threshold | FAR at dev. threshold | EER, claimed new transmitters | "
              "EER, claimed ManyTx devices |", "|---|---|---|---|---|---|---|---|"]
    res = {"folds": [r["fold"] for r in lb], "primary": primary, "systems": {}}
    for n in systems:
        for m in m_list:
            k = f"{n}|m{m}"
            rs = [r["systems"][k] for r in lb if k in r["systems"]]
            if not rs:
                continue
            col = lambda f: [f(x) for x in rs]
            v = {"EER": col(lambda x: x["main_EER"]), "TAR@1%FAR": col(lambda x: x["main_TAR@1%FAR"]),
                 "FAR_at_thr1%": col(lambda x: x["main_FAR@thr1%"]),
                 "FAR_at_dev_thr": col(lambda x: x.get("FAR_at_development_threshold", np.nan)),
                 "EER_new_tx": col(lambda x: x["subsets"]["claimed_new_transmitters"].get("EER", np.nan)),
                 "EER_manytx": col(lambda x: x["subsets"]["claimed_manytx_unseen"].get("EER", np.nan))}
            res["systems"][k] = v
            dev_far = ms(v["FAR_at_dev_thr"]) if np.isfinite(np.asarray(v["FAR_at_dev_thr"], float)).any() else "–"
            lines.append(f"| {n} | {m} | {ms(v['EER'])} | {ms(v['TAR@1%FAR'])} | {ms(v['FAR_at_thr1%'])} | {dev_far} | "
                         f"{ms(v['EER_new_tx'])} | {ms(v['EER_manytx'])} |")
    att = [r["attack"]["systems"][primary]["strongest_accept"] for r in lb if primary in r.get("attack", {}).get("systems", {})]
    if att:
        res["strongest_attack_accept"] = att
        dev = f" (development: {ms(out['attack'][primary]['strongest'])})" if primary in out.get("attack", {}) else ""
        lines += ["", f"Strongest spectrum copy accepted by `{primary}` at the re-estimated 1% FAR threshold: {ms(att)}{dev}."]
    # H4
    boot = [b for b in out["candidates"].get(f"{primary}|m1", {}).get("boot90", []) if b]
    if boot:
        lo = float(np.mean([b["p05"] for b in boot])) - 0.02
        hi = float(np.mean([b["p95"] for b in boot])) + 0.02
        e = float(np.mean(res["systems"][f"{primary}|m1"]["EER"]))
        verdict = ("holds" if lo <= e <= hi else "fails: the claims are limited to the ManyTx receivers" if e > hi
                   else "below the band: check for leakage before reporting")
        res["H4"] = {"band": [lo, hi], "locked_EER": e, "verdict": verdict,
                     "complete": len(lb) == len(out["folds"])}
        lines += ["", f"**H4** (PREREGISTRATION.md): locked-test EER of `{primary}` with one packet {100 * e:.2f} %, band "
                      f"{100 * lo:.2f} to {100 * hi:.2f} % → **{verdict}**"
                      + ("" if res["H4"]["complete"] else f" (only {len(lb)} of {len(out['folds'])} fold runs present)") + "."]
    return res


def figures(out, fdir, ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    items = [(k, v["main_EER"]) for k, v in {**out["candidates"], **out["baselines"]}.items() if k.endswith("|m1")]
    items.sort(key=lambda kv: np.mean(kv[1]))
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(items) + 1))
    for i, (k, v) in enumerate(items):
        ax.barh(i, 100 * np.mean(v), color="#4C72B0" if not k.startswith(ref + "|") else "#C44E52", alpha=0.8)
        ax.scatter(100 * np.asarray(v), np.full(len(v), i), color="k", s=10, zorder=3)
    ax.set_yticks(range(len(items)), [k[:-3] for k, _ in items])
    ax.set_xlabel("main EER, one packet (%) — bars: mean, dots: folds")
    fig.tight_layout()
    fig.savefig(fdir / "main_eer.png", dpi=150)
    plt.close(fig)
    if out.get("attack"):
        names = list(out["attack"])
        fig, ax = plt.subplots(figsize=(7, 3.5))
        lv = ["no attack", "shift", "shift+exact", "shift+band"]
        for j, n in enumerate(names):
            ax.plot(lv, [100 * np.mean(out["attack"][n][x]) for x in lv], marker="o", label=n)
        ax.set_ylabel("accepted at 1% FAR threshold (%)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fdir / "attack.png", dpi=150)
        plt.close(fig)
    if out.get("explain"):
        r = out["explain"][0]
        e = np.asarray(r["bands_mhz"])
        mid = (e[:-1] + e[1:]) / 2
        fig, ax = plt.subplots(figsize=(7, 3.5))
        for n, v in r["EER_rise"].items():
            ax.plot(mid, 100 * np.asarray(v), marker="o", ms=3, label=n, lw=2.5 if n == ref else 1)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlabel("removed band, centre (MHz)")
        ax.set_ylabel("rise of main EER (points)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fdir / "band_occlusion.png", dpi=150)
        plt.close(fig)
    if out.get("ris"):
        rs = out["ris"]
        fig, ax = plt.subplots(figsize=(7, 3.5))
        snrs = ["20dB", "10dB", "0dB"]
        for cond in ("none", "shape", "random", "strongest"):
            ax.plot(snrs, [100 * np.mean([r["conditions"][f"{cond}|{s}"][ref]["main_EER"] for r in rs]) for s in snrs], marker="o",
                    label="adaptive (strongest)" if cond == "strongest" else cond)
        ax.set_xlabel("SNR")
        ax.set_ylabel(f"{ref} main EER, all packets (%)")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(fdir / "ris.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
