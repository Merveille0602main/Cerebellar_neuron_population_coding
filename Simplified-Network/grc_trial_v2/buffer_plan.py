"""Budget folded parallel-fiber lengths for the full-v2 feedback and replay split.

n is the last required PF segment (1-based), or 0 for AA-only cells. K is
the *total* PF length retained in active CVs, including n. The active buffer
is K-n; the 14 non-PF GrC CVs are outside K. A proposed K below n cannot be
used and leaves the group at its 64-CV reference. In particular an invalid
uniform length must not erase connections or reduce the cell denominator.

Examples:
  python -B buffer_plan.py --keep 21
  python -B buffer_plan.py --keep 0 3 3 3 6 6 6 9 9 9 13 13 13 13
  python -B buffer_plan.py --buffer 8 --cut

Counts are structural only. Each distinct K and load needs a numerical test
on that geometry. A shorter passing K does not prove longer Ks pass. For a
given n compare the same required PF sites and AA detector across K, without
adding newly available buffer sites to the primary endpoint. A robust minimum
may require a continuously passing suffix of the tested integer lengths.
Missing lengths are unknown. Freeze choices before independent validation.
"""
import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

SOURCE = Path(__file__).resolve().parent / "results" / "pf_split_cells.csv"
NON_PF, FULL_PF, GOC, GOC_CV = 14, 50, 70, 317
MEMORY = 6


def inventory():
    groups = [Counter() for _ in range(14)]
    replay = Counter()
    ids = set()
    with SOURCE.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            ident, pf, aa, inh, neg, pos, n = (int(row[key]) for key in (
                "GrC_ID", "PF_out", "AA_out", "GoC_in", "last_negative",
                "last_positive", "exact_keep_PF"))
            if ident in ids or min(pf, aa, inh, neg, pos) < 0:
                raise ValueError(f"Invalid counts or duplicate GrC {ident}")
            ids.add(ident)
            if not (pf or aa):
                kind = "replay_GoC" if inh else "independent"
                if max(neg, pos) != 0 or n != -1 or row["class"] != kind:
                    raise ValueError(f"Inconsistent replay row {ident}")
                replay[kind] += 1
                continue
            if (row["class"] != ("PF_output" if pf else "AA_only") or
                    not 0 <= n <= 13 or n != max(neg, pos) or bool(n) != bool(pf)):
                raise ValueError(f"Inconsistent feedback row {ident}")
            groups[n].update(cells=1, AA_edges=aa, PF_edges=pf, AA_sources=int(aa > 0))
    totals = sum(groups, Counter())
    if (len(ids), totals["cells"], totals["AA_edges"], totals["PF_edges"],
            replay["replay_GoC"], replay["independent"]) != (28615, 25680, 22431, 63552, 2873, 62):
        raise ValueError("Input does not match the full-v2 split")
    return groups, replay


def plan(keep, *, cut=False):
    """Pass an integer K or a sequence of length one or fourteen."""
    if isinstance(keep, int):
        keep = [keep]
    if len(keep) == 1:
        keep = list(keep) * 14
    if len(keep) != 14 or any(type(k) is not int or not 0 <= k <= FULL_PF for k in keep):
        raise ValueError("Expected one or fourteen integer totals from 0 to 50")
    groups, replay = inventory()
    by_n = []
    templates = Counter()
    eligible = 0
    for n, (counts, desired) in enumerate(zip(groups, keep)):
        eligible += counts["cells"]
        valid = desired >= n
        k = desired if valid else FULL_PF
        templates[k] += counts["cells"]
        by_n.append(dict(n=n, **counts, eligible_cells_if_uniform_K_equals_n=eligible,
                         requested_K=desired, covers_outputs=valid, applied_K=k,
                         active_buffer=k-n, explicit_CV_per_GrC=NON_PF+k))
    core = sum(templates.values())
    fallback = sum(row["cells"] for row in by_n if not row["covers_outputs"])
    loaded = 0 if cut else core - templates[FULL_PF]
    retained = sum(k * count for k, count in templates.items())
    total_cv = NON_PF + FULL_PF
    original = core * total_cv + GOC * GOC_CV
    reduced = core * NON_PF + retained + GOC * GOC_CV
    unchanged = sum(replay.values()) * total_cv
    saved = original - reduced
    if saved != sum((FULL_PF - r["applied_K"]) * r["cells"] for r in by_n):
        raise ArithmeticError("Inconsistent CV savings")
    return dict(
        scope="Structural eligibility only. A compatible length has not necessarily passed "
              "timing, physiology or closed-loop checks. Excludes padding, runtime and memory overhead.",
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        definition="n=0 is AA-only, otherwise n is the last required PF segment. K is total "
                   "active PF CVs, not extra buffer. Requests below n fall back to all 50.",
        all_requests_cover_outputs=(fallback == 0), fallback_reference_GrC=fallback,
        eligible_GrC=core-fallback, by_n=by_n,
        GrC_by_applied_K={str(k): templates[k] for k in sorted(templates)},
        main=dict(GrC=core, GoC=GOC, GrC_non_PF_CVs=core*NON_PF, GrC_PF_CVs=retained,
                  GoC_CVs=GOC*GOC_CV, original_CVs=original, explicit_CVs=reduced,
                  saved_CVs=saved, saved_pct=100*saved/original),
        replay=dict(**replay, GrC=sum(replay.values()), original_CVs=unchanged,
                    explicit_CVs=unchanged, saved_CVs=0),
        full=dict(original_CVs=original+unchanged, explicit_CVs=reduced+unchanged,
                  saved_CVs=saved, saved_pct=100*saved/(original+unchanged)),
        load=dict(mode="cut" if cut else "dynamic", loaded_GrC=loaded,
                  memory_states_per_load=0 if cut else MEMORY,
                  memory_states_outside_CVs=loaded*MEMORY))


def main():
    cli = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    options = cli.add_mutually_exclusive_group(required=True)
    options.add_argument("--keep", type=int, nargs="+", metavar="K")
    options.add_argument("--buffer", type=int, metavar="B",
                         help="Add B active PF CVs after each last contact, capped at 50 total")
    cli.add_argument("--cut", action="store_true", help="No dynamic load on shortened cells")
    cli.add_argument("--out", type=Path, help="Write JSON here, otherwise print JSON")
    args = cli.parse_args()
    keep = args.keep
    if args.buffer is not None:
        if not 0 <= args.buffer <= FULL_PF:
            cli.error("--buffer must be between 0 and 50")
        keep = [min(n + args.buffer, FULL_PF) for n in range(14)]
    try:
        result = plan(keep, cut=args.cut)
    except ValueError as exc:
        cli.error(str(exc))
    output = json.dumps(result, indent=2, allow_nan=False)
    if args.out:
        args.out.parent.mkdir(exist_ok=True, parents=True)
        args.out.write_text(output + "\n", encoding="utf8")
    else:
        print(output)


if __name__ == "__main__":
    main()
