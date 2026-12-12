"""Summarise results/monolidar/*.json (the mono camera + base lidar grid) next to the classical point-cloud grid.

Writes results/monolidar/SUMMARY.md: per body, every method as success k/n (Wilson 95%), mean stage, which layer
failed, and the same cell from results/classical/ (the original multi-camera point-cloud input) when it exists.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
MONO, BASE = ROOT / "results/monolidar", ROOT / "results/classical"


def cell_name(changed):
    return " ".join(f"{k}={v}" for k, v in changed.items() if k != "input") or "default"


def baseline_name(changed):
    return "_".join(f"{k}-{v}" for k, v in changed.items() if k != "input") or "default"


def main():
    if not MONO.exists():
        raise SystemExit(f"{MONO} does not exist: run the grid first (./run.sh classical)")
    rows = {}
    for f in sorted(MONO.glob("*.json")):
        r = json.loads(f.read_text())
        if "changed" not in r:
            continue
        b = r["body"]
        base_file = BASE / f"{b}__{baseline_name(r['changed'])}.json"
        base = json.loads(base_file.read_text()) if base_file.exists() else None
        rows.setdefault(b, []).append((cell_name(r["changed"]), r, base))
    out = ["# Mono camera + base lidar: classical (S1) grid", "",
           "One wrist camera (bearing only) and one lidar on a mast at the base. Same seeds and scoring as results/classical/.",
           "Point-cloud column: the same cell with the original input (scene + wrist depth cameras), where it was run.", ""]
    for b, items in rows.items():
        tot = sum(r["success"] for _, r, _ in items); n = sum(r["episodes"] for _, r, _ in items)
        out += [f"## {b}  ({len(items)} cells, {tot}/{n} episodes succeeded)", "",
                "| Method | Success | 95% interval | Mean stage | Failed in (perc/plan/exec) | Mono cube error mm | Point-cloud |",
                "| --- | --- | --- | --- | --- | --- | --- |"]
        for name, r, base in items:
            fl = r["fail_layers"]
            na = r.get("not_applicable")
            succ = f"n/a: {na}" if na else f"{r['success']}/{r['episodes']}"
            ci = "" if na else f"{r['wilson95'][0]:.2f} to {r['wilson95'][1]:.2f}"
            me = r.get("mono_cube_err_mm")
            me = float("nan") if me is None else me
            out.append(f"| {name} | {succ} | {ci} | {r['mean_stage']:.2f} | {fl['perception']}/{fl['planning']}/{fl['execution']} | "
                       f"{me:.1f} | "
                       f"{'' if base is None else str(base['success']) + '/' + str(base['episodes'])} |")
        out.append("")
    (MONO / "SUMMARY.md").write_text("\n".join(out))
    print("\n".join(out[:12]), f"\n... written to {MONO / 'SUMMARY.md'}")


if __name__ == "__main__":
    main()
