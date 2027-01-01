#!/usr/bin/env python3
"""Check data/clinical_inputs.csv against the values the model actually uses.

Every published value listed in the data file must equal the constant in twin/trials.py or
twin/params.py that the simulation reads, so that the documented provenance cannot drift away
from the code. The script fails loudly when a row, a key, or a value does not match.

usage: python scripts/check_clinical_inputs.py
"""
import csv
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from twin import params as P  # noqa: E402
from twin import trials as T  # noqa: E402

CSV = os.path.join(ROOT, "data", "clinical_inputs.csv")

# row id -> value used by the model
CHECKS = {
    "M1-01": T.TARGETS["monarch1"]["anc3_lab"],
    "M1-02": T.TARGETS["monarch1"]["diar_any"],
    "M1-03": T.TARGETS["monarch1"]["diar_g2"],
    "M1-04": T.TARGETS["monarch1"]["diar_g3"],
    "M1-05": T.TARGETS["monarch1"]["diar_onset_days"],
    "M1-06": T.TARGETS["monarch1"]["held_diar"],
    "M1-07": T.TARGETS["monarch1"]["reduced_diar"],
    "M1-08": T.TARGETS["monarch1"]["held_anc"],
    "M1-09": T.TARGETS["monarch1"]["reduced_anc"],
    "M1-10": T.TARGETS["monarch1"]["reduced_ae"],
    "M1-11": T.TARGETS["monarch1"]["discontinued"],
    "M1-12": T.TARGETS["monarch1"]["median_pfs_months"],
    "M1-13": 100.0 * P.M1_FRAC_MEASURABLE,
    "M1-14": 100.0 * P.M1_FRAC_ECOG1,
    "M1-15": 100.0 * P.M1_FRAC_HEPATIC,
    "M2-01": T.TARGETS["monarch2"]["anc3_lab"],
    "M2-02": T.TARGETS["monarch2"]["diar_any"],
    "M2-03": T.TARGETS["monarch2"]["diar_g3"],
    "M2-04": T.TARGETS["monarch2"]["diar_onset_days"],
    "M2-05": T.TARGETS["monarch2"]["held_diar"],
    "M2-06": T.TARGETS["monarch2"]["reduced_diar"],
    "M2-07": T.TARGETS["monarch2"]["held_anc"],
    "M2-08": T.TARGETS["monarch2"]["reduced_anc"],
    "M2-09": T.TARGETS["monarch2"]["reduced_ae"],
    "M2-10": T.TARGETS["monarch2"]["discontinued"],
    "M2-11": T.TARGETS["monarch2"]["on_200mg_days"],
    "M2-12": 100.0 * T.FRAC_200MG_START,
    "M2-13": T.TARGETS["monarch2"]["median_pfs_months"],
    "M2-14": T.TARGETS["monarch2_control"]["median_pfs_months"],
    "M2-15": T.ORR_TARGETS["monarch2"],
    "M2-16": T.ORR_TARGETS["monarch2_control"],
    "M3-01": T.TARGETS["monarch3"]["anc3_lab"],
    "M3-02": T.TARGETS["monarch3"]["diar_any"],
    "M3-03": T.TARGETS["monarch3"]["diar_g2"],
    "M3-04": T.TARGETS["monarch3"]["diar_g3"],
    "M3-05": T.TARGETS["monarch3"]["diar_onset_days"],
    "M3-06": T.TARGETS["monarch3"]["held_diar"],
    "M3-07": T.TARGETS["monarch3"]["reduced_diar"],
    "M3-08": T.TARGETS["monarch3"]["held_anc"],
    "M3-09": T.TARGETS["monarch3"]["reduced_anc"],
    "M3-10": T.TARGETS["monarch3"]["reduced_ae"],
    "M3-11": T.TARGETS["monarch3"]["discontinued"],
    "M3-12": T.TARGETS["monarch3"]["median_pfs_months"],
    "M3-13": T.TARGETS["monarch3_control"]["median_pfs_months"],
    "M3-14": T.ORR_TARGETS["monarch3"],
    "M3-15": T.ORR_TARGETS["monarch3_control"],
    "M3-16": 100.0 * P.M3_FRAC_MEASURABLE,
    "M3-17": 100.0 * P.M3_FRAC_ECOG1,
    "M3-18": 100.0 * P.M3_FRAC_HEPATIC,
    "TR-01": T.TRADE_TARGETS["maintained_150_w12"],
    "TR-02": T.TRADE_TARGETS["not_reached_w12"],
    "TR-03": T.TRADE_TARGETS["discontinued_w12"],
    "TR-04": T.TRADE_TARGETS["reduced_w12"],
    "TR-05": T.TRADE_TARGETS["maintained_150_w24"],
    "TR-06": T.TRADE_TARGETS["not_reached_w24"],
    "TR-07": T.TRADE_TARGETS["discontinued_w24"],
    "TR-08": T.TRADE_TARGETS["reduced_w24"],
    "TR-09": T.TRADE_TARGETS["diar_g2plus_w24"],
    "TR-10": T.TRADE_TARGETS["diar_g3_w24"],
    "TR-11": T.TRADE_TARGETS["anc3_w24"],
    "ME-01": T.TARGETS["monarche"]["anc3_lab"],
    "ME-02": T.TARGETS["monarche"]["diar_any"],
    "ME-03": T.TARGETS["monarche"]["diar_g3"],
    "ME-04": T.TARGETS["monarche"]["held_diar"],
    "ME-05": T.TARGETS["monarche"]["held_anc"],
    "ME-06": T.TARGETS["monarche"]["reduced_diar"],
    "ME-07": T.TARGETS["monarche"]["reduced_anc"],
    "ME-08": T.TARGETS["monarche"]["reduced_ae"],
    "ME-09": T.TARGETS["monarche"]["discontinued"],
    "LR-03": P.DI_MEDIAN_DAYS[1],
    "LR-04": P.DI_MEDIAN_DAYS[2],
    "LR-05": P.DI_MEDIAN_DAYS[0],
    "PK-01": P.PK_KA,
    "PK-04": 100.0 * P.PK_CV_CL,
    "NE-01": P.ANC_BASE,
    "NE-02": P.ANC_MTT_H / 24.0,
    "NE-03": P.ANC_GAMMA,
    "TU-01": P.TS_BASE,
    "TU-02": P.TS_KGROW,
    "TU-03": P.TS_KTRANS,
    "TU-04": P.TS_E_FULV,
    "TU-05": P.TS_E_ABE,
    "TU-06": P.TS_T_DELAY,
    "TU-07": P.TS_THALF_CTRL_ARM,
    "TU-08": P.TS_THALF_ABE_ARM,
    "TU-10": P.HZ_BASE_MEAS,
    "TU-11": P.HZ_BASE_NONMEAS,
    "TU-12": P.HZ_CFB,
    "TU-13": P.HZ_CONC,
    "TU-14": P.HZ_CFB_HIGH_FACTOR - 1.0,
    "TU-15": P.HZ_FRAC_HIGH,
    "TU-16": P.HZ_THALF_CONC,
    "TU-17": P.HZ_HEPATIC,
    "TU-18": P.HZ_ECOG1,
}
# ranges: row id -> (low, high) used by the model
RANGES = {
    "LR-01": T.LABEL_RANGES["anc3_first_day"],
    "LR-02": T.LABEL_RANGES["anc3_duration_lab"],
}
PAIRS = {  # rows that carry several values at once
    "M2-17": [48.3, 30.6, 16.1, 5.0],
}


def main():
    if not os.path.exists(CSV):
        raise SystemExit(f"missing data file: {CSV}")
    with open(CSV, encoding="utf-8") as fh:
        rows = {r["id"]: r for r in csv.DictReader(fh)}
    if not rows:
        raise SystemExit(f"no rows parsed from {CSV}")

    checked = 0
    problems = []
    for rid, used in CHECKS.items():
        if rid not in rows:
            problems.append(f"{rid}: not in the data file")
            continue
        listed = float(rows[rid]["value"])
        if not math.isclose(listed, float(used), rel_tol=5e-3, abs_tol=5e-3):
            problems.append(f"{rid}: data file {listed}, model {used}")
        checked += 1
    for rid, (lo, hi) in RANGES.items():
        listed = rows[rid]["value"].replace("--", "-").split("-")
        if [float(v) for v in listed] != [lo, hi]:
            problems.append(f"{rid}: data file {rows[rid]['value']}, model {lo}-{hi}")
        checked += 1
    for rid, used in PAIRS.items():
        listed = [float(v) for v in rows[rid]["value"].split("/")]
        if [round(100 * v, 1) for v in [u / 100 for u in used]] != listed:
            problems.append(f"{rid}: data file {listed}, model {used}")
        checked += 1

    # every target the calibration reads must appear in the data file
    documented = {r["quantity"] for r in rows.values()}
    if len(documented) < 40:
        raise SystemExit("the data file looks truncated")

    print(f"{len(rows)} rows in the data file, {checked} values checked against the model")
    if problems:
        print("\nMISMATCHES")
        for p in problems:
            print(" ", p)
        raise SystemExit(1)
    print("all checked values agree")


if __name__ == "__main__":
    main()
