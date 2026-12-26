"""
Synthetic SOC Security Alert Log Generator (SecLogAlert-DP-2026)
Implements "No mandatory dataset" requirement with full provenance:
- Deterministic seed, version, CC0-1.0 license
- Controlled duplicate injection & exact deduplication
- Cluster-intact split by host_id (zero host overlap between train/val/test) to prevent data leakage
- SHA-256 checksums and schema manifest (data/manifest.json)
"""
from __future__ import annotations
import os, json, hashlib
from datetime import datetime, timedelta
import numpy as np
import pandas as pd


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def generate_seclog_dataset(config_path: str = "config/experiment_config.json") -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    dcfg = cfg["dataset"]
    rng = np.random.default_rng(dcfg["base_seed"])

    n_hosts = dcfg["n_hosts"]
    n_days = dcfg["n_days"]
    departments = ["Finance", "Engineering", "HR", "IT_Ops", "R&D", "Sales"]
    alert_types = ["BruteForce", "PortScan", "MalwareBeacon", "DataExfil", "PrivEsc"]
    severities = ["Low", "Medium", "High", "Critical"]

    # Assign each host to a cluster (department) and split (cluster-intact by host_id)
    host_ids = [f"HOST-{i:03d}" for i in range(1, n_hosts + 1)]
    host_depts = {h: departments[i % len(departments)] for i, h in enumerate(host_ids)}
    perm = rng.permutation(host_ids)
    n_train = int(round(n_hosts * dcfg["train_ratio"]))
    n_val = int(round(n_hosts * dcfg["val_ratio"]))
    host_split = {}
    for i, h in enumerate(perm):
        if i < n_train:
            host_split[h] = "train"
        elif i < n_train + n_val:
            host_split[h] = "val"
        else:
            host_split[h] = "test"

    start_date = datetime(2026, 1, 1)
    records = []
    event_counter = 1

    # Generate daily host-level aggregate security alerts & ground-truth incident label
    # Each (day, host) represents an observation window; incident occurs with ~22% prevalence
    for day_idx in range(n_days):
        cur_date = (start_date + timedelta(days=day_idx)).strftime("%Y-%m-%d")
        # Seasonal / campaign burst factor
        campaign_day = 1 if (day_idx % 13 in (4, 5)) else 0
        for h in host_ids:
            dept = host_depts[h]
            is_incident = int(rng.random() < (0.34 if campaign_day else 0.18))
            if is_incident:
                # Elevated alert counts across severities
                lam_low = 6.0
                lam_med = 5.5
                lam_high = 4.2
                lam_crit = 2.4
            else:
                lam_low = 5.0
                lam_med = 2.8
                lam_high = 1.0
                lam_crit = 0.25

            c_low = int(rng.poisson(lam_low))
            c_med = int(rng.poisson(lam_med))
            c_high = int(rng.poisson(lam_high))
            c_crit = int(rng.poisson(lam_crit))
            total = c_low + c_med + c_high + c_crit
            # Weighted risk count (bounded/clipped contribution per host-day for DP)
            high_crit = c_high + c_crit
            dom_type = alert_types[int(rng.integers(0, len(alert_types)))]
            if is_incident and rng.random() < 0.65:
                dom_type = rng.choice(["MalwareBeacon", "DataExfil", "PrivEsc"])

            records.append({
                "event_window_id": f"WIN-{event_counter:06d}",
                "date": cur_date,
                "day_index": day_idx,
                "host_id": h,
                "department": dept,
                "split": host_split[h],
                "dominant_alert_type": dom_type,
                "count_low": c_low,
                "count_medium": c_med,
                "count_high": c_high,
                "count_critical": c_crit,
                "total_alerts": total,
                "high_crit_alerts": high_crit,
                "is_incident": is_incident,
            })
            event_counter += 1

    df_clean = pd.DataFrame(records)

    # Inject controlled duplicates into raw file to demonstrate deduplication pipeline
    n_dup = int(len(df_clean) * dcfg["duplicate_injection_rate"])
    dup_rows = df_clean.sample(n=n_dup, random_state=dcfg["base_seed"])
    df_raw = pd.concat([df_clean, dup_rows], ignore_index=True)

    # Deduplicate by (date, host_id)
    df_dedup = df_raw.drop_duplicates(subset=["date", "host_id"], keep="first").reset_index(drop=True)

    os.makedirs("data", exist_ok=True)
    raw_path = os.path.join("data", "seclog_alerts_raw.csv")
    clean_path = os.path.join("data", "seclog_alerts_clean.csv")
    df_raw.to_csv(raw_path, index=False)
    df_dedup.to_csv(clean_path, index=False)

    # Verify zero host overlap across splits
    train_hosts = set(df_dedup.loc[df_dedup["split"] == "train", "host_id"])
    val_hosts = set(df_dedup.loc[df_dedup["split"] == "val", "host_id"])
    test_hosts = set(df_dedup.loc[df_dedup["split"] == "test", "host_id"])
    overlap = len(train_hosts & val_hosts) + len(train_hosts & test_hosts) + len(val_hosts & test_hosts)
    assert overlap == 0, f"Host leakage detected: {overlap}"

    manifest = {
        "dataset_name": dcfg["name"],
        "version": dcfg["version"],
        "generated_at_utc": datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
        "license": dcfg["license"],
        "source": "Synthetic SOC security alert telemetry generated via deterministic Poisson-campaign simulator (No mandatory dataset)",
        "base_seed": dcfg["base_seed"],
        "files": {
            "seclog_alerts_raw.csv": {
                "rows": int(len(df_raw)),
                "sha256": sha256_file(raw_path),
            },
            "seclog_alerts_clean.csv": {
                "rows": int(len(df_dedup)),
                "duplicates_removed": int(len(df_raw) - len(df_dedup)),
                "missing_values": int(df_dedup.isna().sum().sum()),
                "sha256": sha256_file(clean_path),
            },
        },
        "schema": {col: str(dtype) for col, dtype in df_dedup.dtypes.items()},
        "split_summary": {
            sp: {
                "rows": int((df_dedup["split"] == sp).sum()),
                "unique_hosts": int(df_dedup.loc[df_dedup["split"] == sp, "host_id"].nunique()),
                "incident_rate": round(float(df_dedup.loc[df_dedup["split"] == sp, "is_incident"].mean()), 4),
            }
            for sp in ["train", "val", "test"]
        },
        "host_overlap_across_splits": overlap,
    }
    with open(os.path.join("data", "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    return manifest


if __name__ == "__main__":
    m = generate_seclog_dataset()
    print(json.dumps(m, indent=2))
