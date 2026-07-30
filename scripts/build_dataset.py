#!/usr/bin/env python3
"""Build the casualty-level e-scooter dataset from official raw STATS19 tables."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw_stats19"
OUT_PATH = ROOT / "data" / "stats19_escooter_temporal.csv"
AUDIT_PATH = ROOT / "results" / "dataset_build_audit.json"
YEARS = range(2020, 2025)

RIDER_COLUMNS = [
    "age_of_driver",
    "sex_of_driver",
    "driver_imd_decile",
    "journey_purpose_of_driver",
    "junction_location",
    "first_point_of_impact",
]

FEATURE_SOURCES = {
    "PedCrossFacilities": "pedestrian_crossing_physical_facilities_historic",
    "RiderIMD": "driver_imd_decile",
    "NumCasualties": "number_of_casualties",
    "JourneyPurpose": "journey_purpose_of_driver",
    "Longitude": "longitude",
    "Latitude": "latitude",
    "NumVehicles": "number_of_vehicles",
    "CasualtySex": "sex_of_casualty",
    "CasualtyAge": "age_of_casualty",
    "SiteCondition": "special_conditions_at_site",
    "SpeedLimit": "speed_limit",
    "RiderAge": "age_of_driver",
    "CasualtyIMD": "casualty_imd_decile",
    "TypeVehCasualty": "casualty_type",
    "JunctionLoc": "junction_location",
    "LightCondition": "light_conditions",
    "Month": "derived from date",
    "DayWeek": "day_of_week",
    "RiderSex": "sex_of_driver",
    "RoadCondition": "road_surface_conditions",
    "DayTime": "derived four-level band from time",
    "ImpactPoint": "first_point_of_impact",
    "Weather": "weather_conditions",
    "AreaType": "urban_or_rural_area",
    "RoleCasualty": "casualty_class",
}

# Missingness is field-specific. Unknown-but-recorded nominal levels such as 9
# remain categories; only the documented missing/not-reported sentinels below
# become NA. This deliberately replaces the former global [-1, 99] rule.
MISSING_SENTINELS = {
    "PedCrossFacilities": {-1, 9, 99},
    "RiderIMD": {-1},
    "NumCasualties": {-1},
    "JourneyPurpose": {-1},
    "Longitude": set(),
    "Latitude": set(),
    "NumVehicles": {-1},
    "CasualtySex": {-1},
    "CasualtyAge": {-1},
    "SiteCondition": {-1},
    "SpeedLimit": {-1, 99},
    "RiderAge": {-1},
    "CasualtyIMD": {-1},
    "TypeVehCasualty": {-1},
    "JunctionLoc": {-1},
    "LightCondition": {-1},
    "Month": set(),
    "DayWeek": {-1},
    "RiderSex": {-1},
    "RoadCondition": {-1},
    "DayTime": set(),
    "ImpactPoint": {-1},
    "Weather": {-1},
    "AreaType": {-1},
    "RoleCasualty": {-1},
}

PED_CROSS_CURRENT_TO_PHYSICAL = {0: 0, 13: 1, 14: 4, 15: 5, 16: 7, 17: 8}
PED_CROSS_ALLOWED = {0, 1, 4, 5, 7, 8}


def read_yearly(table):
    parts = []
    for year in YEARS:
        path = RAW_DIR / f"dft-road-casualty-statistics-{table}-{year}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Missing official raw input: {path}")
        part = pd.read_csv(path, low_memory=False)
        part["source_year"] = year
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def physical_crossing_facility(frame):
    """Return the legacy physical-facility codes on a cross-year basis."""
    historic = frame["pedestrian_crossing_physical_facilities_historic"]
    result = historic.where(historic.isin(PED_CROSS_ALLOWED))
    # During 2024 the legacy field is absent for many records. The consolidated
    # field is recoverable only for no facility and explicit physical-facility
    # codes. Codes 11/12 describe human control and cannot identify a facility.
    can_fallback = historic.eq(-1)
    fallback = frame["pedestrian_crossing"].map(PED_CROSS_CURRENT_TO_PHYSICAL)
    return result.where(~can_fallback, fallback)


def type_of_casualty_vehicle(frame):
    """Map e-scooter occupants to 90 while retaining other STATS19 vehicle types."""
    result = frame["casualty_type"].copy()
    occupant = frame["casualty_class"].isin([1, 2])
    exact_escooter = frame["exact_vehicle_match"].fillna(False)
    result.loc[occupant & exact_escooter] = 90
    result.loc[frame["casualty_class"].eq(3)] = 0
    return result


def main():
    collisions = read_yearly("collision")
    casualties = read_yearly("casualty")
    vehicles = read_yearly("vehicle")
    escooters = vehicles.loc[
        vehicles["escooter_flag"].eq(1),
        ["collision_index", "vehicle_reference", *RIDER_COLUMNS],
    ].copy()

    escooter_collision_ids = escooters["collision_index"].unique()
    collisions = collisions[collisions["collision_index"].isin(escooter_collision_ids)].copy()
    casualties = casualties[casualties["collision_index"].isin(escooter_collision_ids)].copy()

    # Attach one e-scooter rider record without multiplying casualties. Prefer
    # the referenced e-scooter; otherwise use the lowest vehicle reference.
    escooters = escooters.sort_values(["collision_index", "vehicle_reference"])
    default_rider = escooters.drop_duplicates("collision_index").rename(
        columns={
            "vehicle_reference": "default_escooter_vehicle_reference",
            **{column: f"default_{column}" for column in RIDER_COLUMNS},
        }
    )
    exact_rider = escooters.rename(
        columns={
            "vehicle_reference": "casualty_vehicle_reference",
            **{column: f"exact_{column}" for column in RIDER_COLUMNS},
        }
    )
    exact_rider["exact_vehicle_match"] = True

    df = casualties.rename(columns={"vehicle_reference": "casualty_vehicle_reference"})
    df = df.merge(
        collisions.drop(columns=["source_year"], errors="ignore"),
        on="collision_index",
        how="left",
        suffixes=("", "_coll"),
        validate="many_to_one",
    )
    df = df.merge(
        exact_rider,
        on=["collision_index", "casualty_vehicle_reference"],
        how="left",
        validate="many_to_one",
    )
    df = df.merge(default_rider, on="collision_index", how="left", validate="many_to_one")

    df["rider_link_method"] = np.where(
        df["exact_vehicle_match"].fillna(False), "casualty_vehicle_match", "collision_default"
    )
    df["escooter_vehicle_reference"] = df["casualty_vehicle_reference"].where(
        df["rider_link_method"].eq("casualty_vehicle_match"),
        df["default_escooter_vehicle_reference"],
    )
    for column in RIDER_COLUMNS:
        df[column] = df[f"exact_{column}"].combine_first(df[f"default_{column}"])

    df["date_parsed"] = pd.to_datetime(df["date"], format="%d/%m/%Y", errors="coerce")
    df = df[df["date_parsed"].between("2020-01-01", "2024-11-30")].copy()
    df["year"] = df["date_parsed"].dt.year.astype(int)
    df["month"] = df["date_parsed"].dt.month
    df["hour"] = pd.to_datetime(df["time"], format="%H:%M", errors="coerce").dt.hour
    df["DayTime"] = pd.cut(
        df["hour"], bins=[-1, 5, 11, 17, 23], labels=[0, 1, 2, 3]
    ).astype(float)
    df["Class"] = df["casualty_severity"].map({1: 0, 2: 0, 3: 1})
    df["PedCrossFacilities"] = physical_crossing_facility(df)
    df["TypeVehCasualty"] = type_of_casualty_vehicle(df)

    direct_sources = {
        feature: source
        for feature, source in FEATURE_SOURCES.items()
        if source in df.columns and feature not in {"PedCrossFacilities", "TypeVehCasualty"}
    }
    out = pd.DataFrame({feature: df[source] for feature, source in direct_sources.items()})
    out["PedCrossFacilities"] = df["PedCrossFacilities"]
    out["TypeVehCasualty"] = df["TypeVehCasualty"]
    out["Month"] = df["month"]
    out["DayTime"] = df["DayTime"]
    out = out[list(FEATURE_SOURCES)]

    missing_counts = {}
    for column, sentinels in MISSING_SENTINELS.items():
        if sentinels:
            out[column] = out[column].replace(list(sentinels), np.nan)
        missing_counts[column] = int(out[column].isna().sum())

    out["Class"] = df["Class"].astype(int)
    out["collision_index"] = df["collision_index"].astype(str)
    out["casualty_reference"] = df["casualty_reference"].astype(int)
    out["casualty_vehicle_reference"] = df["casualty_vehicle_reference"].astype(int)
    out["escooter_vehicle_reference"] = df["escooter_vehicle_reference"].astype(int)
    out["rider_link_method"] = df["rider_link_method"]
    out["date"] = df["date_parsed"].dt.strftime("%Y-%m-%d")
    out["year"] = df["year"].astype(int)

    if out.duplicated(["collision_index", "casualty_reference"]).any():
        raise RuntimeError("Casualty key is not unique after vehicle linkage")
    if not out.groupby("collision_index").size().eq(
        out.groupby("collision_index")["NumCasualties"].first()
    ).all():
        raise RuntimeError("Output row counts do not match collision casualty counts")
    exact_occupants = df["exact_vehicle_match"].fillna(False) & df["casualty_class"].isin([1, 2])
    if not out.loc[exact_occupants, "TypeVehCasualty"].eq(90).all():
        raise RuntimeError("An exactly linked e-scooter occupant was not mapped to type 90")

    OUT_PATH.parent.mkdir(exist_ok=True)
    AUDIT_PATH.parent.mkdir(exist_ok=True)
    out.to_csv(OUT_PATH, index=False)
    build_audit = {
        "raw_source": "official DfT STATS19 collision, vehicle, and casualty CSVs; no legacy derived CSV",
        "coverage": "2020-01-01 through 2024-11-30",
        "feature_sources": FEATURE_SOURCES,
        "missing_sentinels": {key: sorted(value) for key, value in MISSING_SENTINELS.items()},
        "pedestrian_crossing_mapping": {
            "preferred": "pedestrian_crossing_physical_facilities_historic codes 0,1,4,5,7,8",
            "fallback_when_historic_is_minus_1": PED_CROSS_CURRENT_TO_PHYSICAL,
            "unrecoverable_current_codes": [11, 12, 99],
        },
        "type_vehicle_mapping": {
            "exact_escooter_driver_or_passenger": 90,
            "pedestrian": 0,
            "other_vehicle_occupant": "raw casualty_type",
        },
        "n_records": int(len(out)),
        "n_collisions": int(out["collision_index"].nunique()),
        "missing_after_mapping": missing_counts,
        "type_vehicle_counts": {
            str(int(key)): int(value)
            for key, value in out["TypeVehCasualty"].value_counts().sort_index().items()
        },
        "ped_cross_counts_by_year": {
            str(year): {
                "missing": int(group["PedCrossFacilities"].isna().sum()),
                "observed": int(group["PedCrossFacilities"].notna().sum()),
            }
            for year, group in out.groupby("year")
        },
        "site_condition_missing_by_year": {
            str(year): int(group["SiteCondition"].isna().sum())
            for year, group in out.groupby("year")
        },
        "rider_linkage": {key: int(value) for key, value in out["rider_link_method"].value_counts().items()},
    }
    AUDIT_PATH.write_text(json.dumps(build_audit, indent=2) + "\n")
    print(f"Saved {len(out)} unique casualty records to {OUT_PATH}")
    print(f"Collisions: {out['collision_index'].nunique()}")
    print(f"Class: {out['Class'].value_counts().to_dict()}")
    print(f"Year: {out['year'].value_counts().sort_index().to_dict()}")
    print(f"Rider linkage: {out['rider_link_method'].value_counts().to_dict()}")
    print(f"TypeVehCasualty: {build_audit['type_vehicle_counts']}")


if __name__ == "__main__":
    main()
