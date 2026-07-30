# Raw STATS19 to Main-Text Schema Mapping

The supplementary dataset is rebuilt only from the official 2020--2024 DfT
collision, vehicle, and casualty CSVs in `data/raw_stats19/`. It does not read
the legacy `stats19_raw/escooter_with_dates.csv` file. The 25 names match the
main-text schema, but this is an independently reconstructed sensitivity
dataset rather than the curator's 5,166-row dataset.

| Main-text field | Raw STATS19 source or derivation | Missing rule / restriction |
|---|---|---|
| PedCrossFacilities | `pedestrian_crossing_physical_facilities_historic`; where that field is `-1`, recover physical codes from `pedestrian_crossing` using 0->0, 13->1, 14->4, 15->5, 16->7, 17->8 | `-1`, legacy 9, and consolidated 99 are missing. Consolidated 11/12 encode human control and cannot recover a physical facility. |
| RiderIMD | e-scooter vehicle `driver_imd_decile` | `-1` is missing. |
| NumCasualties | collision `number_of_casualties` | `-1` is missing. |
| JourneyPurpose | e-scooter vehicle `journey_purpose_of_driver` | `-1` is missing; recorded unknown categories remain categories. |
| Longitude | collision `longitude` | Native blank/NA only. |
| Latitude | collision `latitude` | Native blank/NA only. |
| NumVehicles | collision `number_of_vehicles` | `-1` is missing. |
| CasualtySex | casualty `sex_of_casualty` | `-1` is missing; recorded unknown category 9 is retained. |
| CasualtyAge | casualty `age_of_casualty` | `-1` is missing. |
| SiteCondition | collision `special_conditions_at_site` | `-1` is missing; recorded unknown category 9 is retained. This is not `carriageway_hazards`. |
| SpeedLimit | collision `speed_limit` | `-1` and 99 are missing. |
| RiderAge | e-scooter vehicle `age_of_driver` | `-1` is missing. |
| CasualtyIMD | casualty `casualty_imd_decile` | `-1` is missing. |
| TypeVehCasualty | casualty `casualty_type`, with semantic repair | Exactly linked e-scooter drivers/passengers are code 90; pedestrians are code 0; other occupants retain raw vehicle type. Residual `-1` is missing. |
| JunctionLoc | e-scooter vehicle `junction_location` | `-1` is missing; recorded unknown category 9 is retained. |
| LightCondition | collision `light_conditions` | `-1` is missing; recorded unknown category 7 is retained. |
| Month | month parsed from collision `date` | Invalid dates are excluded by the coverage filter. |
| DayWeek | collision `day_of_week` | `-1` is missing. |
| RiderSex | e-scooter vehicle `sex_of_driver` | `-1` is missing; recorded unknown category 9 is retained. |
| RoadCondition | collision `road_surface_conditions` | `-1` is missing; recorded unknown category 9 is retained. |
| DayTime | collision `time`, binned as 00:00--05:59, 06:00--11:59, 12:00--17:59, 18:00--23:59 | Unparseable time is missing. |
| ImpactPoint | e-scooter vehicle `first_point_of_impact` | `-1` is missing; recorded unknown category 9 is retained. |
| Weather | collision `weather_conditions` | `-1` is missing; recorded unknown category 9 is retained. |
| AreaType | collision `urban_or_rural_area` | `-1` is missing; category 3 (unallocated) is retained. |
| RoleCasualty | casualty `casualty_class` | `-1` is missing. |

## Linkage and 2024 Restrictions

The casualty key is (`collision_index`, `casualty_reference`). Rider attributes
come from the casualty-referenced e-scooter when that exact vehicle exists;
otherwise they come from the lowest-numbered e-scooter in the collision. This
fallback is deterministic but is not a unique rider attribution in a collision
with multiple e-scooters.

In 2024 the legacy physical-crossing field is absent for a substantial subset.
The consolidated field preserves explicit physical-facility categories as
codes 13--17, which are mapped back to legacy codes. Consolidated codes 11 and
12 indicate human control rather than a particular physical facility and are
therefore left missing. The 2024 `special_conditions_at_site` field is also
absent for many records; no semantically different hazard field is substituted.
