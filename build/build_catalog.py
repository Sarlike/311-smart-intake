"""Build the option catalog and ZIP table from the NYC 311 warehouse.

Run locally (the warehouse is only on the build machine):
    python build/build_catalog.py
Writes data/options.parquet and data/zips.parquet.
"""
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from intake.config import ACTIVE_SINCE, DATA, MIN_PAIR_COUNT, WAREHOUSE_PATH

OPTIONS_SQL = """
with raw as (
    select complaint_type, coalesce(descriptor, '(none)') as descriptor_raw, agency,
           resolution_hours, is_kpi_eligible, created_at
    from fct_service_requests
    where complaint_type is not null
),
spellings as (
    -- Descriptors have case variants ("ENTIRE BUILDING" vs "Entire Building"):
    -- merge them under the most common spelling.
    select complaint_type, lower(descriptor_raw) as key, arg_max(descriptor_raw, n) as descriptor
    from (select complaint_type, descriptor_raw, count(*) as n from raw group by 1, 2)
    group by 1, 2
),
pairs as (
    select r.complaint_type, s.descriptor, r.agency, r.resolution_hours, r.is_kpi_eligible,
           r.created_at
    from raw r
    join spellings s on s.complaint_type = r.complaint_type and s.key = lower(r.descriptor_raw)
),
counts as (
    select complaint_type, descriptor, count(*) as n_requests
    from pairs group by 1, 2
    having count(*) >= $min_count
       -- the city renamed some categories mid-2026; only suggest ones still in use
       and max(created_at) >= cast($active_since as timestamp)
),
agency_counts as (
    select complaint_type, descriptor, agency, count(*) as n
    from pairs where agency is not null group by 1, 2, 3
),
top_agency as (
    select complaint_type, descriptor,
           arg_max(agency, n) as agency,
           max(n) / sum(n) as agency_share
    from agency_counts group by 1, 2
),
quartiles as (
    select complaint_type, descriptor,
           quantile_cont(resolution_hours, 0.25) as p25_hours,
           quantile_cont(resolution_hours, 0.5) as p50_hours,
           quantile_cont(resolution_hours, 0.75) as p75_hours
    from pairs where is_kpi_eligible group by 1, 2
)
select
    'o' || lpad(cast(row_number() over (order by c.n_requests desc, c.complaint_type, c.descriptor)
                     as varchar), 3, '0') as id,
    c.complaint_type, c.descriptor, t.agency,
    coalesce(a.agency_name, t.agency) as agency_name,
    t.agency_share, c.n_requests, q.p25_hours, q.p50_hours, q.p75_hours
from counts c
join top_agency t using (complaint_type, descriptor)
left join dim_agency a on a.agency = t.agency
left join quartiles q using (complaint_type, descriptor)
order by id
"""

ZIPS_SQL = """
select z.zip, z.borough, z.modzcta,
       coalesce(e.neighborhood, n.neighborhood) as neighborhood,
       e.wait_index, e.wait_index_ci_low, e.wait_index_ci_high
from dim_zip z
left join mart_zip_equity e on e.modzcta = z.modzcta
left join zip_neighborhoods n on n.zip = z.zip
where z.zip is not null
order by z.zip
"""


def build(
    con: duckdb.DuckDBPyConnection,
    out_dir: Path,
    min_count: int = MIN_PAIR_COUNT,
    active_since: str = ACTIVE_SINCE,
) -> tuple[int, int]:
    """Write options.parquet and zips.parquet into out_dir; return (options, zips) counts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    options = con.execute(OPTIONS_SQL, {"min_count": min_count, "active_since": active_since}).df()
    if len(options) > 999:
        raise ValueError("ids are 3 digits; more than 999 options")
    options.to_parquet(out_dir / "options.parquet", index=False)
    zips = con.execute(ZIPS_SQL).df().drop_duplicates("zip")
    zips.to_parquet(out_dir / "zips.parquet", index=False)
    return len(options), len(zips)


if __name__ == "__main__":
    with duckdb.connect(str(WAREHOUSE_PATH), read_only=True) as con:
        n_opts, n_zips = build(con, DATA)
        total = con.execute("select count(*) from fct_service_requests").fetchone()[0]
    import pandas as pd

    covered = pd.read_parquet(DATA / "options.parquet").n_requests.sum()
    print(f"{n_opts} options covering {covered / total:.1%} of {total:,} requests; {n_zips} ZIPs")
