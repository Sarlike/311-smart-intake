"""Option catalog and ZIP table built from a tiny stand-in warehouse."""
import duckdb
import pandas as pd
import pytest

from build.build_catalog import build
from intake.catalog import Option, card_text, load_catalog, load_zips


def _rows(ctype, desc, agency, n, hours=10.0, created="2026-11-01"):
    return [(ctype, desc, agency, hours + i % 7, True, pd.Timestamp(created)) for i in range(n)]


@pytest.fixture
def warehouse(tmp_path):
    con = duckdb.connect(str(tmp_path / "w.duckdb"))
    rows = (
        _rows("Noise", "Loud Music/Party", "NYPD", 300)
        + _rows("Water System", "Hydrant Running", "DEP", 150)
        + _rows("Water System", "Hydrant Running", "NYPD", 50)
        + _rows("Rare", "Thing", "DOT", 199)
        + _rows("Graffiti", None, "DSNY", 250)
        + _rows("HEAT", "ENTIRE BUILDING", "HPD", 150)
        + _rows("HEAT", "Entire Building", "HPD", 60)
        + _rows("Retired", "Old Code", "DEP", 400, created="2026-05-01")
    )
    fct = pd.DataFrame(
        rows,
        columns=[
            "complaint_type", "descriptor", "agency", "resolution_hours", "is_kpi_eligible",
            "created_at",
        ],
    )
    con.register("fct_df", fct)
    con.execute("create table fct_service_requests as select * from fct_df")
    con.execute(
        "create table dim_agency as select * from (values ('NYPD','New York City Police Department'),"
        "('DEP','Department of Environmental Protection'),('DOT','Department of Transportation'),"
        "('DSNY','Department of Sanitation')) t(agency, agency_name)"
    )
    con.execute(
        "create table dim_zip as select * from (values ('11229','BROOKLYN','11229'),"
        "('10001','MANHATTAN','10001')) t(zip, borough, modzcta)"
    )
    con.execute(
        "create table zip_neighborhoods as select * from (values ('11229','Sheepshead Bay'),"
        "('10001','Chelsea')) t(zip, neighborhood)"
    )
    con.execute(
        "create table mart_zip_equity as select * from (values ('11229','Sheepshead Bay',1.56,1.54,1.58))"
        " t(modzcta, neighborhood, wait_index, wait_index_ci_low, wait_index_ci_high)"
    )
    build(con, tmp_path, min_count=200, active_since="2026-09-01")
    return tmp_path


def test_min_count_filter(warehouse):
    opts = pd.read_parquet(warehouse / "options.parquet")
    assert "Rare" not in set(opts.complaint_type)
    assert len(opts) == 4


def test_null_descriptor_becomes_none_label(warehouse):
    opts = pd.read_parquet(warehouse / "options.parquet")
    assert opts.loc[opts.complaint_type == "Graffiti", "descriptor"].item() == "(none)"


def test_agency_share(warehouse):
    opts = pd.read_parquet(warehouse / "options.parquet")
    row = opts[opts.descriptor == "Hydrant Running"].iloc[0]
    assert row.agency == "DEP"
    assert row.agency_share == pytest.approx(0.75)
    assert row.agency_name == "Department of Environmental Protection"


def test_ids_ordered_by_volume(warehouse):
    opts = pd.read_parquet(warehouse / "options.parquet")
    assert list(opts.id) == ["o001", "o002", "o003", "o004"]
    assert list(opts.n_requests) == sorted(opts.n_requests, reverse=True)


def test_quartiles_present(warehouse):
    opts = pd.read_parquet(warehouse / "options.parquet")
    assert (opts.p25_hours <= opts.p50_hours).all() and (opts.p50_hours <= opts.p75_hours).all()


def test_load_catalog_and_card_text_without_description(warehouse):
    catalog = load_catalog(warehouse / "options.parquet", warehouse / "missing.csv")
    option = catalog["o001"]
    assert isinstance(option, Option) and option.description == ""
    text = card_text(option)
    assert "  " not in text
    assert text == "Noise - Loud Music/Party. Handled by New York City Police Department."


def test_zip_without_equity_row_has_nan_wait_index(warehouse):
    zips = load_zips(warehouse / "zips.parquet")
    assert zips.loc["11229", "wait_index"] == pytest.approx(1.56)
    assert zips.loc["11229", "neighborhood"] == "Sheepshead Bay"
    assert pd.isna(zips.loc["10001", "wait_index"])
    assert zips.loc["10001", "neighborhood"] == "Chelsea"


def test_descriptor_case_variants_merge_to_most_common_spelling(warehouse):
    opts = pd.read_parquet(warehouse / "options.parquet")
    heat = opts[opts.complaint_type == "HEAT"]
    assert list(heat.descriptor) == ["ENTIRE BUILDING"]
    assert heat.n_requests.item() == 210


def test_retired_categories_excluded(warehouse):
    opts = pd.read_parquet(warehouse / "options.parquet")
    assert "Retired" not in set(opts.complaint_type)


def test_zips_without_borough_are_not_offered():
    zips = load_zips()
    assert zips["borough"].notna().all() and (zips["borough"] != "").all()
    assert "11501" not in zips.index  # Nassau County geocode noise in the 311 data
