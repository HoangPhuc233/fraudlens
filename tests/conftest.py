import shutil

import pytest

from fraudlens import features, quality
from fraudlens.db import connect
from fraudlens.generate_data import generate, write_sqlite
from fraudlens.models import fit_detectors, time_split


@pytest.fixture(scope="session")
def small_db(tmp_path_factory):
    """A small but complete database (generate -> clean -> features)."""
    path = tmp_path_factory.mktemp("db") / "test.db"
    write_sqlite(generate(n_accounts=600, seed=3), path)
    con = connect(path)
    quality.build_clean_table(con)
    features.build_features(con)
    con.close()
    return path


@pytest.fixture()
def db_copy(small_db, tmp_path):
    p = tmp_path / "copy.db"
    shutil.copy(small_db, p)
    return p


@pytest.fixture(scope="session")
def detectors(small_db):
    df = features.load_features(connect(small_db))
    train, val, _ = time_split(df)
    return fit_detectors(train, val)


@pytest.fixture()
def con_ro(small_db):
    con = connect(small_db, read_only=True)
    yield con
    con.close()


@pytest.fixture(scope="session")
def alert_id(small_db):
    """A session from the test period with a high-ish score feature profile."""
    con = connect(small_db)
    row = con.execute("SELECT session_id FROM features WHERE ip_gps_km > 500 ORDER BY ts DESC LIMIT 1").fetchone()
    return row["session_id"]
