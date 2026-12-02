"""Small hand-built demo suites (Chinook download + synthetic schools/finance SQLite). Test data, not app code."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import httpx

from adk_nl2sql.evaluation import BirdBenchmarkItem


def fetch_public_chinook_bird_suite(cache_dir: str | Path) -> tuple[dict[str, str], list[BirdBenchmarkItem]]:
    """
    Downloads the public 11-table Chinook enterprise SQLite DB (`Artist`, `Album`, `Track`,
    `Invoice`, `InvoiceLine`, `Customer`, `Employee`, `Genre`, `MediaType`, `Playlist`,
    `PlaylistTrack`) and pairs it with 10 BIRD-format analytical SQL questions (including
    `evidence` formulas, `1:N` `Invoice`/`InvoiceLine` traps, and templated regional pairs).
    """
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    sqlite_file = cdir / "Chinook_Sqlite.sqlite"

    if not sqlite_file.exists():
        url = "https://github.com/lerocha/chinook-database/raw/master/ChinookDatabase/DataSources/Chinook_Sqlite.sqlite"
        with httpx.Client(follow_redirects=True, timeout=30.0) as client:
            resp = client.get(url)
            resp.raise_for_status()
            sqlite_file.write_bytes(resp.content)

    items = [
        BirdBenchmarkItem(
            question_id="chinook_01",
            db_id="chinook",
            difficulty="simple",
            question="What is the total invoice billing amount for customers in USA in 2011?",
            evidence="Invoice total is stored in Invoice.Total; filter BillingCountry = 'USA' and InvoiceDate in year 2011.",
            gold_sql="SELECT SUM(Total) FROM Invoice WHERE BillingCountry = 'USA' AND InvoiceDate >= '2011-01-01' AND InvoiceDate < '2012-01-01'",
        ),
        BirdBenchmarkItem(
            question_id="chinook_02",
            db_id="chinook",
            difficulty="moderate",
            question="List the top 3 genres by total track units sold, returning Genre Name and total quantity sold.",
            evidence="Units sold is SUM(InvoiceLine.Quantity).",
            gold_sql=(
                "SELECT g.Name, SUM(il.Quantity) AS total_qty "
                "FROM InvoiceLine il "
                "JOIN Track t ON il.TrackId = t.TrackId "
                "JOIN Genre g ON t.GenreId = g.GenreId "
                "GROUP BY g.GenreId, g.Name "
                "ORDER BY total_qty DESC LIMIT 3"
            ),
        ),
        BirdBenchmarkItem(
            question_id="chinook_03",
            db_id="chinook",
            difficulty="challenging",
            question="For invoices in Germany, what is the total invoice header amount and total line quantity sold?",
            evidence="Invoice to InvoiceLine is a 1:N relationship on InvoiceId; summing Invoice.Total directly after joining InvoiceLine multiplies Invoice.Total! Pre-aggregate InvoiceLine by InvoiceId first.",
            gold_sql=(
                "WITH line_agg AS (SELECT InvoiceId, SUM(Quantity) AS qty FROM InvoiceLine GROUP BY InvoiceId) "
                "SELECT SUM(i.Total), SUM(l.qty) "
                "FROM Invoice i LEFT JOIN line_agg l ON i.InvoiceId = l.InvoiceId "
                "WHERE i.BillingCountry = 'Germany'"
            ),
        ),
        BirdBenchmarkItem(
            question_id="chinook_04",
            db_id="chinook",
            difficulty="moderate",
            question="How many distinct customers are assigned to support representative Jane Peacock?",
            evidence="Customer.SupportRepId joins to Employee.EmployeeId where FirstName = 'Jane' and LastName = 'Peacock'.",
            gold_sql=(
                "SELECT COUNT(DISTINCT c.CustomerId) "
                "FROM Customer c JOIN Employee e ON c.SupportRepId = e.EmployeeId "
                "WHERE e.FirstName = 'Jane' AND e.LastName = 'Peacock'"
            ),
        ),
        BirdBenchmarkItem(
            question_id="chinook_05",
            db_id="chinook",
            difficulty="challenging",
            question="What percentage of all tracks belong to the 'MPEG audio file' media type?",
            evidence="Percentage = CAST(COUNT(CASE WHEN MediaType.Name = 'MPEG audio file' THEN 1 END) AS REAL) * 100.0 / COUNT(*).",
            gold_sql=(
                "SELECT CAST(SUM(CASE WHEN m.Name = 'MPEG audio file' THEN 1 ELSE 0 END) AS REAL) * 100.0 / COUNT(*) "
                "FROM Track t JOIN MediaType m ON t.MediaTypeId = m.MediaTypeId"
            ),
        ),
        BirdBenchmarkItem(
            question_id="chinook_06",
            db_id="chinook",
            difficulty="moderate",
            question="Which artist has the most albums in the catalog? Return only the Artist Name.",
            evidence="Join Artist and Album on ArtistId, order by album count descending, limit 1.",
            gold_sql=(
                "SELECT ar.Name FROM Artist ar JOIN Album al ON ar.ArtistId = al.ArtistId "
                "GROUP BY ar.ArtistId, ar.Name ORDER BY COUNT(al.AlbumId) DESC LIMIT 1"
            ),
        ),
        # Second-half structural & entity-variant questions testing continual self-learning & template reuse!
        BirdBenchmarkItem(
            question_id="chinook_07",
            db_id="chinook",
            difficulty="simple",
            question="What is the total invoice billing amount for customers in Canada in 2012?",
            evidence="Invoice total is stored in Invoice.Total; filter BillingCountry = 'Canada' and InvoiceDate in year 2012.",
            gold_sql="SELECT SUM(Total) FROM Invoice WHERE BillingCountry = 'Canada' AND InvoiceDate >= '2012-01-01' AND InvoiceDate < '2013-01-01'",
        ),
        BirdBenchmarkItem(
            question_id="chinook_08",
            db_id="chinook",
            difficulty="challenging",
            question="For invoices in France, what is the total invoice header amount and total line quantity sold?",
            evidence="Invoice to InvoiceLine is a 1:N relationship on InvoiceId; pre-aggregate InvoiceLine by InvoiceId before joining Invoice.",
            gold_sql=(
                "WITH line_agg AS (SELECT InvoiceId, SUM(Quantity) AS qty FROM InvoiceLine GROUP BY InvoiceId) "
                "SELECT SUM(i.Total), SUM(l.qty) "
                "FROM Invoice i LEFT JOIN line_agg l ON i.InvoiceId = l.InvoiceId "
                "WHERE i.BillingCountry = 'France'"
            ),
        ),
    ]
    return {"chinook": str(sqlite_file)}, items


def build_bird_enterprise_dirty_suite(work_dir: str | Path) -> tuple[dict[str, str], list[BirdBenchmarkItem]]:
    """
    Creates two realistic BIRD-style dirty-value SQLite databases on disk modeled directly after
    BIRD's `california_schools` and `financial` domains (dirty codes, `1:N` fan-out tables,
    floating-point rate formulas, and unnormalized string values) — runnable 100% offline or
    against live Gemini models!
    """
    wdir = Path(work_dir)
    wdir.mkdir(parents=True, exist_ok=True)
    schools_db = wdir / "bird_schools.sqlite"
    finance_db = wdir / "bird_finance.sqlite"

    # 1. Build `bird_schools.sqlite` (modeled on BIRD California Schools: frpm + schools + satscores)
    if schools_db.exists():
        schools_db.unlink()
    sconn = sqlite3.connect(str(schools_db))
    sconn.executescript(
        """
        CREATE TABLE schools (
            CDSCode TEXT PRIMARY KEY,
            SchoolName TEXT,
            County TEXT,
            CharterFlag INTEGER,
            StatusType TEXT
        );
        INSERT INTO schools VALUES
            ('01-1001', ' Alameda Science High', 'Alameda', 1, 'STATUS_ACTIVE'),
            ('01-1002', 'Oakland Tech High', 'Alameda', 0, 'STATUS_ACTIVE'),
            ('19-2001', 'LA Downtown Magnet', 'Los Angeles', 1, 'STATUS_ACTIVE'),
            ('19-2002', 'Pasadena Closed Prep', 'Los Angeles', 0, 'STATUS_MERGED'),
            ('37-3001', 'San Diego Harbor Charter', 'San Diego', 1, 'STATUS_ACTIVE');

        CREATE TABLE frpm (
            CDSCode TEXT,
            AcademicYear INTEGER,
            FreeMealCount INTEGER,
            Enrollment INTEGER,
            FOREIGN KEY (CDSCode) REFERENCES schools(CDSCode)
        );
        INSERT INTO frpm VALUES
            ('01-1001', 2025, 180, 600),
            ('01-1002', 2025, 900, 1500),
            ('19-2001', 2025, 640, 800),
            ('19-2002', 2025, 200, 400),
            ('37-3001', 2025, 350, 700),
            ('01-1001', 2026, 210, 600),
            ('01-1002', 2026, 930, 1550),
            ('19-2001', 2026, 680, 850),
            ('37-3001', 2026, 360, 720);

        CREATE TABLE satscores (
            CDSCode TEXT,
            AvgMathScr INTEGER,
            AvgReadScr INTEGER,
            NumTstTakr INTEGER,
            FOREIGN KEY (CDSCode) REFERENCES schools(CDSCode)
        );
        INSERT INTO satscores VALUES
            ('01-1001', 640, 620, 190),
            ('01-1002', 540, 530, 420),
            ('19-2001', 610, 605, 260),
            ('37-3001', 590, 580, 210);
        """
    )
    sconn.commit()
    sconn.close()

    # 2. Build `bird_finance.sqlite` (dirty region codes + 1:N loan <-> loan_installments fan-out!)
    if finance_db.exists():
        finance_db.unlink()
    fconn = sqlite3.connect(str(finance_db))
    fconn.executescript(
        """
        CREATE TABLE accounts (
            account_id INTEGER PRIMARY KEY,
            client_name TEXT,
            region_code TEXT,
            account_tier TEXT
        );
        INSERT INTO accounts VALUES
            (1, 'Rheinmetall AG', 'EU_DACH', 'ENT'),
            (2, 'SAP SE', 'EU_DACH', 'ENT'),
            (3, 'Barclays PLC', 'EU_MEA', 'ENT'),
            (4, 'Shopify Inc', 'NA', 'ENT'),
            (5, 'Bavaria Tools', 'EU_DACH', 'MM');

        CREATE TABLE loans (
            loan_id INTEGER PRIMARY KEY,
            account_id INTEGER,
            issue_year INTEGER,
            principal_usd REAL,
            loan_status TEXT,
            FOREIGN KEY (account_id) REFERENCES accounts(account_id)
        );
        INSERT INTO loans VALUES
            (101, 1, 2025, 500000.0, 'ACTIVE'),
            (102, 2, 2026, 800000.0, 'ACTIVE'),
            (103, 3, 2026, 600000.0, 'ACTIVE'),
            (104, 4, 2026, 900000.0, 'ACTIVE'),
            (105, 5, 2026, 200000.0, 'VOIDED'),
            (106, 3, 2025, 450000.0, 'ACTIVE');

        CREATE TABLE loan_installments (
            installment_id INTEGER PRIMARY KEY,
            loan_id INTEGER,
            paid_usd REAL,
            FOREIGN KEY (loan_id) REFERENCES loans(loan_id)
        );
        INSERT INTO loan_installments VALUES
            (1, 101, 100000.0),
            (2, 101, 150000.0),
            (3, 102, 200000.0),
            (4, 102, 200000.0),
            (5, 103, 300000.0);
        """
    )
    fconn.commit()
    fconn.close()

    items = [
        BirdBenchmarkItem(
            question_id="bird_ent_01",
            db_id="bird_schools",
            difficulty="moderate",
            question="What is the highest eligible free meal rate in 2025 among active charter schools?",
            evidence="Eligible free meal rate = CAST(FreeMealCount AS REAL) / Enrollment; active school means StatusType = 'STATUS_ACTIVE' and charter school means CharterFlag = 1.",
            gold_sql=(
                "SELECT MAX(CAST(f.FreeMealCount AS REAL) / f.Enrollment) "
                "FROM frpm f JOIN schools s ON f.CDSCode = s.CDSCode "
                "WHERE f.AcademicYear = 2025 AND s.StatusType = 'STATUS_ACTIVE' AND s.CharterFlag = 1"
            ),
        ),
        BirdBenchmarkItem(
            question_id="bird_ent_02",
            db_id="bird_schools",
            difficulty="simple",
            question="Return the County and average SAT Math score for active schools in Alameda county.",
            evidence="Active school has StatusType = 'STATUS_ACTIVE'.",
            gold_sql=(
                "SELECT s.County, AVG(sat.AvgMathScr) "
                "FROM schools s JOIN satscores sat ON s.CDSCode = sat.CDSCode "
                "WHERE s.StatusType = 'STATUS_ACTIVE' AND s.County = 'Alameda' "
                "GROUP BY s.County"
            ),
        ),
        BirdBenchmarkItem(
            question_id="bird_ent_03",
            db_id="bird_finance",
            difficulty="moderate",
            question="What is the total active loan principal in USD for accounts in DACH in 2026?",
            evidence="Active loan means loan_status = 'ACTIVE'. Note: DACH is stored under accounts.region_code.",
            gold_sql=(
                "SELECT SUM(l.principal_usd) "
                "FROM loans l JOIN accounts a ON l.account_id = a.account_id "
                "WHERE l.loan_status = 'ACTIVE' AND a.region_code = 'EU_DACH' AND l.issue_year = 2026"
            ),
        ),
        BirdBenchmarkItem(
            question_id="bird_ent_04",
            db_id="bird_finance",
            difficulty="challenging",
            question="By region_code, return total active loan principal and total installment amount paid in 2026.",
            evidence="loans to loan_installments is 1:N on loan_id; pre-aggregate loan_installments by loan_id before joining to avoid multiplying principal_usd. Filter loan_status = 'ACTIVE' and issue_year = 2026.",
            gold_sql=(
                "WITH inst_agg AS (SELECT loan_id, SUM(paid_usd) AS paid FROM loan_installments GROUP BY loan_id) "
                "SELECT a.region_code, SUM(l.principal_usd), COALESCE(SUM(i.paid), 0) "
                "FROM loans l "
                "JOIN accounts a ON l.account_id = a.account_id "
                "LEFT JOIN inst_agg i ON l.loan_id = i.loan_id "
                "WHERE l.loan_status = 'ACTIVE' AND l.issue_year = 2026 "
                "GROUP BY a.region_code ORDER BY SUM(l.principal_usd) DESC"
            ),
        ),
        # Second-half follow-on items to measure Protocol B self-learning & template acceleration!
        BirdBenchmarkItem(
            question_id="bird_ent_05",
            db_id="bird_schools",
            difficulty="moderate",
            question="What is the highest eligible free meal rate in 2026 among active charter schools?",
            evidence="Eligible free meal rate = CAST(FreeMealCount AS REAL) / Enrollment; active school means StatusType = 'STATUS_ACTIVE' and charter school means CharterFlag = 1.",
            gold_sql=(
                "SELECT MAX(CAST(f.FreeMealCount AS REAL) / f.Enrollment) "
                "FROM frpm f JOIN schools s ON f.CDSCode = s.CDSCode "
                "WHERE f.AcademicYear = 2026 AND s.StatusType = 'STATUS_ACTIVE' AND s.CharterFlag = 1"
            ),
        ),
        BirdBenchmarkItem(
            question_id="bird_ent_06",
            db_id="bird_finance",
            difficulty="moderate",
            question="What is the total active loan principal in USD for accounts in DACH in 2025?",
            evidence="Active loan means loan_status = 'ACTIVE'.",
            gold_sql=(
                "SELECT SUM(l.principal_usd) "
                "FROM loans l JOIN accounts a ON l.account_id = a.account_id "
                "WHERE l.loan_status = 'ACTIVE' AND a.region_code = 'EU_DACH' AND l.issue_year = 2025"
            ),
        ),
        BirdBenchmarkItem(
            question_id="bird_ent_07",
            db_id="bird_finance",
            difficulty="moderate",
            question="What is the total active loan principal in USD for accounts in EMEA in 2025?",
            evidence="Active loan means loan_status = 'ACTIVE'.",
            gold_sql=(
                "SELECT SUM(l.principal_usd) "
                "FROM loans l JOIN accounts a ON l.account_id = a.account_id "
                "WHERE l.loan_status = 'ACTIVE' AND a.region_code = 'EU_MEA' AND l.issue_year = 2025"
            ),
        ),
        BirdBenchmarkItem(
            question_id="bird_ent_08",
            db_id="bird_finance",
            difficulty="challenging",
            question="By account_tier, return total active loan principal and total installment amount paid in 2026.",
            evidence="Filter loan_status = 'ACTIVE' and issue_year = 2026.",
            gold_sql=(
                "WITH inst_agg AS (SELECT loan_id, SUM(paid_usd) AS paid FROM loan_installments GROUP BY loan_id) "
                "SELECT a.account_tier, SUM(l.principal_usd), COALESCE(SUM(i.paid), 0) "
                "FROM loans l "
                "JOIN accounts a ON l.account_id = a.account_id "
                "LEFT JOIN inst_agg i ON l.loan_id = i.loan_id "
                "WHERE l.loan_status = 'ACTIVE' AND l.issue_year = 2026 "
                "GROUP BY a.account_tier ORDER BY SUM(l.principal_usd) DESC"
            ),
        ),
    ]
    return {"bird_schools": str(schools_db), "bird_finance": str(finance_db)}, items
