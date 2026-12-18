
import sqlite3
import uuid
from pathlib import Path
from datetime import datetime

# Database location
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

DB_PATH = DATA_DIR / "ecosort_prototype.db"


def get_connection():
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    connection = get_connection()
    cursor = connection.cursor()

    # Pickup request records
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS pickup_requests (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_code TEXT UNIQUE NOT NULL,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            phone TEXT NOT NULL,
            address TEXT NOT NULL,
            item_category TEXT NOT NULL,
            quantity INTEGER NOT NULL,
            pickup_date TEXT NOT NULL,
            pickup_time TEXT NOT NULL,
            notes TEXT,
            status TEXT DEFAULT 'Demo Request Received',
            created_at TEXT NOT NULL
        )
    """)

    # Demo certificate records
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS certificates (
            certificate_id TEXT PRIMARY KEY,
            request_code TEXT,
            holder_name TEXT NOT NULL,
            item_category TEXT NOT NULL,
            item_description TEXT,
            created_at TEXT NOT NULL,
            status TEXT DEFAULT 'DEMO - NOT VERIFIED'
        )
    """)

    connection.commit()
    connection.close()


def save_pickup_request(data):
    connection = get_connection()
    cursor = connection.cursor()

    request_code = "ECO-" + uuid.uuid4().hex[:8].upper()

    cursor.execute("""
        INSERT INTO pickup_requests (
            request_code, name, email, phone, address,
            item_category, quantity, pickup_date,
            pickup_time, notes, status, created_at
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, (
        request_code,
        data["name"],
        data["email"],
        data["phone"],
        data["address"],
        data["item_category"],
        data["quantity"],
        data["pickup_date"],
        data["pickup_time"],
        data.get("notes", ""),
        "Demo Request Received",
        datetime.now().isoformat(timespec="seconds")
    ))

    connection.commit()
    connection.close()

    return request_code


def get_pickup_requests():
    connection = get_connection()

    rows = connection.execute("""
        SELECT * FROM pickup_requests
        ORDER BY id DESC
    """).fetchall()

    connection.close()

    return [dict(row) for row in rows]


def save_demo_certificate(data):
    connection = get_connection()

    certificate_id = "ECO-CERT-" + uuid.uuid4().hex[:8].upper()

    connection.execute("""
        INSERT INTO certificates (
            certificate_id, request_code, holder_name,
            item_category, item_description, created_at, status
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
    """, (
        certificate_id,
        data.get("request_code", ""),
        data["holder_name"],
        data["item_category"],
        data.get("item_description", ""),
        datetime.now().isoformat(timespec="seconds"),
        "DEMO - NOT VERIFIED"
    ))

    connection.commit()
    connection.close()

    return certificate_id


def get_certificates():
    connection = get_connection()

    rows = connection.execute("""
        SELECT * FROM certificates
        ORDER BY created_at DESC
    """).fetchall()

    connection.close()

    return [dict(row) for row in rows]


def get_certificate(certificate_id):
    connection = get_connection()

    row = connection.execute("""
        SELECT * FROM certificates
        WHERE certificate_id = ?
    """, (certificate_id,)).fetchone()

    connection.close()

    return dict(row) if row else None


# Create database tables
init_db()
