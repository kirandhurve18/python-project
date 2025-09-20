# app/db_library.py
import mysql.connector
import os

def get_db_connection():
    return mysql.connector.connect(
        host=os.environ.get("SQL_HOST", "localhost"),
        user=os.environ.get("SQL_USER", "root"),
        password=os.environ.get("SQL_PASSWORD", ""),
        database=os.environ.get("SQL_DB", "menu_service")
    )

def load_library():
    """
    Load all descriptions into a dict in the same format as library.csv was.
    Keyed as (category, item).
    """
    conn = get_db_connection()
    cursor = conn.cursor(dictionary=True)
    cursor.execute("""
        SELECT item_name, category_name, variation,
               short_desc, long_desc,
               cat_short_desc, cat_long_desc,
               veg_flag, egg_flag
        FROM menu_descriptions
    """)
    rows = cursor.fetchall()
    cursor.close()
    conn.close()

    library = {}
    for row in rows:
        key = (row["category_name"], row["item_name"])
        library[key] = {
            "item_sdesc": row["short_desc"],
            "item_ldesc": row["long_desc"],
            "cat_sdesc": row["cat_short_desc"],
            "cat_ldesc": row["cat_long_desc"],
            "veg_flag": row["veg_flag"],
            "egg_flag": row["egg_flag"],
        }
    return library


def save_library(library: dict):
    """
    Persist descriptions back into DB (upsert style).
    """
    conn = get_db_connection()
    cursor = conn.cursor()

    for (cat, item), values in library.items():
        cursor.execute("""
            INSERT INTO menu_descriptions
            (item_name, category_name, variation,
             short_desc, long_desc, cat_short_desc, cat_long_desc, veg_flag, egg_flag)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s)
            ON DUPLICATE KEY UPDATE
              short_desc=VALUES(short_desc),
              long_desc=VALUES(long_desc),
              cat_short_desc=VALUES(cat_short_desc),
              cat_long_desc=VALUES(cat_long_desc),
              veg_flag=VALUES(veg_flag),
              egg_flag=VALUES(egg_flag),
              updated_at=NOW()
        """, (
            item,
            cat,
            values.get("variation", ""),
            values.get("item_sdesc", ""),
            values.get("item_ldesc", ""),
            values.get("cat_sdesc", ""),
            values.get("cat_ldesc", ""),
            values.get("veg_flag"),
            values.get("egg_flag"),
        ))

    conn.commit()
    cursor.close()
    conn.close()
