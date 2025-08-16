import sqlite3

db_PATH = r"D:\brain tumor project\brain_tumor.db"  # You can change this to a full path if needed

def connect_db():
    """Connects to the SQLite database and returns a connection object."""
    conn = sqlite3.connect(DB_PATH)
    return conn

def create_tables():
    """Creates tables for storing predictions if they don't exist."""
    conn = connect_db()
    cursor = conn.cursor()
    
    cursor.execute('''CREATE TABLE IF NOT EXISTS scan_predictions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        doctor_name TEXT,
                        patient_name TEXT,
                        predicted_tumor_type TEXT,
                        confidence TEXT,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                      )''')

    cursor.execute('''CREATE TABLE IF NOT EXISTS report_predictions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        severity TEXT,
                        next_steps TEXT,
                        timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
                      )''')

    conn.commit()
    conn.close()

if __name__ == "__main__":
    create_tables()
    print("Tables created successfully.")
