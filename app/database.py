import sqlite3
import faiss
import numpy as np

class TumorDatabase:
    def __init__(self):
        self.conn = sqlite3.connect('tumors.db')
        self._create_tables()
        self.index = faiss.IndexFlatL2(128)  # Match model's feature dimension

    def _create_tables(self):
        self.conn.execute('''CREATE TABLE IF NOT EXISTS tumors
                            (id INTEGER PRIMARY KEY, 
                             path TEXT, 
                             risk REAL, 
                             stage INTEGER,
                             features BLOB)''')

    def add_case(self, path, risk, stage, features):
        # Store in SQLite
        self.conn.execute("INSERT INTO tumors VALUES (?, ?, ?, ?, ?)",
                         (None, path, float(risk), int(stage), features.tobytes()))
        # Add to FAISS index
        self.index.add(np.expand_dims(features, axis=0))
        self.conn.commit()