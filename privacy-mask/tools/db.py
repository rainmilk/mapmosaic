"""数据中心：SQLite 留痕，支持查询/回溯/更正。
阶段 2 会扩展 Web 查询；阶段 1 先建表 + 写入能力。"""
import os
import sqlite3
from datetime import datetime


SCHEMA = """
CREATE TABLE IF NOT EXISTS frames (
  frame_id INTEGER PRIMARY KEY AUTOINCREMENT,
  video_id TEXT NOT NULL,
  ts_ms INTEGER,
  frame_no INTEGER,
  source_path TEXT,
  saved_path TEXT,
  model_ver TEXT,
  mosaic_mode TEXT,
  created_at TEXT
);
CREATE TABLE IF NOT EXISTS detections (
  det_id INTEGER PRIMARY KEY AUTOINCREMENT,
  frame_id INTEGER NOT NULL,
  cls TEXT NOT NULL,
  x1 REAL, y1 REAL, x2 REAL, y2 REAL,
  conf REAL,
  mask_area INTEGER,
  FOREIGN KEY(frame_id) REFERENCES frames(frame_id)
);
CREATE TABLE IF NOT EXISTS corrections (
  corr_id INTEGER PRIMARY KEY AUTOINCREMENT,
  det_id INTEGER NOT NULL,
  old_cls TEXT, new_cls TEXT,
  old_box TEXT, new_box TEXT,
  operator TEXT,
  ts TEXT,
  FOREIGN KEY(det_id) REFERENCES detections(det_id)
);
CREATE TABLE IF NOT EXISTS model_versions (
  ver TEXT PRIMARY KEY,
  weights_path TEXT,
  metrics_json TEXT,
  active INTEGER DEFAULT 0,
  created_at TEXT
);
CREATE INDEX IF NOT EXISTS idx_det_frame ON detections(frame_id);
CREATE INDEX IF NOT EXISTS idx_fram_video ON frames(video_id);
"""


class DataCenter:
    def __init__(self, db_path='data/records/inference.db'):
        os.makedirs(os.path.dirname(db_path), exist_ok=True)
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.executescript(SCHEMA)
        self.conn.commit()

    def add_frame(self, video_id, frame_no, ts_ms, source_path, saved_path,
                  model_ver, mosaic_mode):
        cur = self.conn.execute(
            """INSERT INTO frames
               (video_id, ts_ms, frame_no, source_path, saved_path, model_ver,
                mosaic_mode, created_at)
               VALUES (?,?,?,?,?,?,?,?)""",
            (video_id, ts_ms, frame_no, source_path, saved_path, model_ver,
             mosaic_mode, datetime.now().isoformat()),
        )
        return cur.lastrowid

    def add_detection(self, frame_id, cls, box, conf, mask_area=0):
        x1, y1, x2, y2 = box
        cur = self.conn.execute(
            """INSERT INTO detections
               (frame_id, cls, x1, y1, x2, y2, conf, mask_area)
               VALUES (?,?,?,?,?,?,?,?)""",
            (frame_id, cls, float(x1), float(y1), float(x2), float(y2),
             float(conf), int(mask_area)),
        )
        return cur.lastrowid

    def correct_detection(self, det_id, new_cls=None, new_box=None, operator='human'):
        row = self.conn.execute(
            "SELECT cls,x1,y1,x2,y2 FROM detections WHERE det_id=?", (det_id,)
        ).fetchone()
        if row is None:
            raise KeyError('det_id not found: %s' % det_id)
        old_cls = row[0]
        old_box = ','.join(str(v) for v in row[1:5])
        self.conn.execute(
            """INSERT INTO corrections
               (det_id, old_cls, new_cls, old_box, new_box, operator, ts)
               VALUES (?,?,?,?,?,?,?)""",
            (det_id, old_cls, new_cls, old_box,
             ','.join(str(v) for v in new_box) if new_box else old_box,
             operator, datetime.now().isoformat()),
        )
        if new_cls:
            self.conn.execute("UPDATE detections SET cls=? WHERE det_id=?", (new_cls, det_id))
        if new_box:
            x1, y1, x2, y2 = new_box
            self.conn.execute(
                "UPDATE detections SET x1=?,y1=?,x2=?,y2=? WHERE det_id=?",
                (float(x1), float(y1), float(x2), float(y2), det_id),
            )
        self.conn.commit()

    def register_model(self, ver, weights_path, metrics_json=None, active=False):
        self.conn.execute(
            """INSERT OR REPLACE INTO model_versions
               (ver, weights_path, metrics_json, active, created_at)
               VALUES (?,?,?,?,?)""",
            (ver, weights_path, metrics_json, 1 if active else 0,
             datetime.now().isoformat()),
        )
        if active:
            self.conn.execute("UPDATE model_versions SET active=0 WHERE ver<>?", (ver,))
        self.conn.commit()

    def stats(self):
        out = {}
        for table in ('frames', 'detections', 'corrections', 'model_versions'):
            out[table] = self.conn.execute("SELECT COUNT(*) FROM %s" % table).fetchone()[0]
        out['by_class'] = dict(self.conn.execute(
            "SELECT cls, COUNT(*) FROM detections GROUP BY cls"
        ).fetchall())
        return out

    def close(self):
        self.conn.close()
