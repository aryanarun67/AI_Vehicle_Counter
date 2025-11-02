import os
import pandas as pd
from datetime import datetime

class Reporter:
    def __init__(self, report_folder='./outputs/reports'):
        self.report_folder = report_folder
        os.makedirs(self.report_folder, exist_ok=True)

    def save_hourly(self, counts, timestamp=None):
        ts = timestamp or datetime.now()
        fname = ts.strftime('hourly_report_%Y%m%d_%H.csv')
        full = os.path.join(self.report_folder, fname)
        df = pd.DataFrame([{'timestamp': ts.isoformat(), **counts}])
        if os.path.exists(full):
            df.to_csv(full, mode='a', header=False, index=False)
        else:
            df.to_csv(full, index=False)
        return full
