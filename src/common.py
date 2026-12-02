from pathlib import Path
import json
import random
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw'
OUT = ROOT / 'data/processed'
FIG = ROOT / 'reports/figures'
for folder in [OUT, FIG]:
    folder.mkdir(parents=True, exist_ok=True)
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 11,
    'axes.spines.top': False, 'axes.spines.right': False, 'figure.dpi': 120})
COLORS = ['#2B6CB0', '#C36B32', '#238477', '#142E4F']

def savefig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=180, bbox_inches='tight', facecolor='white')
    plt.close()

def read_daily():
    return pd.read_csv(OUT / 'daily.csv', parse_dates=['date'])

def read_analysis():

    d = read_daily()
    return d.loc[(d.year >= 2023) & d.valid_day].copy()

def write_json(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2,
        allow_nan=False, default=lambda v: v.item() if hasattr(v, 'item') else str(v)))
