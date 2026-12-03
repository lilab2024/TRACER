import pandas as pd
from settings import DATA, SCENARIO
NORMAL = DATA / 'normal'
ATTACK = DATA / SCENARIO

def read(path):
    return pd.read_csv(path, sep=r'\s+')

def save(frame, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, sep='\t', index=False, float_format='%.6f')
