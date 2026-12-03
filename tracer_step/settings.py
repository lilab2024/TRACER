from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'outputs'
SCENARIO = 'maa'  # ba, dpa, ma, pa, fa, maa
EPOCHS = 60
TORCH_THREADS = 8
