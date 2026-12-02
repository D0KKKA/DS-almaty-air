from pathlib import Path
import runpy
ROOT = Path(__file__).resolve().parent
for name in ['01_ingest_profile', '02_clean', '03_transform_eda', '04_inference_tests', '05_models']:
    print('\nRunning', name)
    runpy.run_path(str(ROOT / (name + '.py')), run_name='__main__')
