from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
COMMON = dict(latitude=43.2389, longitude=76.8897, start_date='2021-12-31',
              end_date='2026-01-01', timezone='UTC')
SOURCES = {
    'air_quality_utc.json': ('https://air-quality-api.open-meteo.com/v1/air-quality',
        dict(COMMON, hourly='pm2_5,pm10,nitrogen_dioxide', domains='cams_global')),
    'weather.json': ('https://archive-api.open-meteo.com/v1/archive',
        dict(COMMON, hourly='temperature_2m,relative_humidity_2m,wind_speed_10m',
             wind_speed_unit='ms', models='era5')),
}

def download():
    RAW.mkdir(parents=True, exist_ok=True)
    manifest_path = RAW / 'manifest.json'
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    session = requests.Session()
    session.mount('https://', HTTPAdapter(max_retries=Retry(total=3, backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504])))
    for filename, (url, params) in SOURCES.items():
        path = RAW / filename
        if not path.exists():
            response = session.get(url, params=params, timeout=180)
            response.raise_for_status()
            payload = response.json()
            if 'hourly' not in payload:
                raise ValueError(payload)
            path.write_bytes(response.content)
            fetched = datetime.now(timezone.utc).isoformat()
        else:

            fetched = manifest.get(filename, {}).get('retrieved_utc',
                datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if filename in manifest and manifest[filename]['sha256'] != digest:
            raise ValueError(f'Raw snapshot changed: {filename}')
        payload = json.loads(path.read_text())
        manifest[filename] = dict(url=requests.Request('GET', url, params=params).prepare().url,
            retrieved_utc=fetched, sha256=digest, rows=len(payload['hourly']['time']),
            units=payload['hourly_units'], grid={k: payload.get(k) for k in
            ['latitude', 'longitude', 'elevation', 'timezone']})
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print('Snapshots and SHA-256 verified.')
    return manifest

if __name__ == '__main__':
    download()
