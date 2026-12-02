from common import *
from download_data import download
manifest = download()

tables = {}
profile = []
for filename in ['air_quality_utc.json', 'weather.json']:
    payload = json.loads((RAW / filename).read_text())
    frame = pd.DataFrame(payload['hourly'])
    tables[filename] = frame
    print(filename, frame.shape)
    print(frame.dtypes)
    for col in frame:
        profile.append(dict(source=filename, variable=col, dtype=str(frame[col].dtype),
            rows=len(frame), missing=int(frame[col].isna().sum()),
            unique=int(frame[col].nunique()), duplicate_time=int(frame.time.duplicated().sum())))
pd.DataFrame(profile).to_csv(OUT / 'raw_profile.csv', index=False)

air = tables['air_quality_utc.json']
print('Первый полный час:', air.dropna().time.iloc[0])
print('Пропуски по годам:')
print(air.assign(year=air.time.str[:4]).groupby('year').pm2_5.agg(['size', 'count']))

air.loc[air.pm2_5.isna() & air.time.str.startswith('2022')].head(5).to_csv(
    OUT / 'dirty_examples.csv', index=False)
