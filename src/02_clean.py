from common import *

def load(name, rename):
    d = pd.DataFrame(json.loads((RAW / name).read_text())['hourly']).rename(columns=rename)
    d['time_utc'] = pd.to_datetime(d.pop('time'), utc=True)
    if d.time_utc.duplicated().any():
        raise ValueError('Duplicate UTC keys: investigate instead of silently dropping')
    return d

air = load('air_quality_utc.json', {'pm2_5': 'pm25', 'nitrogen_dioxide': 'no2'})
weather = load('weather.json', {'temperature_2m': 'temperature',
    'relative_humidity_2m': 'humidity', 'wind_speed_10m': 'wind'})
assert air.time_utc.is_unique and weather.time_utc.is_unique

joined = air.merge(weather, on='time_utc', how='outer', validate='one_to_one', indicator=True)
assert joined['_merge'].eq('both').all(), 'Different hourly grids'
joined = joined.drop(columns='_merge').sort_values('time_utc')
local = joined.time_utc.dt.tz_convert('Asia/Almaty')
joined['time_local'] = local
joined = joined.loc[local.dt.year.between(2022, 2025)].copy()
joined['date'] = joined.time_local.dt.tz_localize(None).dt.normalize()
joined['year'] = joined.time_local.dt.year
joined['month'] = joined.time_local.dt.month
joined['hour'] = joined.time_local.dt.hour
joined['heating'] = joined.month.isin([11, 12, 1, 2, 3]).astype(int)
joined['season'] = np.select([joined.month.isin([12, 1, 2]), joined.month.isin([3, 4, 5]),
    joined.month.isin([6, 7, 8])], ['Зима', 'Весна', 'Лето'], default='Осень')

numeric = ['pm25', 'pm10', 'no2', 'temperature', 'humidity', 'wind']
invalid = {}
for col in numeric:
    bad = ~np.isfinite(joined[col]) & joined[col].notna()
    if col in ['pm25', 'pm10', 'no2', 'wind']:
        bad |= joined[col].lt(0)
    if col == 'humidity':
        bad |= ~joined[col].between(0, 100) & joined[col].notna()
    if col == 'temperature':
        bad |= ~joined[col].between(-70, 60) & joined[col].notna()
    invalid[col] = int(bad.sum())
    joined.loc[bad, col] = np.nan
joined['complete'] = joined[numeric].notna().all(axis=1)
q1, q3 = joined.pm25.quantile([.25, .75])
upper = q3 + 1.5 * (q3 - q1)
joined['pm25_outlier'] = joined.pm25.gt(upper)

joined.to_csv(OUT / 'hourly.csv', index=False)

daily = joined.groupby('date').agg(
    **{col: (col, 'mean') for col in numeric},
    expected_hours=('time_utc', 'size'), valid_hours=('complete', 'sum'),
    pm25_hours=('pm25', 'count'), year=('year', 'first'), month=('month', 'first'),
    heating=('heating', 'first'), season=('season', 'first'),
    outlier_hours=('pm25_outlier', 'sum')).reset_index()
daily['coverage'] = daily.valid_hours / daily.expected_hours
daily['valid_day'] = daily.coverage.ge(.75)
daily['high_pm'] = daily.pm25.gt(35).astype(int)

daily['wind_band'] = pd.cut(daily.wind, [-np.inf, 1, 2, np.inf],
    labels=['<1 м/с', '1–2 м/с', '>2 м/с'], right=False)
daily.to_csv(OUT / 'daily.csv', index=False)
quality = dict(expected_hours=len(joined), complete_hours=int(joined.complete.sum()),
    missing_pm25=int(joined.pm25.isna().sum()), invalid_values=invalid,
    duplicate_utc=int(joined.time_utc.duplicated().sum()),
    duplicated_wall_clock=int(joined.time_local.dt.tz_localize(None).duplicated().sum()),
    iqr_upper=float(upper), outlier_hours=int(joined.pm25_outlier.sum()),
    first_valid=str(joined.loc[joined.complete, 'time_local'].iloc[0]),
    valid_days=int(daily.valid_day.sum()), main_days=int(((daily.year >= 2023) & daily.valid_day).sum()),
    days_25_hours=int(daily.expected_hours.eq(25).sum()),
    timezone='Asia/Almaty (IANA historical rules)')
write_json('quality.json', quality)
print(pd.Series(quality))
assert len(joined) == 35065
assert daily.loc[daily.year >= 2023, 'valid_day'].all()
