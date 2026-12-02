from common import *
import seaborn as sns
d = read_analysis()
all_days = read_daily()
hourly = pd.read_csv(OUT / 'hourly.csv')
h = hourly.loc[(hourly.year >= 2023) & hourly.complete].copy()
numeric = ['pm25', 'pm10', 'no2', 'temperature', 'wind', 'humidity']
description = d[numeric].describe(percentiles=[.05, .25, .5, .75, .95]).T
description['skew'] = d[numeric].skew()
description.to_csv(OUT / 'descriptive.csv')
groups = d.groupby('heating').pm25.agg(['count', 'mean', 'median', 'std'])
groups.to_csv(OUT / 'season_summary.csv')
monthly = d.groupby('month').pm25.agg(['count', 'mean', 'median'])
monthly.to_csv(OUT / 'monthly.csv')
all_days.groupby('year').agg(days=('valid_day', 'sum'), pm25=('pm25', 'mean')).to_csv(OUT / 'year_summary.csv')
pivot = h.pivot_table(index='hour', columns='month', values='pm25', aggfunc='mean')
pivot.to_csv(OUT / 'pivot_hour_month.csv')
correlations = d[numeric].corr()
correlations.to_csv(OUT / 'correlations.csv')
print(description.round(2)); print(groups.round(2))

fig, ax = plt.subplots(figsize=(10, 3.4))
v = all_days.loc[all_days.valid_day].set_index('date').pm25
ax.plot(v.index, v, color='#aab8ca', lw=.65, label='Суточное среднее')
ax.plot(v.index, v.rolling(30, min_periods=20).mean(), color=COLORS[0], lw=2,
    label='Среднее за 30 дней')
ax.set(xlabel='Дата, местное время Алматы', ylabel='PM2.5, мкг/м³',
    title='PM2.5: доступная часть 2022 года и полные 2023–2025')
ax.legend(frameon=False, fontsize=9)
savefig('01_timeline.png')

fig, ax = plt.subplots(figsize=(8, 3.6))
sns.histplot(data=d, x='pm25', bins=35, color=COLORS[0], ax=ax)
ax.axvline(d.pm25.mean(), c=COLORS[1], label=f'Среднее {d.pm25.mean():.1f}')
ax.axvline(d.pm25.median(), c=COLORS[2], label=f'Медиана {d.pm25.median():.1f}')
ax.set(xlabel='Среднесуточный PM2.5, мкг/м³', ylabel='Количество дней', title='Распределение, 2023–2025')
ax.legend(frameon=False); savefig('02_distribution.png')

fig, ax = plt.subplots(figsize=(8, 3.6))
sns.boxplot(data=d, x='season', y='pm25', order=['Зима', 'Весна', 'Лето', 'Осень'],
    color='#b9d2eb', ax=ax)
ax.set(xlabel='Сезон', ylabel='Суточный PM2.5, мкг/м³', title='Разброс внутри сезонов, 2023–2025')
savefig('03_seasons.png')
fig, ax = plt.subplots(figsize=(8, 3.6))
ax.bar(monthly.index, monthly['mean'], color=[COLORS[1] if m in [11,12,1,2,3] else COLORS[0] for m in monthly.index])
ax.set(xticks=range(1,13), xlabel='Месяц', ylabel='PM2.5, мкг/м³', title='Средние по месяцам, 2023–2025')
savefig('04_months.png')

fig, ax = plt.subplots(figsize=(8, 4))
sns.heatmap(pivot, cmap='YlOrBr', ax=ax, cbar_kws={'label': 'PM2.5, мкг/м³'})
ax.set(xlabel='Месяц', ylabel='Местный час', title='Час × месяц, 2023–2025')
savefig('05_hour_month.png')
fig, ax = plt.subplots(figsize=(8, 3.6))
sns.regplot(data=d, x='temperature', y='pm25', ci=None,
    scatter_kws={'alpha':.2, 's':10}, line_kws={'color':COLORS[1]}, ax=ax)
ax.set(xlabel='Среднесуточная температура, °C', ylabel='PM2.5, мкг/м³', title='Температура и PM2.5, 2023–2025')
savefig('06_temperature.png')
fig, ax = plt.subplots(figsize=(8, 4))
sns.heatmap(correlations, annot=True, fmt='.2f', cmap='vlag', center=0, vmin=-1, vmax=1, ax=ax)
ax.set_title('Корреляции суточных средних, 2023–2025')
savefig('07_correlations.png')

summary = dict(period='2023–2025', n=len(d), mean=float(d.pm25.mean()), median=float(d.pm25.median()),
    heating=float(groups.loc[1,'mean']), non_heating=float(groups.loc[0,'mean']),
    ratio=float(groups.loc[1,'mean']/groups.loc[0,'mean']),
    january=float(monthly.loc[1,'mean']), july=float(monthly.loc[7,'mean']),
    dirtiest_month=int(monthly['mean'].idxmax()), cleanest_month=int(monthly['mean'].idxmin()),
    correlation_temperature=float(correlations.loc['pm25','temperature']),
    high_days=int(d.high_pm.sum()), high_share=float(d.high_pm.mean()),
    winter=float(d.loc[d.season.eq('Зима'),'pm25'].mean()),
    summer=float(d.loc[d.season.eq('Лето'),'pm25'].mean()))
write_json('summary.json', summary)
print(summary)
