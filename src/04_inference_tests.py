from common import *
import statsmodels.formula.api as smf
d = read_analysis().reset_index(drop=True)

test1 = smf.ols('pm25 ~ heating', data=d).fit(cov_type='HAC', cov_kwds={'maxlags':7})
test2 = smf.ols('pm25 ~ temperature + wind + humidity + C(month) + C(year)', data=d).fit(
    cov_type='HAC', cov_kwds={'maxlags':7})
tests = []
for label, model, term in [('Разница отопительного и прочего периода', test1, 'heating'),
                           ('Ветер с поправкой на погоду и календарь', test2, 'wind')]:
    lo, hi = model.conf_int().loc[term]
    tests.append(dict(test=label, term=term, effect=float(model.params[term]),
        statistic=float(model.tvalues[term]), p=float(model.pvalues[term]),
        ci_low=float(lo), ci_high=float(hi), n=int(model.nobs)))
from statsmodels.stats.multitest import multipletests
adjusted = multipletests([t['p'] for t in tests], method='holm')[1]
for t, p in zip(tests, adjusted):
    t['p_holm'] = float(p)
    t['reject_05'] = bool(p < .05)
pd.DataFrame(tests).to_csv(OUT / 'hypothesis_tests.csv', index=False)
print(pd.DataFrame(tests).round(5))

def block_bootstrap(frame, block=7, repeats=3000):

    rng = np.random.default_rng(SEED)
    y = frame.pm25.to_numpy()
    heating = frame.heating.to_numpy().astype(bool)
    winter = frame.season.eq('Зима').to_numpy()
    summer = frame.season.eq('Лето').to_numpy()
    records = []
    for _ in range(repeats):
        starts = rng.integers(0, len(frame), size=int(np.ceil(len(frame)/block)))
        idx = ((starts[:,None] + np.arange(block)) % len(frame)).ravel()[:len(frame)]
        v, h, w, s = y[idx], heating[idx], winter[idx], summer[idx]
        if min(h.sum(), (~h).sum(), w.sum(), s.sum()) == 0:
            continue
        records.append([v[h].mean()-v[~h].mean(), np.median(v[w]),
            np.median(v[s]), v[w].mean(), v[s].mean()])
    return np.quantile(records, [.025,.975], axis=0)

rows = []
for block in [7, 14, 28]:
    ci = block_bootstrap(d, block=block)
    for i, name in enumerate(['heating_difference', 'winter_median', 'summer_median',
                              'winter_mean', 'summer_mean']):
        rows.append(dict(block_days=block, parameter=name, ci_low=ci[0,i], ci_high=ci[1,i]))
intervals = pd.DataFrame(rows)
intervals.to_csv(OUT / 'bootstrap_ci.csv', index=False)
print(intervals.round(2))

all_d = read_daily().query('valid_day').copy()
q1,q3=d.pm25.quantile([.25,.75]); upper=q3+1.5*(q3-q1)
checks=[]
for label, frame in [('Полные 2023–2025', d), ('Включая неполный 2022', all_d),
                     ('Без суточных IQR-выбросов', d.loc[d.pm25.le(upper)])]:
    g=frame.groupby('heating').pm25.mean()
    checks.append(dict(sample=label,n=len(frame),heating=g.loc[1],non_heating=g.loc[0],
        difference=g.loc[1]-g.loc[0], r_temperature=frame.pm25.corr(frame.temperature)))
pd.DataFrame(checks).to_csv(OUT/'sensitivity.csv',index=False)
for lag in [7,14,28]:
    fit=smf.ols('pm25 ~ heating',data=d).fit(cov_type='HAC',cov_kwds={'maxlags':lag})
    print('HAC lag',lag,'p=',fit.pvalues['heating'])
write_json('inference.json', dict(tests=tests, residual_lag1=float(pd.Series(test2.resid).autocorr()),
    r_squared_adjusted=float(test2.rsquared_adj)))
