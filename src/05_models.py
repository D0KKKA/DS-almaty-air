from common import *
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
    precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, make_scorer)
from statsmodels.stats.outliers_influence import variance_inflation_factor
import statsmodels.api as sm
import seaborn as sns
d = read_analysis().sort_values('date').reset_index(drop=True)
train = d.loc[d.year.le(2024)].copy()
test = d.loc[d.year.eq(2025)].copy()
num = ['temperature', 'wind', 'humidity']
features = num + ['month']

def preprocess():
    return ColumnTransformer([
        ('weather', Pipeline([('imputer', SimpleImputer(strategy='median')),
                               ('scale', StandardScaler())]), num),
        ('calendar', OneHotEncoder(handle_unknown='ignore', sparse_output=False), ['month'])])
cv = TimeSeriesSplit(n_splits=3, test_size=150, gap=7)
folds=[]
for i,(a,b) in enumerate(cv.split(train)):
    folds.append(dict(fold=i+1, train_end=str(train.iloc[a[-1]].date.date()),
        validation_start=str(train.iloc[b[0]].date.date()), validation_end=str(train.iloc[b[-1]].date.date()),
        validation_high=int(train.iloc[b].high_pm.sum())))
pd.DataFrame(folds).to_csv(OUT/'cv_folds.csv',index=False)

reg = GridSearchCV(Pipeline([('prep', preprocess()), ('model', Ridge())]),
    {'model__alpha':[.1, 1., 10., 100.]}, cv=cv, scoring='neg_root_mean_squared_error')
reg.fit(train[features], train.pm25)
reg_base = DummyRegressor(strategy='mean').fit(train[features], train.pm25)
reg_rows=[]
predictions={}
for label, model in [('Среднее train', reg_base), ('Ridge: погода + месяц', reg.best_estimator_)]:
    pred=model.predict(test[features]); predictions[label]=pred
    reg_rows.append(dict(model=label, rmse=np.sqrt(mean_squared_error(test.pm25,pred)),
        mae=mean_absolute_error(test.pm25,pred), r2=r2_score(test.pm25,pred)))

climatology=train.groupby('month').pm25.mean()
season_pred=test.month.map(climatology).to_numpy()
reg_rows.append(dict(model='Среднее месяца train',rmse=np.sqrt(mean_squared_error(test.pm25,season_pred)),
    mae=mean_absolute_error(test.pm25,season_pred),r2=r2_score(test.pm25,season_pred)))
reg_metrics=pd.DataFrame(reg_rows);reg_metrics.to_csv(OUT/'regression_metrics.csv',index=False)
print(reg_metrics.round(3));print(reg.best_params_)

clf = GridSearchCV(Pipeline([('prep', preprocess()),
    ('model', LogisticRegression(max_iter=2000, random_state=SEED))]),
    {'model__C':[.1,1.,10.]}, cv=cv,
    scoring=make_scorer(f1_score, zero_division=0), error_score='raise')
clf.fit(train[features],train.high_pm)
clf_base=DummyClassifier(strategy='most_frequent').fit(train[features],train.high_pm)
clf_rows=[]
for label, model in [('Большинство train',clf_base),('Logistic: погода + месяц',clf.best_estimator_)]:
    pred=model.predict(test[features]); prob=model.predict_proba(test[features])[:,1]
    clf_rows.append(dict(model=label,precision=precision_score(test.high_pm,pred,zero_division=0),
        recall=recall_score(test.high_pm,pred,zero_division=0),f1=f1_score(test.high_pm,pred,zero_division=0),
        roc_auc=roc_auc_score(test.high_pm,prob)))
cm=confusion_matrix(test.high_pm,clf.predict(test[features]),labels=[0,1])
pd.DataFrame(cm,index=['actual_0','actual_1'],columns=['pred_0','pred_1']).to_csv(OUT/'confusion_matrix.csv')
pd.DataFrame(clf_rows).to_csv(OUT/'classification_metrics.csv',index=False)
print(pd.DataFrame(clf_rows).round(3)); print(cm); print(clf.best_params_)

best=predictions['Ridge: погода + месяц']
resid=test.pm25.to_numpy()-best
pd.DataFrame(dict(date=test.date,actual=test.pm25,predicted=best,residual=resid,
    actual_high=test.high_pm,prob_high=clf.predict_proba(test[features])[:,1])).to_csv(OUT/'test_predictions.csv',index=False)
fig,axes=plt.subplots(1,2,figsize=(10,3.8))
axes[0].scatter(best,resid,s=12,alpha=.5,color=COLORS[0]);axes[0].axhline(0,color=COLORS[1])
axes[0].set(xlabel='Предсказанный PM2.5',ylabel='Остаток, мкг/м³',title='Остатки на test 2025')
sm.qqplot(resid,line='s',ax=axes[1]);axes[1].set_title('Q–Q остатков test')
savefig('08_regression_diagnostics.png')
fig,ax=plt.subplots(figsize=(8,3.6))
ax.plot(test.date,test.pm25,label='Факт',color='#9baabc',lw=1)
ax.plot(test.date,best,label='Ridge',color=COLORS[0],lw=1)
ax.plot(test.date,season_pred,label='Месячный baseline',color=COLORS[1],lw=1)
ax.set(ylabel='PM2.5, мкг/м³',xlabel='Дата',title='Отложенный 2025 год');ax.legend(frameon=False,fontsize=9)
savefig('09_test_prediction.png')
fig,ax=plt.subplots(figsize=(4.8,3.8))
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',cbar=False,ax=ax)
ax.set(xlabel='Предсказанный класс',ylabel='Фактический класс',title='PM2.5 > 35 мкг/м³, test 2025')
savefig('10_confusion.png')

matrix=sm.add_constant(train[num])
pd.DataFrame({'feature':matrix.columns,'vif':[variance_inflation_factor(matrix.values,i)
    for i in range(matrix.shape[1])]}).to_csv(OUT/'vif.csv',index=False)
names=reg.best_estimator_.named_steps['prep'].get_feature_names_out()
pd.DataFrame({'feature':names,'coefficient':reg.best_estimator_.named_steps['model'].coef_}).to_csv(
    OUT/'ridge_coefficients.csv',index=False)
pd.DataFrame(reg.cv_results_).to_csv(OUT/'regression_tuning.csv',index=False)
pd.DataFrame(clf.cv_results_).to_csv(OUT/'classification_tuning.csv',index=False)
write_json('models.json',dict(train_n=len(train),test_n=len(test),
    train_high=int(train.high_pm.sum()),test_high=int(test.high_pm.sum()),
    ridge_alpha=reg.best_params_['model__alpha'],logistic_C=clf.best_params_['model__C'],
    regression=reg_rows,classification=clf_rows,confusion=cm.tolist(),
    residual_lag1=float(pd.Series(resid).autocorr()),negative_predictions=int((best<0).sum())))
