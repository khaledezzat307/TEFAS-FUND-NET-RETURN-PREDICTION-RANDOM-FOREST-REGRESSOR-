from joblib import dump,load
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error,mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestRegressor
df_tefas = pd.read_csv("final - tefas.csv")
df_tefas["Portfolio_Change_Clipped"] = df_tefas["portfolio size change %"].clip(-100.0, 200.0)
df_tefas["Shares_Change_Clipped"] = df_tefas["change number of shares %"].clip(-100.0, 200.0)
def signed_log1p(series: pd.Series) -> pd.Series:
  """Applies log1p for x > 0, 0 for x == 0, and -log1p(|x|) for x < 0."""
  return np.sign(series) * np.log1p(np.abs(series))
y=df_tefas['net return rate %']
df_tefas=df_tefas.drop(['fund code (ticker)','fund name','net return rate %'],axis=1)
for c in df_tefas.columns:
    df_tefas[f'log_{c}']=df_tefas[c].apply(signed_log1p)
x=df_tefas.drop([\
          'last month return %',
          'last 3 months return %',
          'last 6 months return %',
          'year to date %', 'last year return %',
          'last 3 years return %',
          'last 5 years return %',\
    'net annual return rate %',\
    'final portfolio size',\
    'portfolio size change %',\
    'latest number of outstanding shares',\
    'change number of shares %'\
    ],axis=1)
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=.3,shuffle=True,random_state=101)
scaler=StandardScaler()
x_train=scaler.fit_transform(x_train)
x_test=scaler.transform(x_test)
rfr=RandomForestRegressor(max_depth=25,n_estimators=8,max_features=26,random_state=101)
rfr.fit(x_train, y_train)
y_pred=rfr.predict(x_test)
mae=mean_absolute_error(y_test,y_pred)
rmse=mean_squared_error(y_test,y_pred)**.5
print('mae=>',mae.__round__(2))
print('rmse=>',rmse.__round__(2))
plt.style.use('dark_background')
plt.figure(figsize=(15,10))
plt.plot(list(range(len(y_test))),y_test,color='red')
plt.plot(list(range(len(y_test))),y_pred,color='yellow')
plt.legend(['Y-Test','Y-Pred'])
plt.show()
# plt.savefig('Y-test VS Y-Pred.png')
df=pd.read_csv('final - tefas.csv')
y=df['net return rate %']
df=df.drop(['fund code (ticker)','fund name','net return rate %'],axis=1)
df["Portfolio_Change_Clipped"] = df["portfolio size change %"].clip(-100.0, 200.0)
df["Shares_Change_Clipped"] = df["change number of shares %"].clip(-100.0, 200.0)
for c in df.columns:
    df[f'logged_{c}']=df[c].apply(signed_log1p)
x=df_tefas.drop([\
          'last month return %',
          'last 3 months return %',
          'last 6 months return %',
          'year to date %', 'last year return %',
          'last 3 years return %',
          'last 5 years return %',\
    'net annual return rate %',\
    'final portfolio size',\
    'portfolio size change %',\
    'latest number of outstanding shares',\
    'change number of shares %'\
    ],axis=1)
final_scaler=StandardScaler()
final_model=RandomForestRegressor(max_depth=25,n_estimators=8,max_features=26,random_state=101)
dump(list(x.columns),'x-features-name.pkl')
x=final_scaler.fit_transform(x)
final_model.fit(x,y)
dump(final_scaler,'final-scaler.pkl')
dump(final_model,'final-random-forest-model.pkl')
