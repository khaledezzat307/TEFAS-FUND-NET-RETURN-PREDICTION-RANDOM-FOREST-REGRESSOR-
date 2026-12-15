from joblib import dump,load
import numpy as np
import pandas as pd
t1=pd.read_csv('tefas - 1.csv')
t2=pd.read_csv('tefas - 2.csv')
t3=pd.read_csv('tefas - 3.csv')
t_cols=list(t1.columns)
df=t1.merge(t2, on=t_cols[:2]).merge(t3, on=t_cols[:2])
cols=df.columns
def replace_comma_with_dot(s):
    s=s.replace(',','.')
    return s
def replace_dash_with_0(s):
    if s=='-':
        return 0
    else:
         return s

df[cols[2]]=df[cols[2]].apply(replace_comma_with_dot)
df[cols[3]]=df[cols[3]].apply(replace_comma_with_dot)
df[cols[4]]=df[cols[4]].apply(replace_comma_with_dot)
df[cols[5]]=df[cols[5]].apply(replace_comma_with_dot)
df[cols[6]]=df[cols[6]].apply(replace_comma_with_dot)
df[cols[7]]=df[cols[7]].apply(replace_comma_with_dot)


def del_dot_replace_comma_with_dot(s):
    s=s.replace('.','')
    s=s.replace(',','.')
    return s


df[cols[8]]=df[cols[8]].apply(del_dot_replace_comma_with_dot)
df[cols[13]]=df[cols[13]].apply(del_dot_replace_comma_with_dot)
df[cols[14]]=df[cols[14]].apply(del_dot_replace_comma_with_dot)
df[cols[15]]=df[cols[15]].apply(replace_comma_with_dot)
df[cols[16]]=df[cols[16]].apply(del_dot_replace_comma_with_dot)
df[cols[17]]=df[cols[17]].apply(del_dot_replace_comma_with_dot)
df[cols[18]]=df[cols[18]].apply(replace_comma_with_dot)
df[cols[19]]=df[cols[19]].apply(replace_comma_with_dot)
for i in range(2,len(cols)):
    df[cols[i]]=df[cols[i]].apply(replace_dash_with_0)
    df[cols[i]]=df[cols[i]].apply(float)
df.to_csv('final - tefas.csv',index=False)
