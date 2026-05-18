import pandas as pd
from sklearn.linear_model import LinearRegression
df = pd.read_csv('hiring.csv')
df['experience'] = df['experience'].replace({
    'zero':0,'one':1,'two':2,'three':3,'four':4,
    'five':5,'six':6,'seven':7,'eight':8,
    'nine':9,'ten':10,'eleven':11
})
df['experience'] = df['experience'].fillna(0)
df['test_score(out of 10)'] = df['test_score(out of 10)'].fillna(df['test_score(out of 10)'].mean())

X = df[['experience','test_score(out of 10)','interview_score(out of 10)']]
y = df['salary($)']

model = LinearRegression()
model.fit(X, y)
test1 = pd.DataFrame([[2,9,6]], columns=X.columns)
test2 = pd.DataFrame([[12,10,10]], columns=X.columns)

print(model.predict(test1))
print(model.predict(test2))