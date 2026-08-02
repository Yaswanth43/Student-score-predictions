import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

df=pd.read_csv('student_scores.csv')
X=df.drop(columns=['Exam_Score'])
y=df['Exam_Score']
model=LinearRegression()
model.fit(X,y)
joblib.dump(model,'model.pkl')
print('Model saved as model.pkl')
