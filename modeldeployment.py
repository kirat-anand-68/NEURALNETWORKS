import pandas as pd
df=pd.read_csv("C:/Users/Kirat/OneDrive/Desktop/Advertising.csv")
df.head()
df.describe()
X=df.drop('sales',axis=1)
y=df['sales']
#train/ validation/test
# 70       15      15   == 100

#1st split 70/30
#2nd split 50/50

# %%
from sklearn.model_selection import train_test_split
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.3,random_state=101)
X_validation,X_holdout_test,y_validation,y_holdout_test=train_test_split(X_test,y_test,test_size=0.5,random_state=101)
len(X)
len(X_train)
len(X_validation)
len(X_holdout_test)
# MODEL TRAINING
from sklearn.ensemble import RandomForestRegressor
model=RandomForestRegressor(n_estimators=30, random_state=101)
model.fit(X_train,y_train)
from sklearn.metrics import mean_absolute_error,mean_squared_error
validation_predictions=model.predict(X_validation)
# validation_predictions
mean_absolute_error(y_validation,validation_predictions)
mean_squared_error(y_validation,validation_predictions)**0.5
# df.describe()['sales']
holdout_predictions=model.predict(X_holdout_test)
mean_absolute_error(y_holdout_test,holdout_predictions)
mean_squared_error(y_holdout_test,holdout_predictions)**0.5
final_model=RandomForestRegressor(n_estimators=30,random_state=101)
final_model.fit(X,y)
import joblib
joblib.dump(final_model,'final_model.pkl')

joblib.dump(list(X.columns),'col_names.pkl')

new_columns=joblib.load('col_names.pkl')
print(new_columns)


loaded_model=joblib.load('final_model.pkl')
new_data = pd.DataFrame([[230.1, 37.8, 69.2]], columns=new_columns)
print(loaded_model.predict(new_data))