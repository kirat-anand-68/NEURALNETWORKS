import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler,LabelEncoder
import pickle

from linearregressiontorch import X_train, X_test

## LOAD THE DATASET
data=pd.read_csv("C:/Users/Kirat/OneDrive/Desktop/Churn_Modelling.csv")
#print(data.head(3))

## PREPROCESS THE DATA
## DROP THE IRRELEVEANT DATA
data=data.drop(['RowNumber','CustomerId','Surname'],axis=1)
#print(data.head(5))
## ENCODE THE CATEGORICAL VARIABLE
label_encoder_gender=LabelEncoder()
data['Gender']=label_encoder_gender.fit_transform(data['Gender'])
#print(data)
##ONEHOT ENCODER

from sklearn.preprocessing import OneHotEncoder
one_hot_encoder=OneHotEncoder()
geo_encoder=one_hot_encoder.fit_transform(data[['Geography']])
#print(geo_encoder.toarray())

#print(one_hot_encoder.get_feature_names_out(['Geography']))
geo_encoded_df=pd.DataFrame(geo_encoder.toarray(),columns=one_hot_encoder.get_feature_names_out(['Geography']))
print(geo_encoded_df)
## COMBINE ALL COLUMNS WITH TEH ORIGINAL DATA
data=pd.concat([data.drop('Geography',axis=1),geo_encoded_df],axis=1)
print(data.head())


# save the encoders
with open('label_encoder_gender.pkl','wb') as file:
    pickle.dump(label_encoder_gender,file)

with open('one_hot_encoder.pkl','wb')as file:
    pickle.dump(one_hot_encoder,file)

## DIVIDE THE DATASET INTO INDEPENDENT AND DEPENDENT FEATURES
X=data.drop('Exited',axis=1)
y=data['Excited']

##split the data in training and testing sets
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

## SCALE THE FEATURES
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

print(X_train)