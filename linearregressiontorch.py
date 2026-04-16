## DATA GATHERING
## DATA PREPROCESSING
## FEATURE ENGINEERING
## MODEL TRAINING
## TESTING
import torch
import pandas as pd

data = pd.read_csv("C:/Users/Kirat/OneDrive/Desktop/insurance.csv")
#
# print(data.head())
# print(data.size)
# print(data.info())
# print(data.describe())
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.model_selection import train_test_split


## SPlit the dataset before encoding

train_df,test_df=train_test_split(data,test_size=0.2,random_state=42)
## ENCODE CATEGORICAL VARIABLES

label_Encoder={}
for col in['sex','smoker','region']:
    le=LabelEncoder()
    train_df[col]=le.fit_transform(train_df[col])
    test_df[col]=le.transform(test_df[col])
    label_Encoder[col]=le

## FEATURES AND TARGET
X_train=train_df.drop(columns=['charges'])
y_train=train_df['charges']

X_test=test_df.drop(columns=['charges'])
y_test=test_df['charges']

print(X_train)

## NORMALIZE FEATURES
scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)

## CONVERT TO TENSOR
X_train_tensor=torch.tensor(X_train,dtype=torch.float32)
y_train_tensor=torch.tensor(y_train.values,dtype=torch.float32).view(-1,1)
X_test_tensor=torch.tensor(X_test,dtype=torch.float32)
y_test_tensor=torch.tensor(y_test.values,dtype=torch.float32).view(-1,1)
print(y_train_tensor.shape)
## .values is due to the as we not convert the y train and the y test into tensor as they are already in the pandas
## so to convert them into the tensor we used it

## DEFINE NEURAL NETWORK

class SimpleNNRegressionModel(nn.Module):
    def __init__(self,input_dim):
        super(SimpleNNRegressionModel, self).__init__()
        self.network=nn.Sequential(
            nn.Linear(input_dim,64),
            nn.ReLU(),
            nn.Linear(64,128),
            nn.ReLU(),
            nn.Linear(128,1)
        )
    def forward(self,x):
        return self.network(x)


input_dim=X_train_tensor.shape[1]
model=SimpleNNRegressionModel(input_dim)
print(model)


##LOSS AND OPTIMIZER

criterion=nn.MSELoss()
optimizer=optim.Adam(model.parameters(),lr=0.01)

epochs=40000
for epoch in range(epochs):
    model.train()
    optimizer.zero_grad()
    ## model.eval to evaluate the model
    predictions=model(X_train_tensor)
    loss=criterion(predictions,y_train_tensor)
    loss.backward()

    optimizer.step()

    if(epoch+1)%100==0:
        print(f"Epoch[{epoch+1}/{epochs}],Loss:{loss.item():.4f}")

model.eval()
y_prediction=model=model(X_test_tensor).detach().numpy()
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score
y_test_numpy=y_test_tensor.numpy()

#calcultae metrics
mse=mean_squared_error(y_test_numpy,y_prediction)
rmse=mse**0.5
mae=mean_absolute_error(y_test_numpy,y_prediction)
r2=r2_score(y_test_numpy,y_prediction)
print(f"MSE;{mse}")
print(f"RMSE;{rmse}")
print(f"MAE;{mae}")

print(f"R2_SCORE;{r2}")

def predict_charges(age,sex,bmi,children,smoker,region):
    input_data=pd.DataFrame([[age,sex,bmi,children,smoker,region]],
                 columns=['age','sex','bmi','children','smoker','region'])

    for col in ['sex', 'smoker', 'region']:
        input_data[col]=label_Encoder[col].transform(input_data[col])
