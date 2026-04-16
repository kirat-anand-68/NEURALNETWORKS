import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import torch
from torch import nn
from sklearn.feature_extraction.text import CountVectorizer
from tensorflow.python.types.doc_typealias import document
import sys

df=pd.read_csv("C:/Users/Kirat/OneDrive/Desktop/SMSSpamCollection",sep='\t',names=["type","message"])
df['spam']=df['type'] == 'spam'
df.drop("type",axis=1,inplace=True)
# print(df.head())
df_train=df.sample(frac=0.8,random_state=42)
df_val=df.drop(index=df_train.index)
print(df_val)
# print(df_train)
# sys.exit()

cv=CountVectorizer(max_features=1000)
messages_train=cv.fit_transform(df_train["message"])
messages_val=cv.transform(df_val["message"])
# print(messages[0,:])
# print(cv.get_feature_names_out()[888])
# # print(df.iloc[0]["message"])

# print("No Spam Messages:")
# print(len(df[df['spam']==False]))
# cv=CountVectorizer(max_features=3)
# documents=[
#     "Hello World. Today is amazing",
#     "Hello mars, today is perfect"
#
# ]
# cv.fit(documents)
# # print(cv.get_feature_names_out())
#
# print(cv.transform(documents))
X_train=torch.tensor(messages_train.todense(),dtype=  torch.float32)
y_train=torch.tensor(df_train['spam'].values, dtype=torch.float32)\
    .reshape((-1,1))

X_val=torch.tensor(messages_val.todense(),dtype=  torch.float32)
y_val=torch.tensor(df_val['spam'].values, dtype=torch.float32)\
    .reshape((-1,1))
print(X_train.shape)
print(y_train.shape)
# sys.exit()
model=nn.Linear(1000,1)
loss_fn=torch.nn.BCEWithLogitsLoss()
optimizer=torch.optim.SGD(model.parameters(),lr=0.02)

for i in range(0,10000):

    optimizer.zero_grad()
    outputs=model(X_train)
    loss=loss_fn(outputs,y_train)
    loss.backward()
    optimizer.step()

    if i% 100==0:
        print(loss)

def evaluate_model(X,y):
    model.eval()
    with torch.no_grad():
        y_pred = nn.functional.sigmoid(model(X)) > 0.25
        print("Accuracy:", (y_pred == y).type(torch.float32).mean())
        print(y[y == 1])
        print("Senstivity:", (y_pred[y == 1] == y[y == 1]).type(torch.float32).mean())
        print("Specificaity:", (y_pred[y == 0] == y[y == 0]).type(torch.float32).mean())
        print("Precision:", (y_pred[y_pred == 1] == y[y_pred == 1]).type(torch.float32).mean())


print("Evaluating on the Training Data")
evaluate_model(X_train,y_train)

print("Evaluating on the Validating Data")
evaluate_model(X_val,y_val)

custom_messages=cv.transform([
"Winner! Great deal, call us to get this product for free",
    "Tomorrow is my Birthday, do you come to the party?"
])

X_custom=torch.tensor(custom_messages.todense(),dtype=torch.float32)
model.eval()
with torch.no_grad():
    pred=nn.functional.sigmoid(X_custom)
    print(pred)
