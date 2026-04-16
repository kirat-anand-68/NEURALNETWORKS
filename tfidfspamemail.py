import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

df=pd.read_csv("C:/Users/Kirat/OneDrive/Desktop/SMSSpamCollection",sep='\t',names=["type","message"])
df['spam']=df['type'] == 'spam'
df.drop("type",axis=1,inplace=True)


vectorizer=TfidfVectorizer(max_features=1000)
messages=vectorizer.fit_transform(df["message"])
print(messages[0,:])
print(vectorizer.get_feature_names_out()[888])