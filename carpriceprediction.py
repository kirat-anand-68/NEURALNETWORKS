import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv("C:/Users/Kirat/OneDrive/Desktop/used_cars.csv")
# print(df.head(5))
# *******************************************************************************
# print(df['model_year'].hist())
# print(df['model_year'].mean())

# price = df['price']
# price = price.str.replace("$", "")
# price = price.str.replace(",", "")
# price = price.astype(int)
# print(price[price < 1000000])
df['price'] = df['price'].str.replace("$", "", regex=False)
df['price'] = df['price'].str.replace(",", "", regex=False)

# Convert safely
df['price'] = pd.to_numeric(df['price'], errors='coerce')
# # price.hist()
# *********************************************************************************
# price=df['price']
# price=price.str.replace("$","")
# price=price.str.replace(",","")
# price=price.astype(int)
#
# df["price"]=price
# print(df.head())

# df_hyundai = df[df['brand'] == 'Hyundai']
# print(df_hyundai['price'].mean())
#
# df_ford = df[df['brand'] == "Ford"]
# print(df_ford['price'].mean())
#
# print(pd.get_dummies(df['brand']))
# print(df[["model_year","price"]].corr())
#
# df2=pd.DataFrame(data={"model_year":[-2,-4,-6],"price":[1,2,3]})
# print(df2.corr())
#
# # %matplotlib inline
# plt.scatter(df['model_year'],df['price'])
# plt.show()
#
#
age=df['model_year'].max()-df['model_year']
# print(age)


milage=df['milage']
milage=milage.str.replace(",","")
milage=milage.str.replace("mi.","")
milage=milage.astype(int)
print(milage)

