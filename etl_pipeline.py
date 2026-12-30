# Task 1 - Data pipeline (ETL) on the Titanic dataset

import os
import sqlite3

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

# Step 1: read the data
df = pd.read_csv(url)
print("Rows and columns:", df.shape)
print(df.isnull().sum())

# Step 2: clean the data and add family size
df = df.drop_duplicates()
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

num_cols = ["Age", "Fare", "SibSp", "Parch", "FamilySize"]
cat_cols = ["Pclass", "Sex", "Embarked"]

X = df[num_cols + cat_cols]
y = df["Survived"]

# Step 3: split into train and test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Step 4: fill missing values, scale numbers, encode text
num_steps = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
cat_steps = make_pipeline(
    SimpleImputer(strategy="most_frequent"),
    OneHotEncoder(handle_unknown="ignore", sparse_output=False),
)
preprocessor = ColumnTransformer([
    ("num", num_steps, num_cols),
    ("cat", cat_steps, cat_cols),
])

# fit only on training data, so nothing leaks from the test data
train_values = preprocessor.fit_transform(X_train)
test_values = preprocessor.transform(X_test)

columns = preprocessor.get_feature_names_out()
train = pd.DataFrame(train_values, columns=columns)
test = pd.DataFrame(test_values, columns=columns)
train["Survived"] = y_train.values
test["Survived"] = y_test.values

# Step 5: save the results
os.makedirs("output", exist_ok=True)
train.to_csv("output/train.csv", index=False)
test.to_csv("output/test.csv", index=False)

conn = sqlite3.connect("output/titanic.db")
train.to_sql("train", conn, if_exists="replace", index=False)
test.to_sql("test", conn, if_exists="replace", index=False)
conn.close()

joblib.dump(preprocessor, "output/preprocessor.joblib")
print("Done! Train:", train.shape, "Test:", test.shape)