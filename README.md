# Implementation-of-SVM-For-Spam-Mail-Detection

## AIM:
To write a program to implement the SVM For Spam Mail Detection.

## Equipments Required:
1. Hardware – PCs
2. Anaconda – Python 3.7 Installation / Jupyter notebook

## Algorithm
Import the required Python libraries.

Load the spam mail dataset (spam.csv).

Select the relevant columns (message and label).

Encode the class labels (spam = 1, ham = 0).

Visualize the distribution of spam and ham emails.

Separate features (email text) and target labels.

Split the dataset into training and testing sets.

Convert text data into numerical features using TF-IDF.

Initialize the Support Vector Machine classifier.

Define hyperparameters and perform Grid Search for tuning.

Train the SVM model using the best parameters.

Predict the class labels for test data.

Evaluate the model using accuracy, confusion matrix, and classification

## Program:
```
/*
Program to implement the SVM For Spam Mail Detection..
Developed by: SOMMESHWAR K
RegisterNumber:  212225060269
*/
```
```
import chardet
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
file_path = "spam.csv" 
with open(file_path, 'rb') as rawdata:
    result = chardet.detect(rawdata.read(100000))

print("Detected Encoding:", result)
data = pd.read_csv(file_path, encoding=result['encoding'])
print(data.head())
print(data.info())
print(data.isnull().sum())
plt.figure(figsize=(5,4))
sns.countplot(x=data['v1'])
plt.title("Distribution of Spam and Ham Messages")
plt.xlabel("Message Type")
plt.ylabel("Count")
plt.show()
data['msg_length'] = data['v2'].apply(len)

plt.figure(figsize=(6,4))
sns.histplot(data=data, x='msg_length', hue='v1', bins=50, kde=True)
plt.title("Message Length Distribution (Spam vs Ham)")
plt.xlabel("Message Length")
plt.ylabel("Frequency")
plt.show()
x = data['v2'].values   
y = data['v1'].values
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=0
)
cv = CountVectorizer()
x_train_vec = cv.fit_transform(x_train)
x_test_vec = cv.transform(x_test)
svc = SVC(kernel='linear')
svc.fit(x_train_vec, y_train)
y_pred = svc.predict(x_test_vec)
print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham', 'Spam'],
            yticklabels=['Ham', 'Spam'])
plt.title("Confusion Matrix – SVM Spam Detection")
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.show()
```

## Output:
<img width="630" height="367" alt="image" src="https://github.com/user-attachments/assets/680ecad3-977c-43cc-9a63-77dd12d12293" />
<img width="497" height="372" alt="image" src="https://github.com/user-attachments/assets/c78b8e66-1f87-4399-8322-af4e4f70b7a5" />


## Result:
Thus the program to implement the SVM For Spam Mail Detection is written and verified using python programming.
