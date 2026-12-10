import pandas as pd
import sklearn
import matplotlib.pyplot as plt
df=pd.read_csv("spam.csv", encoding="latin-1")
df.head()
df=df[['v1', 'v2']]
df.columns=['label', 'message']
df.head()
from sklearn.feature_extraction.text import CountVectorizer
cv=CountVectorizer()
X=cv.fit_transform(df['message'])
#Naive Bayes Algorithm
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
X_train, X_test, Y_train, Y_test=train_test_split(X, df['label'], test_size=0.2, random_state=42)
model=MultinomialNB()
model.fit(X_train, Y_train)
from sklearn.metrics import accuracy_score
pred=model.predict(X_test)
nb_accuracy=accuracy_score(Y_test, pred)
print("Accuracy:", nb_accuracy)
msg=['You won 1000 Rupees cash prize']
msg_vector=cv.transform(msg)
print(model.predict(msg_vector))
msg_2=['Hi! How are you']
msg_2_vector=cv.transform(msg_2)
print(model.predict(msg_2_vector))
#Logisticc Regression
from sklearn.linear_model import LogisticRegression
lr_model=LogisticRegression(max_iter=1000)
lr_model.fit(X_train, Y_train)
lr_predict=lr_model.predict(X_test)
lr_accuracy=accuracy_score(Y_test, lr_predict)
print(lr_accuracy)
result=pd.DataFrame({
    'Model' : ['Naive Bayes', 'Logistic Regression'],
    'Accuracy' : [nb_accuracy, lr_accuracy]})
print(result)
models = ['Naive Bayes', 'Logistic Regression']
accuracies=[nb_accuracy, lr_accuracy]
plt.bar(models, accuracies)
plt.ylabel('Accuracy')
plt.title('Model Comparison')
plt.show()