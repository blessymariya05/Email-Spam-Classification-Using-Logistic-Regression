import pandas as pd 
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix

df=pd.read_csv("C:\\Users\\BLESSY\\Documents\\LogisticRegression\\completeSpamAssassin.csv\\completeSpamAssassin.csv")
print(df.head())
print(df.columns)
df["Body"] = df["Body"].fillna("")
X=df["Body"]
Y=df["Label"]

vectorizer=TfidfVectorizer()
X=vectorizer.fit_transform(X)
x_train,x_test,y_train,y_test=train_test_split(X,Y,test_size=0.2,random_state=42)
model=LogisticRegression()
model.fit(x_train,y_train)
prediction=model.predict(x_test)

accuracy=accuracy_score(y_test,prediction)
print("Accuracy:",(accuracy*100),"%")

cm = confusion_matrix(y_test, prediction)
print(cm)

message = [input("Enter Email Message: ")]
message_vector = vectorizer.transform(message)
result = model.predict(message_vector)
if result[0]==1:
    print("The message is Spam")
else:
    print("The message is Not spam")

import matplotlib.pyplot as plt

plt.imshow(cm, cmap="Blues")

# Add numbers inside boxes
for i in range(len(cm)):
    for j in range(len(cm[0])):
        plt.text(j, i, cm[i][j],
                 ha="center",
                 va="center",
                 color="black")

plt.title("Confusion Matrix")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.colorbar()

plt.show()