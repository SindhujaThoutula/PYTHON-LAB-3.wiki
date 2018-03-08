                                           ## PYTHON LAB ASSIGNMENT #3 REPORT ##

**NAME : SINDHUJA THOUTULA**

**CLASS ID : "48"**

**STUDENT ID : 16245916**

**OBJECTIVE :** The primary purpose is to make a prediction on any dataset using Linear Discriminant Analysis,to apply Linear and RBF Kernal on SVM,to apply Lemmatization on any of the considered text files and also performing Bigram and lastly to find the results of the K nearest neighbors with K values.

**1)Pick any dataset from the dataset sheet in class sheet and make one prediction model using your imagination with Linear Discriminant Analysis*. Some examples are:a.In the report provide convincible explanations about the difference of logisticregression and Linear Discriminant Analysis.b.You can also pick dataset of your own.**

**Source Code :** 

![](https://github.com/SindhujaThoutula/PYTHON-LAB-3/blob/master/Documentation/CODE-1.PNG)

**Code Snippet :**

import matplotlib.pyplot as plt
from sklearn import datasets
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
iris = datasets.load_iris()
A=iris.data
B=iris.target
target_names = iris.target_names
A_train, A_test, B_train, B_test = train_test_split(A, B,test_size=0.20)
cf = KNeighborsClassifier(n_neighbors=3)
cf.fit(A_train,B_train)
B_pred = cf.predict(A_test)
l = LinearDiscriminantAnalysis(n_components=3)
A_R = l.fit(A_test, B_pred).transform(A)
colors=['blue','red','black']
for color,i,target_name in zip(colors,[0, 1, 2],target_names):
 plt.scatter(A_R[B == i,0],A_R[B == i,1],alpha=1,color=color,label=target_name)
plt.legend(loc='best',shadow=False,scatterpoints=1)
plt.show()

**Output :** 

![](https://github.com/SindhujaThoutula/PYTHON-LAB-3/blob/master/Documentation/OUTPUT%201..PNG)

**Plot :**

![](https://github.com/SindhujaThoutula/PYTHON-LAB-3/blob/master/Documentation/PLOT%201.PNG)

**Summary :**

Linear Discriminant Analysis is that in which more than 2 classes are taken, while the  accuracy value is more compared to Logistic Regression in which only 2 classes are considered.

**2)Implement Support Vector Machineclassification, 1)Choose one of the dataset using the datasets features in the scikit-learn2)Load the dataset3)According to your dataset, split the data to 20% testing data, 80% training data(you can also use any other number)4)Apply SVC with Linear kernel5)Apply SVC with RBF kernel6)Report the accuracy of the model on both models separately and report their differences if there is7)Report your view how can you increase the accuracyand which kernel is the best for your dataset and why?**

**Source Code :**

![](https://github.com/SindhujaThoutula/PYTHON-LAB-3/blob/master/Documentation/CODE-2.PNG)

**Code Snippet :**

from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn import datasets
from sklearn.svm import SVC
A=datasets.load_iris()
i=A.data
l=A.target
atrain, atest, btrain, btest=train_test_split(i,l,test_size=0.2,random_state=20)
atrain1,atest1,btrain1,btest1=train_test_split(i,l,test_size=0.2,random_state=20)
s=SVC(kernel='linear')
s1=SVC(kernel='rbf')
s.fit(atrain, btrain)
bpred=s.predict(atest)
print("Accuracy Score/Linear Kernal : ", accuracy_score(bpred, btest))
s1.fit(atrain1,btrain1)
bpred1=s.predict(atest1)
print("Accuracy Score/RBF Kernal : ",accuracy_score(bpred,btest1))

**Output :**

![](https://github.com/SindhujaThoutula/PYTHON-LAB-3/blob/master/Documentation/OUTPUT%202..PNG)

**Summary :**

Accuracy Score/Linear Kernal :  0.9666666666666667

Accuracy Score/RBF Kernal :  0.9666666666666667.

So, the obtained accuracies are 0.967 and 0.967 for both Linear and RBF respectively. So, according to my view both Linear and RBF are considered equal, where as in few cases Linear has high accuracy value for which it is considered to be the best.

**3)Write a program  Take an Inputfile. Use the simple approach below to summarize a text file:-Read the file-Using Lemmatization, apply lemmatization on the words-Apply the bigram on the text-Calculate the word frequency (bi-gram frequency) of the words(bi-grams)-Choose top fivebi-gramsthat has been repeated most-Go through the original text that you had in the file-Find all the sentences with those most repeated bi-grams-Extract those sentences and concatenate**
**-Enjoy the summarization.**

**Input Text File :**

![](https://github.com/SindhujaThoutula/PYTHON-LAB-3/blob/master/Documentation/INPUT%20FILE.PNG)

**Source Code :**

![](https://github.com/SindhujaThoutula/PYTHON-LAB-3/blob/master/Documentation/CODE%20-3.1.PNG)
![](https://github.com/SindhujaThoutula/PYTHON-LAB-3/blob/master/Documentation/CODE-3.2.PNG)

**Code Snippet :**

import nltk
import re, collections
from nltk.corpus import wordnet as wn
from nltk import pos_tag,ne_chunk
from nltk.tokenize import word_tokenize,wordpunct_tokenize,sent_tokenize
from nltk.stem import WordNetLemmatizer
from nltk.tag import pos_tag
from collections import Counter
from nltk import FreqDist
from nltk import ngrams
from operator import itemgetter
with open('Sindhu.txt','r') as f:
 L=f.readlines()
print("L", L)
fr=''
for t in L:
    fr= fr + t
print(fr)
fr_word = word_tokenize(fr)
fr_sent = sent_tokenize(fr)
lemmatizer = WordNetLemmatizer()
fr_lemma = []
for word in fr_word:
    fr_lema = lemmatizer.lemmatize(word.lower())
    fr_lemma.append(fr_lema)
print("\n LEMMATIZATION")
print(fr_lemma)
fr_pos = pos_tag(fr_lemma)
print("BIGRAM")
n = 2
gram=[]
bigrams = ngrams(fr_lemma, n)
for grams in bigrams:
    gram.append(grams)
print(gram)
str1 = " ".join(str(x) for x,y in fr_pos)
str1_word = word_tokenize(str1)
print("BIGRAM(with freq)")
fdist1 = nltk.FreqDist(gram)
top_5 = fdist1.most_common()
top_five = fdist1.most_common(5)
top=sorted(top_5, key=itemgetter(0))
print(top)
print('TOP 5 BIGRAMS(with freq)')
print(top_five)
sent1 = sent_tokenize(fr)
rep_sent1 = []
for sent in sent1:
    for word,words in gram:
        for ((s, t), l) in top_five:
            if (word, words == s, t):
                rep_sent1.append(sent)
print ("TOP 5 BIGRAMS STATEMENTS")
print(max(rep_sent1,key=len))

**Output :**

![](https://github.com/SindhujaThoutula/PYTHON-LAB-3/blob/master/Documentation/OUTPUT%203.1..PNG)
![](https://github.com/SindhujaThoutula/PYTHON-LAB-3/blob/master/Documentation/OUTPUT%203.2..PNG)

**Summary :**



**4)Report your views on the k nearest neighbor algorithm when we change the K how it will affect the accuracy. Provide a good justification about the changes of the accuracy when we change the amount of K.For example: compare the accuracy when K=1 and K is a big number like 50, why the accuracy will change.**

**Source Code :**

![](https://github.com/SindhujaThoutula/PYTHON-LAB-3/blob/master/Documentation/CODE-4.PNG)

**Code Snippet :**

from sklearn.neighbors import KNeighborsClassifier
from sklearn import datasets, metrics
from sklearn.model_selection import train_test_split
irisdataset=datasets.load_iris()
x=irisdataset.data
y=irisdataset.target
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2)
model= KNeighborsClassifier(n_neighbors=5)
model.fit(x_train,y_train)
y_pred=model.predict(x_test)
print("Accuracy: ",metrics.accuracy_score(y_test,y_pred))
k_range=range(1,30)
scores=[]
for k in k_range:
    knn=KNeighborsClassifier(n_neighbors=k)
    knn.fit(x_train,y_train)
    y_pred=knn.predict(x_test)
    scores.append(metrics.accuracy_score(y_test,y_pred))
import matplotlib.pyplot as plt
plt.plot(k_range,scores)
plt.xlabel("K value")
plt.ylabel("Accuracy/Testing")
plt.show()

**Output :**

![](https://github.com/SindhujaThoutula/PYTHON-LAB-3/blob/master/Documentation/OUTPUT%204..PNG)

**Plot Screenshot :**

![](https://github.com/SindhujaThoutula/PYTHON-LAB-3/blob/master/Documentation/PLOT%204.PNG)

**Summary :**

Considering the value of n_neighbors=1, the accuracy score value is more comparing to n_neighbors=30. Also, the accuracy scores are observed to be inverse. 

**SOURCE OF THE CODE :**

https://github.com/SindhujaThoutula/PYTHON-LAB-3/tree/master/Source

**REFERENCES :**

www.scikitlearntutorial.com

www.stackoverflow.com

www.youtube.com

https://pythonspot.com/tokenizing-words-and-sentences-with-nltk/

https://pythonprogramming.net/lemmatizing-nltk-tutorial/

https://machinelearningmastery.com/tutorial-to-implement-k-nearest-neighbors-in-python-from-scratch/






