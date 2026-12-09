import io, zipfile, urllib.request
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report, ConfusionMatrixDisplay, accuracy_score
url='https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip'
with urllib.request.urlopen(url, timeout=60) as response:
    archive=zipfile.ZipFile(io.BytesIO(response.read()))
    with archive.open('SMSSpamCollection') as f:
        df=pd.read_csv(f,sep='\t',names=['label','message'],encoding='utf-8',quoting=3)
df=df.drop_duplicates(subset='message')
x_train,x_test,y_train,y_test=train_test_split(df.message,df.label,test_size=.2,random_state=42,stratify=df.label)
model=make_pipeline(TfidfVectorizer(ngram_range=(1,2)),MultinomialNB(alpha=.3))
model.fit(x_train,y_train)
pred=model.predict(x_test)
report=f'Test accuracy: {accuracy_score(y_test,pred):.4f}\n'+classification_report(y_test,pred,zero_division=0)
print(report)
with open('results.txt','w') as f: f.write(report)
ConfusionMatrixDisplay.from_predictions(y_test,pred,labels=['ham','spam'],cmap='Blues')
plt.tight_layout(); plt.savefig('confusion_matrix.png',dpi=150); plt.close()
for msg in ['Congratulations! Claim your free prize now','Can we meet for lunch tomorrow?']:
    print(msg, '->',model.predict([msg])[0])
