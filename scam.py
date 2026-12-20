from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
#step2
msg=[
    "congratulation! you won aprice",
    "prlease send your pin code",
    "send me you otp"
    ,"you wan a lootery  scartch your code and shre otp",
    "urgebt your atm crd is expired send your CINIC number",
    "mother wants a apple",
    "are we meeting for lunch at 2pm",
    "please send me the notes of chp 3",
    "send your jazzcash poin code",
    "send me yourassignmnt"

]
#step3 answers
labels=[1,1,1,1,1,0,0,0,1,0]
#step 4 bvaribale for count
vectorizer=CountVectorizer()
#step 5 fit and transform into binary and count the word in each msg
X=vectorizer.fit_transform(msg)
#step 6------ length of new feature  to display new feature tht model learns
print("gave me the length of new feacture tht my model learns",len(vectorizer.get_feature_names_out()))
model=MultinomialNB()
model.fit(X,labels)
newmsg=["please bring the cricket bat tomorrow","you won a lottery claim your price"]
Xnew=vectorizer.transform(newmsg)
ynew=model.predict(Xnew)
print(ynew)
prob = model.predict_proba(Xnew)[:, 1]

for newmsg, ynew, prob in zip(newmsg,ynew,prob):

    word = "SCAM" if prob == 1 else "SAFE"

    print(word, "(", round(prob * 100), "% scam ) ->", newmsg)