import joblib
from sklearn.metrics import classification_report, confusion_matrix
from preprocess import preprocess_data
from sklearn.model_selection import train_test_split

X, y = preprocess_data("data/churn.csv")

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

model = joblib.load("models/churn_model.pkl")

pred = model.predict(X_test)

print(confusion_matrix(y_test,pred))

print(classification_report(y_test,pred))