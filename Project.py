import numpy as np
import pandas as pd
from scipy.sparse import csr_array
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.feature_selection import VarianceThreshold
from sklearn.metrics import classification_report
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import StratifiedKFold

##Loading Data##
print("Loading started...")
train = np.load('train.npz', allow_pickle= True)
test = np.load('test.npz', allow_pickle= True)

X_train, y_train, X_test= train['X_train'], train['y_train'], test['X_test']
print("X_train, y_train and X_test obtained from train.npz and test.npz")
train_ids, test_ids = train['ids'], test['ids']

# meta_train = pd.read_csv('metadata_train')
# meta_test = pd.read_csv('metadata_test')

# ##Making Data Easier to load##
print("Loading csr_array started...")
X_train, X_test = X_train.astype('float32'), X_test.astype('float32')
# X_train, X_test = csr_array(X_train), csr_array(X_test)
print("Loading csr_array done")

print("Truncation started...")
svd = TruncatedSVD(n_components=750)
X_train_trunc = svd.fit_transform(X_train)
X_test_trunc = svd.transform(X_test)
print("Truncation done!")

## Feature selection - Remove unuseful features - Variance equal to zero ##
print("Pruning started...")

select = VarianceThreshold(threshold=1e-5)
X_train_pruned = select.fit_transform(X_train_trunc)
X_test_pruned = select.transform(X_test_trunc)
print("Pruning done!")



## Data splitting ##
X_train, X_val, y_train, y_val = train_test_split(X_train_pruned, y_train, test_size=0.25, random_state=16)
print("data has been splitted")
## Prediction ##

logreg = LogisticRegression(
    max_iter=5000,
    solver = "sag",
    n_jobs=-1,
)

logreg.fit(X_train, y_train)
print("training data fitted")

y_pred = logreg.predict(X_val)
print("y_pred calculated")

report = classification_report(y_val, y_pred)
print(report)

y_test_pred = logreg.predict_proba(X_test_pruned)[:, 1]  # probability of label 1

# Build submission DataFrame
submission = pd.DataFrame({
    "id": test_ids,
    "label": y_test_pred
})

# Save to CSV
print(submission)
submission.to_csv("submission.csv", index=False)
print("submission.csv saved!")