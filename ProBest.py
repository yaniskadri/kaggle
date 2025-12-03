import numpy as np
import pandas as pd

#################################################################################
########################### MEASURING IMPORTS ###################################
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

########################### PREPROCESSING IMPORTS ###############################

from sklearn.feature_selection import VarianceThreshold
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, chi2

########################### TRAINING IMPORTS ####################################

from sklearn.model_selection import train_test_split 
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC 
from sklearn.tree import DecisionTreeClassifier 
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier 
from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.pipeline import Pipeline
# from sklearn.pipeline import Pipeline

###############################################################################
###############################################################################
def load_meta(meta_train, meta_test, train_ids, test_ids):
    meta_train = pd.read_csv(meta_train)
    meta_test = pd.read_csv(meta_test)

    train_ids_str = pd.Index(train_ids.astype(str))
    test_ids_str = pd.Index(test_ids.astype(str))
    
    meta_train = meta_train.set_index("ID").loc[train_ids_str].reset_index()
    meta_test = meta_test.set_index("ID").loc[test_ids_str].reset_index()
    cols = ["Isolation type","Isolation source","Testing standard"]
    
def data_preprocessing(train_npz, test_npz):
    print("Loading started...")
    train = np.load(train_npz, allow_pickle=True)
    test = np.load(test_npz, allow_pickle=True)
    X_train, y_train, X_test = train['X_train'], train['y_train'], test['X_test']
    train_ids, test_ids = train['ids'], test['ids']
    print("Loading done!")

    X_train = X_train.astype('float16')
    X_test = X_test.astype('float16')
    y_train = y_train.astype('int8')
    
    
    return X_train, X_test, y_train, test_ids, train_ids


X_train_pro, X_test_pro, y_train, test_ids, train_ids = data_preprocessing('train.npz', 'test.npz')


def training_xgb_oof(X_train_pro, X_test_pro, y_train):
    n_neg = np.sum(y_train == 0)
    n_pos = np.sum(y_train == 1)
    scale_pos_weight = n_neg / n_pos
    
    pipe = Pipeline([
        ("select", SelectKBest(k=50000, score_func=chi2)),
        ("model", XGBClassifier(
            objective="binary:logistic",
            tree_method="hist",
            n_jobs= 1,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=16,
            max_depth=5,
            learning_rate=0.05,
            n_estimators=500,
            subsample=0.7,
            colsample_bytree=0.7,
            scale_pos_weight=scale_pos_weight
        ))
    ])
    
    oof_proba = np.zeros(X_train_pro.shape[0], dtype=float)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=16)
    
    fold_idx = 1
    for train_idx, val_idx in skf.split(X_train_pro, y_train):
        print(f"Fitting fold {fold_idx} ...")
        X_tr, X_val = X_train_pro[train_idx], X_train_pro[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]
        
        pipe.fit(X_tr, y_tr)
        proba_val = pipe.predict_proba(X_val)[:, 1]
        oof_proba[val_idx] = proba_val
        
        fold_idx += 1
    
    t = 1.0
    best_f1 = -1.0
    best_t = 0.5
    
    while t >= 0.0:
        y_pred_t = (oof_proba >= t).astype(int)
        f1 = f1_score(y_train, y_pred_t, average="macro")
        if f1 > best_f1:
            best_f1 = f1
            best_t = t
        t -= 0.02
    
    print(f"xgb OOF best threshold: {best_t:.3f}, best F1_macro: {best_f1:.4f}")
    y_oof_pred = (oof_proba >= best_t).astype(int)
    
    cf = confusion_matrix(y_train, y_oof_pred)
    print("xgb OOF confusion matrix on full train:\n", cf)
    
    print("Retraining xgb on full training data ...")
    pipe.fit(X_train_pro, y_train)
    
    y_test_proba = pipe.predict_proba(X_test_pro)[:, 1]
    y_test_pred = (y_test_proba >= best_t).astype(int)
    
    return y_test_pred, best_f1


y_test_pred, best_f1 = training_xgb_oof(X_train_pro, X_test_pro, y_train)

print("Best model: xgb")
print("Best OOF F1_macro:", best_f1)

submission = pd.DataFrame({
    "id": test_ids,
    "label": y_test_pred
})

print(submission)
submission.to_csv("submission.csv", index=False)
print("submission.csv saved!")
