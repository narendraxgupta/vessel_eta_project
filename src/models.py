
from dataclasses import dataclass
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC, SVR
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False
try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    HAS_CATBOOST = True
except ImportError:
    HAS_CATBOOST = False

@dataclass
class ModelSpec:
    task: str  # 'dest' or 'eta'
    kind: str  # 'logreg'|'xgb'|'svm'|'rf'|'lgbm'|'catboost'

def build_model(spec: ModelSpec):
    if spec.task == 'dest':
        if spec.kind == 'logreg':
            return LogisticRegression(max_iter=200, random_state=42)
        elif spec.kind == 'svm':
            return SVC(kernel='rbf', probability=True, random_state=42)
        elif spec.kind == 'rf':
            return RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42, n_jobs=-1)
        elif spec.kind == 'lgbm':
            if not HAS_LIGHTGBM:
                raise ImportError("LightGBM not installed. Run: pip install lightgbm")
            return LGBMClassifier(n_estimators=300, max_depth=6, random_state=42, n_jobs=-1, verbose=-1)
        elif spec.kind == 'catboost':
            if not HAS_CATBOOST:
                raise ImportError("CatBoost not installed. Run: pip install catboost")
            return CatBoostClassifier(iterations=300, depth=6, random_state=42, verbose=False)
        else:  # xgb
            return XGBClassifier(n_estimators=300, max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method='hist', random_state=42)
    else:  # eta
        if spec.kind == 'svm':
            return SVR(kernel='rbf')
        elif spec.kind == 'rf':
            return RandomForestRegressor(n_estimators=400, max_depth=10, random_state=42, n_jobs=-1)
        elif spec.kind == 'lgbm':
            if not HAS_LIGHTGBM:
                raise ImportError("LightGBM not installed. Run: pip install lightgbm")
            return LGBMRegressor(n_estimators=400, max_depth=6, random_state=42, n_jobs=-1, verbose=-1)
        elif spec.kind == 'catboost':
            if not HAS_CATBOOST:
                raise ImportError("CatBoost not installed. Run: pip install catboost")
            return CatBoostRegressor(iterations=400, depth=6, random_state=42, verbose=False)
        else:  # xgb
            return XGBRegressor(n_estimators=400, max_depth=6, subsample=0.8, colsample_bytree=0.8, tree_method='hist', random_state=42)
