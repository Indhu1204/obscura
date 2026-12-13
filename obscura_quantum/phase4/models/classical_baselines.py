"""Original classical RBF SVM and train-fitted representation scalers."""
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import MinMaxScaler

def build_rbf(c=1.0,gamma='scale'):
    return SVC(kernel='rbf',C=c,gamma=gamma,class_weight='balanced')

def fit_pca_features(x_train,x_other,n_components):
    if n_components>min(x_train.shape):
        raise ValueError(f"PCA({n_components}) exceeds {x_train.shape[1]} available source features")
    pca=PCA(n_components=n_components,svd_solver='full')
    ztr=pca.fit_transform(x_train); zot=pca.transform(x_other)
    scaler=MinMaxScaler(feature_range=(0.0,3.141592653589793),clip=True).fit(ztr)
    return scaler.transform(ztr),scaler.transform(zot),pca,scaler
