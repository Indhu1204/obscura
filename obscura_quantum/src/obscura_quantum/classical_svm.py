"""Classical RBF SVM baseline using preprocessed quantum-feature inputs."""

from sklearn.svm import SVC


def build_classical_svm():
    return SVC(kernel="rbf", class_weight="balanced", C=1.0)
