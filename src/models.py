"""The two classic models. Both take covariance matrices, not raw signals.

A covariance matrix (channels x channels) describes one trial: how strong each
channel is, and how the channels move together.

No setting was tuned on our data: these are common default values.
"""

import numpy as np
from pyriemann.estimation import Covariances
from pyriemann.spatialfilters import CSP
from pyriemann.tangentspace import TangentSpace
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def simple_covariances(X):
    """Plain covariance of each trial (used by CSP)."""
    X = X.astype(np.float64)
    return X @ X.transpose(0, 2, 1) / X.shape[2]


def oas_covariances(X):
    """OAS covariance of each trial: more stable with short signals (used by Riemannian)."""
    return Covariances("oas").transform(X.astype(np.float64))


def make_csp_svm():
    """CSP: 6 channel mixtures that best separate left and right -> log-variance -> RBF-SVM."""
    return make_pipeline(CSP(nfilter=6, log=True), StandardScaler(), SVC(kernel="rbf"))


def make_riemann_lr():
    """Tangent space: turns covariance matrices into normal features -> logistic regression."""
    return make_pipeline(TangentSpace(metric="riemann"), LogisticRegression(max_iter=1000))


# name in the results file: (covariance function, model function)
CLASSIC_MODELS = {
    "csp_svm": (simple_covariances, make_csp_svm),
    "riemann_lr": (oas_covariances, make_riemann_lr),
}
