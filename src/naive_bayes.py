import numpy as np

class MixedNaiveBayesScratch:
    """
    Naive Bayes that handles both Gaussian (numerical) and
    Categorical (discrete) features.

    P(Y=c | X) ∝ P(Y=c) * ∏_num  GaussianPDF(Xi | μ_c, σ_c)
                          * ∏_cat P(Xi=xi | Y=c)   [Laplace smoothed]
    """

    def __init__(self, cat_idx, num_idx, alpha=1.0):
        self.cat_idx = cat_idx        # column indices of categorical features
        self.num_idx = num_idx        # column indices of numerical features
        self.alpha   = alpha          # Laplace smoothing for categorical

    @staticmethod
    def _gaussian_pdf(x, mean, var):
        """Gaussian probability density (with variance floor for stability)."""
        var = np.maximum(var, 1e-9)
        coeff = 1.0 / np.sqrt(2 * np.pi * var)
        exponent = np.exp(-0.5 * ((x - mean) ** 2) / var)
        return coeff * exponent

    def fit(self, X, y):
        self.classes_ = np.unique(y)
        n_samples = len(y)

        # ── prior probabilities ──
        self.log_prior_ = {}
        for c in self.classes_:
            self.log_prior_[c] = np.log(np.sum(y == c) / n_samples)

        # ── Gaussian params for numerical features ──
        self.gauss_params_ = {}           # {class: {feat_idx: (mean, var)}}
        for c in self.classes_:
            X_c = X[y == c]
            self.gauss_params_[c] = {}
            for idx in self.num_idx:
                mean = X_c[:, idx].mean()
                var  = X_c[:, idx].var()
                self.gauss_params_[c][idx] = (mean, var)

        # ── Categorical likelihoods with Laplace smoothing ──
        self.cat_probs_ = {}              # {class: {feat_idx: {value: log_p}}}
        for c in self.classes_:
            X_c = X[y == c]
            self.cat_probs_[c] = {}
            for idx in self.cat_idx:
                values, counts = np.unique(
                    X[:, idx].astype(int), return_counts=True)  # universe of values
                n_vals = len(values)
                n_c    = X_c.shape[0]
                self.cat_probs_[c][idx] = {}
                for v in values:
                    count_v = np.sum(X_c[:, idx].astype(int) == v)
                    # Laplace smoothed probability
                    p = (count_v + self.alpha) / (n_c + self.alpha * n_vals)
                    self.cat_probs_[c][idx][v] = np.log(p)
        return self

    def _log_likelihood(self, x, c):
        log_like = 0.0

        # Gaussian terms
        for idx in self.num_idx:
            mean, var = self.gauss_params_[c][idx]
            pdf = self._gaussian_pdf(x[idx], mean, var)
            log_like += np.log(pdf + 1e-300)   # clip to avoid log(0)

        # Categorical terms
        for idx in self.cat_idx:
            v = int(x[idx])
            log_p = self.cat_probs_[c][idx].get(
                v, np.log(self.alpha / (1 + self.alpha)))   # unseen value
            log_like += log_p

        return log_like

    def predict_proba(self, X):
        log_posts = np.array([
            [self.log_prior_[c] + self._log_likelihood(x, c)
             for c in self.classes_]
            for x in X
        ])
        # Normalise in log space → softmax
        log_posts -= log_posts.max(axis=1, keepdims=True)
        proba = np.exp(log_posts)
        proba /= proba.sum(axis=1, keepdims=True)
        return proba

    def predict(self, X):
        proba = self.predict_proba(X)
        return self.classes_[np.argmax(proba, axis=1)]
