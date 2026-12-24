"""ProAWM on numerical trajectory summaries. All state indices are zero-based."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.spatial.distance import cdist
from scipy.special import softmax
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Six possible endpoints share four late states. Both actions expose four slots.
HEAD = np.array([0, 1, 2, 3, 0, 1])
PLANS = np.array([[0, 4, 1, 5], [0, 4, 2, 3]])  # branch, wait
PATTERNS = np.array(list(product((0, 1), repeat=4)))

# Four feature views of a 66-dimensional observation.
VIEWS = (np.arange(66), np.arange(33), np.r_[0:10, 25:33], np.array([1, 4, 6, 9]))


@dataclass(frozen=True)
class PlannerConfig:
    preferred_action: int = 1
    margin: float = 0.0
    boost: float = 0.0
    retention: float = 0.75
    discount: float = 0.65
    horizon: float = 4.0


class SoftmaxHead:
    """Fit a multinomial model with CUDA forward and backward passes."""

    def __init__(self, c):
        self.c = c

    def fit(self, x, labels):
        self.classes_, inverse = np.unique(labels, return_inverse=True)
        target = torch.as_tensor(inverse, dtype=torch.long, device=x.device)
        shape = (x.shape[1] + 1, len(self.classes_))

        def objective(vector):
            params = torch.as_tensor(
                vector.reshape(shape), device=x.device, dtype=x.dtype
            )
            params.requires_grad_()
            weight, bias = params[:-1], params[-1]
            logits = x @ weight + bias
            penalty = weight.square().sum() / (2 * self.c * len(x))
            loss = torch.nn.functional.cross_entropy(logits, target) + penalty
            loss.backward()
            return loss.item(), params.grad.detach().cpu().numpy().ravel()

        # Preserve the reference L-BFGS-B step and stopping rules. SciPy
        # controls the line search while CUDA evaluates the objective and gradient.
        fit = minimize(
            objective,
            np.zeros(np.prod(shape)),
            jac=True,
            method="L-BFGS-B",
            options={
                "maxiter": 500,
                "maxls": 50,
                "gtol": 1e-4,
                "ftol": 64 * np.finfo(float).eps,
            },
        )
        if not fit.success:
            raise RuntimeError(f"Softmax fit failed: {fit.message}")
        self.params = torch.as_tensor(
            fit.x.reshape(shape), device=x.device, dtype=x.dtype
        )
        return self

    @torch.no_grad()
    def predict_proba(self, x):
        logits = x @ self.params[:-1] + self.params[-1]
        return logits.softmax(dim=1).cpu().numpy()


class FutureOutcomeModel:
    """Learn a transition kernel and terminal outcome probabilities."""

    def fit(self, early, late, targets):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "ProAWM training requires a CUDA-enabled PyTorch installation and an NVIDIA GPU."
            )
        # A root has four late states and six observed terminal outcomes.
        states = late[:, HEAD].reshape(-1, 66)
        self.classes = targets.shape[-1]
        labels = targets.reshape(-1, self.classes).argmax(1)
        self.kernels = []
        self.ensembles = []
        for i, view in enumerate(VIEWS):
            transition = StandardScaler().fit(early[:, view])
            support = transition.transform(early[:, view]).clip(-6, 6)
            scaler = StandardScaler().fit(states[:, view])
            x = scaler.transform(states[:, view]).clip(-6, 6)
            features = torch.as_tensor(x, device="cuda", dtype=torch.float64)
            # With weak regularization on the full feature blocks, rounding
            # affects convergence. Retain the original solver for these two fits.
            regularized = SoftmaxHead(c=0.1).fit(features, labels)
            if i < 2:
                weak = LogisticRegression(C=1.0, max_iter=500).fit(x, labels)
            else:
                weak = SoftmaxHead(c=1.0).fit(features, labels)
            svm = SVC(C=3.0, probability=True, random_state=230 + i).fit(x, labels)
            forest = ExtraTreesClassifier(
                n_estimators=160,
                random_state=361 + i,
                min_samples_leaf=2,
                max_features=0.65,
                n_jobs=1,
            ).fit(x, labels)
            self.kernels.append((view, transition, support))
            self.ensembles.append((view, scaler, regularized, weak, svm, forest))
        return self

    def transitions(self, early):
        """Return one distribution over training roots per early observation."""
        kernels = []
        for view, scaler, support in self.kernels:
            query = scaler.transform(early[:, view]).clip(-6, 6)
            # Retain the reference reduction order for near-tied plans.
            distance = cdist(query, support, metric="sqeuclidean")
            kernels.append(softmax(-15.0 * distance / support.shape[1], axis=1))
        return np.mean(kernels, axis=0)

    def outcomes(self, late):
        """Predict each late state independently. Rejections add no coverage."""
        states = late.reshape(-1, 66)
        linear, svm, forest = [], [], []
        for view, scaler, regularized, weak, svc, trees in self.ensembles:
            x = scaler.transform(states[:, view]).clip(-6, 6)
            features = torch.as_tensor(x, device="cuda", dtype=torch.float64)
            inputs = features if isinstance(weak, SoftmaxHead) else x
            # Some reference cells may have no training examples.
            for clf, data, group in (
                (regularized, features, linear),
                (weak, inputs, linear),
                (svc, x, svm),
                (trees, x, forest),
            ):
                p = np.zeros((len(x), self.classes))
                p[:, clf.classes_] = clf.predict_proba(data)
                group.append(p)
        probs = (
            3 * np.mean(linear, axis=0) + np.mean(svm, axis=0) + np.mean(forest, axis=0)
        ) / 5
        return probs.reshape(*late.shape[:-1], self.classes)[..., :-1]


def compositional_coverage(transition, support, retention):
    """Compute per-cell hit probabilities by composing conditional misses."""
    # The shared late state is drawn once for two descendants. Integrate
    # their joint miss probability before marginalizing over training roots.
    children = support[:, :3]
    miss = 1 - children
    single = transition @ miss.mean(1)
    paired = transition @ (miss * (1 - retention * children)).mean(1)

    # A branch introduces a sibling from a mixture of the prior and the
    # conditional transition. Waiting instead draws two further children.
    prior = np.ones_like(transition) / len(support)
    sibling = support[:, 3]
    sibling_miss = (0.75 * prior + 0.25 * transition) @ (
        (1 - sibling) * (1 - retention * sibling)
    )
    branch = 1 - paired * sibling_miss
    wait = 1 - paired * single**2
    return np.stack((branch, wait), axis=1).clip(0, 1)


class ProAWM:
    """Collection-aware planning for a batch of four roots per round."""

    def __init__(self, config=PlannerConfig()):
        self.config = config

    def fit(self, early, late, targets, counts):
        """Fit on [N,66], [N,4,66] and one-hot [N,6,C+1] training arrays."""
        self.world = FutureOutcomeModel().fit(early, late, targets)
        self.base = targets[..., :-1].mean((0, 1))
        rare = np.zeros(len(counts), dtype=bool)
        rare[np.argsort(counts, kind="stable")[: len(counts) // 2]] = True
        self.weights = 1 + self.config.boost * rare

        # Combine empirical outcomes and model estimates in child order
        # [0, 2, 3, 1]. The last entry is the root-level sibling.
        observed = np.stack(
            (
                (targets[:, 0] + targets[:, 4]) * 0.5,
                targets[:, 2],
                targets[:, 3],
                (targets[:, 1] + targets[:, 5]) * 0.5,
            ),
            axis=1,
        )[..., :-1]
        predicted = self.world.outcomes(late)[:, [0, 2, 3, 1]]
        self.support = 0.5 * observed + 0.5 * predicted
        return self

    def coverage(self, early):
        """Return [roots, 2, cells] for the branch and wait actions."""
        return compositional_coverage(
            self.world.transitions(early), self.support, self.config.retention
        )

    def _uncovered(self, archive, remaining):
        # Discount cells likely to be collected in subsequent rounds.
        weights = self.weights * (1 - self.base) ** (self.config.horizon * remaining)
        return (~archive) * weights

    def choose_plans(self, coverage, archive, remaining):
        """Choose the best joint action across four roots in each episode."""
        miss = 1 - coverage
        joint_miss = 1.0
        for j in range(4):
            joint_miss = joint_miss * miss[:, j, PATTERNS[:, j]]
        weights = self._uncovered(archive, remaining)
        gain = ((1 - joint_miss) * weights[:, None]).sum(-1)
        changes = (PATTERNS != self.config.preferred_action).sum(1)
        gain -= self.config.margin * gain.max(1, keepdims=True) * changes[None]
        return PATTERNS[gain.argmax(1)]

    def choose_slot(self, probs, shared, available, archive, start, remaining):
        """Re-rank visible slots after each feedback update."""
        gain = (probs * self._uncovered(archive, remaining)[:, None]).sum(-1)
        # The first new cell also makes this a productive round.
        fresh = (archive == start).all(1)
        gain += fresh[:, None] * (probs * (~archive)[:, None]).sum(-1)
        reused = (shared & (~available)[:, None, :]).any(2)
        gain *= 1 - self.config.discount * reused
        return np.where(available, gain, -np.inf).argmax(1)
