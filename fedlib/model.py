"""Tiny MLP classifier with a *flat* parameter vector (easy to aggregate, clip, mask, compress)."""
import numpy as np


class MLP:
    def __init__(self, d_in, d_h=64, n_cls=2):
        self.d_in, self.d_h, self.n_cls = d_in, d_h, n_cls
        self.shapes = [(d_in, d_h), (d_h,), (d_h, n_cls), (n_cls,)]
        self.sizes = [int(np.prod(s)) for s in self.shapes]
        self.size = int(sum(self.sizes))

    def init_params(self, rng):
        w1 = rng.normal(0, np.sqrt(2.0 / self.d_in), (self.d_in, self.d_h))
        w2 = rng.normal(0, np.sqrt(2.0 / self.d_h), (self.d_h, self.n_cls))
        return np.concatenate([w1.ravel(), np.zeros(self.d_h), w2.ravel(), np.zeros(self.n_cls)]).astype(np.float32)

    def unpack(self, w):
        out, i = [], 0
        for s, n in zip(self.shapes, self.sizes):
            out.append(w[i:i + n].reshape(s))
            i += n
        return out

    def logits(self, w, X):
        W1, b1, W2, b2 = self.unpack(w)
        h = np.maximum(X @ W1 + b1, 0)
        return h @ W2 + b2, h

    def predict(self, w, X):
        return np.argmax(self.logits(w, X)[0], axis=1)

    def loss_per_sample(self, w, X, y):
        z, _ = self.logits(w, X)
        z = z - z.max(axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        return -logp[np.arange(len(y)), y]

    def loss_grad(self, w, X, y):
        W1, b1, W2, b2 = self.unpack(w)
        z1 = X @ W1 + b1
        h = np.maximum(z1, 0)
        z = h @ W2 + b2
        z = z - z.max(axis=1, keepdims=True)
        p = np.exp(z)
        p /= p.sum(axis=1, keepdims=True)
        n = len(y)
        loss = float(-np.log(p[np.arange(n), y] + 1e-12).mean())
        dz = p
        dz[np.arange(n), y] -= 1
        dz /= n
        gW2 = h.T @ dz
        gb2 = dz.sum(0)
        dh = dz @ W2.T
        dh[z1 <= 0] = 0
        gW1 = X.T @ dh
        gb1 = dh.sum(0)
        g = np.concatenate([gW1.ravel(), gb1, gW2.ravel(), gb2]).astype(np.float32)
        return loss, g


def local_train(model, w_global, X, y, epochs, batch, lr, rng, mu=0.0):
    """Mini-batch SGD. mu>0 adds the FedProx proximal term. Returns (w_local, mean_loss)."""
    w = w_global.copy()
    n = len(y)
    losses = []
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            loss, g = model.loss_grad(w, X[idx], y[idx])
            if mu > 0:
                g = g + mu * (w - w_global)
            w -= lr * g
            losses.append(loss)
    return w, float(np.mean(losses)) if losses else 0.0


def metrics(y_true, y_pred):
    """Binary metrics with class 1 (abnormal) as positive."""
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    acc = (tp + tn) / max(1, tp + tn + fp + fn)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    f1 = 2 * prec * rec / max(1e-12, prec + rec)
    return dict(acc=acc, precision=prec, recall=rec, f1=f1, tp=tp, tn=tn, fp=fp, fn=fn)
