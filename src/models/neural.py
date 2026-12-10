import numpy as np
import torch
from torch import nn

from src.models.base import GlobalModel
from src.models.dataset import HISTORY_WEEKS

SCALE = 100  # learn the change in points of share
CATEGORIES = ["type", "appid"]


class MLP(GlobalModel):
    """Feed-forward network with type and game embeddings and weighted Huber loss."""

    def __init__(
        self,
        games,
        hidden=(256, 128),
        embedding=8,
        delta=5.0,
        epochs=40,
        batch=4096,
        lr=1e-3,
        patience=4,
        history_weeks=HISTORY_WEEKS,
        train_share=1.0,
        seed=0,
        device=None,
    ):
        super().__init__(games, history_weeks, train_share, seed)
        self.hidden, self.embedding, self.delta = hidden, embedding, delta
        self.epochs, self.batch, self.lr, self.patience = epochs, batch, lr, patience
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net = None

    def _train(self, x, rows, valid):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        numeric = x.drop(columns=CATEGORIES)
        self.columns = list(numeric.columns)
        self.mean, self.std = numeric[~valid].mean(), numeric[~valid].std().replace(0, 1).fillna(1)
        self.codes = {c: {v: i + 1 for i, v in enumerate(x[c].cat.categories)} for c in CATEGORIES}
        inputs = self._tensors(x)
        target = torch.tensor((rows["change"] * SCALE).to_numpy(), dtype=torch.float32)
        weight = torch.tensor(rows["weight"].to_numpy(), dtype=torch.float32)

        self.net = _Net(
            2 * len(self.columns),
            [len(self.codes[c]) + 1 for c in CATEGORIES],
            self.embedding,
            self.hidden,
        ).to(self.device)
        optimizer = torch.optim.Adam(self.net.parameters(), lr=self.lr)
        train_index = np.flatnonzero(~valid)
        best, best_state, waited = -np.inf, None, 0
        for _ in range(self.epochs):
            self.net.train()
            for batch in np.array_split(
                rng.permutation(train_index), max(1, len(train_index) // self.batch)
            ):
                xb = [t[batch].to(self.device) for t in inputs]
                loss = nn.functional.huber_loss(
                    self.net(*xb), target[batch].to(self.device), reduction="none", delta=self.delta
                )
                w = weight[batch].to(self.device)
                loss = (w * loss).sum() / w.sum()
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            r2 = self._valid_r2(x, rows, valid)
            if r2 > best:
                best, waited = r2, 0
                best_state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                waited += 1
                if waited >= self.patience:
                    break
        self.net.load_state_dict(best_state)
        self.valid_r2 = best

    def _tensors(self, x):
        numeric = x[self.columns]
        missing = numeric.isna().astype(np.float32).to_numpy()
        values = ((numeric - self.mean) / self.std).fillna(0).astype(np.float32).to_numpy()
        dense = torch.tensor(np.hstack([values, missing]))
        cats = [
            torch.tensor(
                x[c].map(self.codes[c]).astype(float).fillna(0).astype(np.int64).to_numpy()
            )
            for c in CATEGORIES
        ]  # 0: unseen type or game
        return [dense, *cats]

    @torch.no_grad()
    def _change(self, x):
        self.net.eval()
        inputs, out = self._tensors(x), []
        for start in range(0, len(x), 65536):
            out.append(self.net(*[t[start : start + 65536].to(self.device) for t in inputs]).cpu())
        return torch.cat(out).numpy().astype(float) / SCALE


class _Net(nn.Module):
    def __init__(self, n_dense, n_categories, embedding, hidden):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(n, embedding) for n in n_categories)
        layers, width = [], n_dense + embedding * len(n_categories)
        for size in hidden:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(0.1)]
            width = size
        self.body = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, dense, *categories):
        embedded = [e(c) for e, c in zip(self.embeddings, categories, strict=True)]
        return self.body(torch.cat([dense, *embedded], dim=1)).squeeze(1)
