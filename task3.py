"""LSH-поиск"""
import matplotlib.pyplot as plt
import numpy as np


def normalize(X):
    X = np.asarray(X, dtype=np.float32)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def top_k(scores, k):
    """Индексы k наибольших значений по убыванию"""
    if len(scores) > k:
        idx = np.argpartition(-scores, k - 1)[:k]
    else:
        idx = np.arange(len(scores))
    return idx[np.argsort(-scores[idx])]


EMPTY = np.empty(0, dtype=np.int64)


class LSHIndex:

    def __init__(self, dim, n_planes=10, n_tables=10, seed=0):
        rng = np.random.default_rng(seed)
        self.planes = rng.standard_normal((n_tables, n_planes, dim)).astype(np.float32)
        self.powers = 1 << np.arange(n_planes)  
        self.tables = [{} for _ in range(n_tables)] 
        self.vectors = np.empty((0, dim), dtype=np.float32)

    def hashes(self, X):
        n_tables, n_planes, dim = self.planes.shape
        bits = (X @ self.planes.reshape(-1, dim).T > 0).reshape(len(X), n_tables, n_planes)
        return bits @ self.powers

    def add(self, X):
        X = normalize(X).reshape(-1, self.vectors.shape[1])
        codes = self.hashes(X)
        ids = np.arange(len(self.vectors), len(self.vectors) + len(X))
        for t, table in enumerate(self.tables):
            order = np.argsort(codes[:, t], kind='stable')
            keys, starts = np.unique(codes[order, t], return_index=True)
            for key, group in zip(keys, np.split(ids[order], starts[1:])):
                table[key] = np.concatenate([table[key], group]) if key in table else group
        self.vectors = np.vstack([self.vectors, X])

    def candidates(self, q):
        """Все векторы, у которых хеш совпал с хешем запроса хотя бы в одной таблице."""
        codes = self.hashes(q[None])[0]
        found = [table.get(code, EMPTY) for table, code in zip(self.tables, codes)]
        return np.unique(np.concatenate(found))

    def search(self, q, k=10):
        """Приближенный поиск"""
        q = normalize(q)
        cand = self.candidates(q)
        scores = self.vectors[cand] @ q
        best = top_k(scores, k)
        return cand[best], scores[best]

    def exact_search(self, q, k=10):
        """Полный перебор"""
        scores = self.vectors @ normalize(q)
        best = top_k(scores, k)
        return best, scores[best]

    def __len__(self):
        return len(self.vectors)


def main():
    rng = np.random.default_rng(0)
    points = rng.uniform(-1, 1, size=(2000, 2))
    db_2d = LSHIndex(dim=2, n_planes=3, n_tables=2)
    db_2d.add(points[:1000])
    db_2d.add(points[1000:])  # добавление по частям

    query = np.array([0.6, 0.4])
    cand = db_2d.candidates(normalize(query))
    found, _ = db_2d.search(query, k=20)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.5))
    axes[0].scatter(*points.T, c=db_2d.hashes(normalize(points))[:, 0], cmap='tab10', s=5)
    axes[0].set_title('Первая хеш-таблица')
    axes[1].scatter(*points.T, c='lightgray', s=5, label='все точки')
    axes[1].scatter(*points[cand].T, c='tab:blue', s=5, label='кандидаты LSH')
    axes[1].scatter(*points[found].T, c='tab:red', s=20, label='найденные 20 ближайших')
    axes[1].scatter(*query, c='green', s=25, label='запрос')
    axes[1].set_title('Поиск ближайших по косинусу')
    axes[1].legend(loc='lower left')
    for ax in axes:
        ax.set_aspect('equal')
    plt.show()
    return db_2d


if __name__ == '__main__':
    main()
