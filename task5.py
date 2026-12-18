"""Подбор параметров LSH"""
import json
import os
import time

import matplotlib.pyplot as plt
import numpy as np
from tqdm.auto import tqdm

from task4 import build_chunk_embeddings, build_db, embed_queries
from tasks_1_2 import DATA_PATH, load_recipes

K = 10
M_GRID = [4, 6, 8, 10, 12, 16]     
L_GRID = [1, 2, 4, 8, 16, 32, 64]  
TEST_SET_PATH = 'test_set.json'
PARAMS_PATH = 'lsh_params.json'


def load_test_set(path=TEST_SET_PATH):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def run_queries(db, query_vectors, exact=False):
    """Результаты поиска по всем запросам и среднее время на запрос."""
    start = time.perf_counter()
    results = [db.search(q, k=K, exact=exact)[0] for q in query_vectors]
    return results, (time.perf_counter() - start) / len(query_vectors)


def recall_at_k(results, exact_results):
    return np.mean([len(set(res) & set(ex)) / K for res, ex in zip(results, exact_results)])


def grid_search(chunk_embeddings, chunk_recipe_ids, query_vectors, exact_results):
    recalls = np.zeros((len(M_GRID), len(L_GRID)))
    times = np.zeros_like(recalls)
    for i, m in enumerate(tqdm(M_GRID)):
        for j, L in enumerate(L_GRID):
            db_lsh = build_db(chunk_embeddings, chunk_recipe_ids, n_planes=m, n_tables=L)
            results, times[i, j] = run_queries(db_lsh, query_vectors)
            recalls[i, j] = recall_at_k(results, exact_results)
    return recalls, times


def plot_grid(recalls, times, exact_time):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for i, m in enumerate(M_GRID):
        axes[0].plot(L_GRID, recalls[i], marker='o', label=f'm={m}')
        axes[1].plot(L_GRID, times[i] * 1e3, marker='o', label=f'm={m}')
    axes[1].axhline(exact_time * 1e3, color='black', linestyle='--', label='полный перебор')

    axes[0].set(xscale='log', xlabel='L', ylabel=f'recall@{K}', title='Recall')
    axes[1].set(xscale='log', xlabel='L', ylabel='мс на запрос', title='Время поиска')
    for ax in axes:
        ax.set_xticks(L_GRID, L_GRID)
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.show()


def load_best_db(chunk_embeddings, chunk_recipe_ids, path=PARAMS_PATH):
    params = {'n_planes': 10, 'n_tables': 10}
    if os.path.exists(path):
        with open(path) as f:
            params.update(json.load(f))
    return build_db(chunk_embeddings, chunk_recipe_ids, **params), params


def choose_params(data_path=DATA_PATH, test_set_path=TEST_SET_PATH):
    dataset = load_recipes(data_path)
    chunk_embeddings, chunk_recipe_ids = build_chunk_embeddings(dataset)
    test_set = load_test_set(test_set_path)
    query_vectors = embed_queries([item['question'] for item in test_set])

    exact_results, exact_time = run_queries(build_db(chunk_embeddings, chunk_recipe_ids), query_vectors, exact=True)
    recalls, times = grid_search(chunk_embeddings, chunk_recipe_ids, query_vectors, exact_results)
    plot_grid(recalls, times, exact_time)

    return chunk_embeddings, chunk_recipe_ids


def main(chunk_embeddings, chunk_recipe_ids, n_planes=10, n_tables=10):
    params = {'n_planes': n_planes, 'n_tables': n_tables}
    with open(PARAMS_PATH, 'w') as f:
        json.dump(params, f)
    return build_db(chunk_embeddings, chunk_recipe_ids, **params), params


if __name__ == '__main__':
    main()
