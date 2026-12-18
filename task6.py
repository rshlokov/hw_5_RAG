"""Recall@k и MRR"""
import json

import numpy as np
import pandas as pd

from task4 import build_chunk_embeddings, embed_queries
from task5 import K, TEST_SET_PATH, load_best_db, load_test_set
from tasks_1_2 import DATA_PATH, load_recipes

BASELINE_PATH = 'baseline_metrics.json'

def gold_rank(found, gold_ids):
    for rank, recipe_id in enumerate(found, 1):
        if recipe_id in gold_ids:
            return rank
    return 0


def retrieval_metrics(results, items, ks=(1, 3, 5, 10)):
    ranks = np.array([gold_rank(found, item['recipe_ids']) for found, item in zip(results, items)])
    metrics = {f'Recall@{k}': np.mean((ranks > 0) & (ranks <= k)) for k in ks}
    metrics['MRR'] = np.mean(np.where(ranks > 0, 1 / np.maximum(ranks, 1), 0))
    return metrics


def main(data_path=DATA_PATH, test_set_path=TEST_SET_PATH):
    dataset = load_recipes(data_path)
    chunk_embeddings, chunk_recipe_ids = build_chunk_embeddings(dataset)
    db, params = load_best_db(chunk_embeddings, chunk_recipe_ids)

    gold_items = [item for item in load_test_set(test_set_path) if item['recipe_ids']]
    query_vectors = embed_queries([item['question'] for item in gold_items])
    lsh_results = [db.search(q, k=K)[0] for q in query_vectors]

    baseline = {
        f"LSH (m={params['n_planes']}, L={params['n_tables']})": retrieval_metrics(lsh_results, gold_items),
    }
    with open(BASELINE_PATH, 'w', encoding='utf-8') as f:
        json.dump(baseline, f, ensure_ascii=False, indent=2)

    table = pd.DataFrame(baseline).T.round(3)
    print(table)
    return table


if __name__ == '__main__':
    main()
