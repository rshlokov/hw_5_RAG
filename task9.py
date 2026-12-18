"""Реранкинг моделью Qwen3-Reranker-0.6B."""
import functools
import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from task4 import QUERY_INSTRUCT, build_chunk_embeddings, embed_queries
from task5 import K, TEST_SET_PATH, load_best_db, load_test_set
from task6 import retrieval_metrics
from tasks_1_2 import DATA_PATH, load_recipes, split_recipes

RERANKER_NAME = 'Qwen/Qwen3-Reranker-0.6B'
N_GRID = [10, 20, 30, 50]  
RERANK_PATH = 'rerank_metrics.json'

PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct '
    'provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
)
SUFFIX = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'


@functools.cache
def load_reranker():
    """Модель загружается один раз за сессию, повторные вызовы берут ее из кэша."""
    tokenizer = AutoTokenizer.from_pretrained(RERANKER_NAME, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(
        RERANKER_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    ).to('cuda' if torch.cuda.is_available() else 'cpu').eval()
    yes_id, no_id = tokenizer.convert_tokens_to_ids(['yes', 'no'])
    return tokenizer, model, yes_id, no_id


@torch.inference_mode()
def rerank_scores(query, documents, batch_size=16):
    """Релевантность каждого документа запросу"""
    tokenizer, model, yes_id, no_id = load_reranker()
    texts = [f'{PREFIX}<Instruct>: {QUERY_INSTRUCT}\n<Query>: {query}\n<Document>: {doc}{SUFFIX}'
             for doc in documents]
    scores = []
    for start in range(0, len(texts), batch_size):
        batch = tokenizer(texts[start:start + batch_size], padding=True, return_tensors='pt').to(model.device)
        logits = model(**batch).logits[:, -1, [no_id, yes_id]].float()  
        scores.append(torch.softmax(logits, dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(scores)


def build_chunk_texts(dataset):
    chunks, chunk_recipe_ids = split_recipes(dataset['text'])
    names = list(dataset['name'])
    return [f'{names[r]}. {chunk}' for chunk, r in zip(chunks, chunk_recipe_ids)]


def search_with_chunks(db, query_vector, n, chunks_per_recipe=20):
    chunk_ids, _ = db.index.search(query_vector, n * chunks_per_recipe)
    recipes = db.recipe_ids[chunk_ids]
    _, first = np.unique(recipes, return_index=True)  # первое (лучшее) вхождение каждого рецепта
    first = np.sort(first)[:n]
    return recipes[first], chunk_ids[first]


def rerank_search(db, chunk_texts, question, query_vector, k=K, n=30):
    recipe_ids, chunk_ids = search_with_chunks(db, query_vector, n)
    scores = rerank_scores(question, [chunk_texts[c] for c in chunk_ids])
    order = np.argsort(-scores)[:k]
    return recipe_ids[order], scores[order]


def evaluate(db, chunk_texts, gold_items, query_vectors):
    rows = {}

    start = time.perf_counter()
    results = [db.search(q, k=K)[0] for q in query_vectors]
    rows['LSH без реранкера'] = {**retrieval_metrics(results, gold_items),
                                 'мс на запрос': (time.perf_counter() - start) / len(gold_items) * 1e3}

    for n in tqdm(N_GRID):
        start = time.perf_counter()
        results = [rerank_search(db, chunk_texts, item['question'], q, k=K, n=n)[0]
                   for item, q in zip(gold_items, query_vectors)]
        rows[f'Реранкер, N={n}'] = {**retrieval_metrics(results, gold_items),
                                    'мс на запрос': (time.perf_counter() - start) / len(gold_items) * 1e3}
    return pd.DataFrame(rows).T


def plot_rerank(table):
    base, rerank = table.iloc[0], table.iloc[1:]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for metric, color in zip(['Recall@1', 'Recall@5', 'Recall@10', 'MRR'], plt.cm.tab10.colors):
        axes[0].plot(N_GRID, rerank[metric], marker='o', color=color, label=metric)
        axes[0].axhline(base[metric], color=color, linestyle='--', alpha=0.6)
    axes[0].set(xlabel='N', ylabel='Значение метрики',
                title='Качество')

    axes[1].plot(N_GRID, rerank['мс на запрос'], marker='o', label='с реранкером')
    axes[1].axhline(base['мс на запрос'], color='black', linestyle='--', label='без реранкера')
    axes[1].set(xlabel='N)', ylabel='мс на запрос', yscale='log',
                title='Время')
    for ax in axes:
        ax.set_xticks(N_GRID)
        ax.grid(alpha=0.3)
        ax.legend()
    plt.tight_layout()
    plt.show()


def main(data_path=DATA_PATH, test_set_path=TEST_SET_PATH):
    dataset = load_recipes(data_path)
    chunk_embeddings, chunk_recipe_ids = build_chunk_embeddings(dataset)
    chunk_texts = build_chunk_texts(dataset)
    db, _ = load_best_db(chunk_embeddings, chunk_recipe_ids)

    gold_items = [item for item in load_test_set(test_set_path) if item['recipe_ids']]
    query_vectors = embed_queries([item['question'] for item in gold_items])

    rerank_scores('прогрев', ['прогрев'])  # первый вызов модели медленный, не учитываем его во времени
    table = evaluate(db, chunk_texts, gold_items, query_vectors)
    with open(RERANK_PATH, 'w', encoding='utf-8') as f:
        json.dump(table.to_dict(orient='index'), f, ensure_ascii=False, indent=2)

    print(table.round(3))
    plot_rerank(table)
    return table


if __name__ == '__main__':
    main()
