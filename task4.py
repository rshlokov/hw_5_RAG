"""Векторная БД на эмбеддингах Qwen3-Embedding-0.6B."""
import functools
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
from transformers import AutoModel, AutoTokenizer

from task3 import LSHIndex
from tasks_1_2 import DATA_PATH, load_recipes, split_recipes

EMB_MODEL_NAME = 'Qwen/Qwen3-Embedding-0.6B'
QUERY_INSTRUCT = 'Given a cooking question, retrieve recipe passages that answer the question'
EMB_PATH = 'chunk_embeddings.npy'


@functools.cache
def load_embedder():
    """Модель загружается один раз за сессию, повторные вызовы берут ее из кэша."""
    tokenizer = AutoTokenizer.from_pretrained(EMB_MODEL_NAME, padding_side='left')
    model = AutoModel.from_pretrained(
        EMB_MODEL_NAME,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
    ).to('cuda' if torch.cuda.is_available() else 'cpu').eval()
    return tokenizer, model


@torch.inference_mode()
def embed(texts, batch_size=64, max_length=512):
    tokenizer, model = load_embedder()
    order = np.argsort([-len(t) for t in texts])  
    embeddings = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    for start in tqdm(range(0, len(texts), batch_size), disable=len(texts) <= batch_size):
        idx = order[start:start + batch_size]
        batch = tokenizer([texts[i] for i in idx], padding=True, truncation=True,
                          max_length=max_length, return_tensors='pt').to(model.device)
        last_token = model(**batch).last_hidden_state[:, -1] 
        embeddings[idx] = F.normalize(last_token.float(), dim=-1).cpu().numpy()
    return embeddings


def embed_queries(queries):
    return embed([f'Instruct: {QUERY_INSTRUCT}\nQuery:{q}' for q in queries])


class RecipeDB:

    def __init__(self, dim, **lsh_params):
        self.index = LSHIndex(dim, **lsh_params)
        self.recipe_ids = np.empty(0, dtype=np.int64)  # из какого рецепта каждый кусок

    def add(self, vectors, recipe_ids):
        self.index.add(vectors)
        self.recipe_ids = np.concatenate([self.recipe_ids, recipe_ids])

    def search(self, query_vector, k=10, exact=False, chunks_per_recipe=20):
        search = self.index.exact_search if exact else self.index.search
        chunk_ids, scores = search(query_vector, k * chunks_per_recipe)  
        recipes = self.recipe_ids[chunk_ids]
        _, first = np.unique(recipes, return_index=True)
        first = np.sort(first)[:k]
        return recipes[first], scores[first]


def build_chunk_embeddings(dataset, path=EMB_PATH):
    """Разбивает рецепты на куски и векторизует их"""
    chunks, chunk_recipe_ids = split_recipes(dataset['text'])
    names = list(dataset['name'])
    chunk_texts = [f'{names[r]}. {chunk}' for chunk, r in zip(chunks, chunk_recipe_ids)]

    chunk_embeddings = embed(chunk_texts)
    np.save(path, chunk_embeddings)
    return chunk_embeddings, chunk_recipe_ids


def build_db(chunk_embeddings, chunk_recipe_ids, **lsh_params):
    db = RecipeDB(chunk_embeddings.shape[1], **lsh_params)
    db.add(chunk_embeddings, chunk_recipe_ids)
    return db


def retrieve(db, query, k=5, exact=False):
    return db.search(embed_queries([query])[0], k=k, exact=exact)


def main(data_path=DATA_PATH):
    dataset = load_recipes(data_path)
    chunk_embeddings, chunk_recipe_ids = build_chunk_embeddings(dataset)

    start = time.perf_counter()
    db = build_db(chunk_embeddings, chunk_recipe_ids)
    return db


if __name__ == '__main__':
    main()
