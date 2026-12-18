import ast
import re

import numpy as np
import pandas as pd
from nltk.stem.snowball import SnowballStemmer

from task4 import build_chunk_embeddings, embed_queries
from task5 import load_best_db
from task7 import get_generator
from tasks_1_2 import DATA_PATH, load_recipes, parse_json

TOP_K = 5

SELF_QUERY_SYSTEM = (
    'You extract search filters from a user request to a recipe database.\n'
    'Return JSON: {"query": "...", "include": [...], "exclude": [...]}.\n'
    '"include" - products that must be in the recipe.\n'
    '"exclude" - products that must not be in the recipe (after words like "без", "не люблю", "нет").\n'
    'Write products in Russian in the nominative case, as in an ingredient list ("клубника", "яйцо"). '
    'Only concrete products, not dish types, tastes or ways of cooking.\n'
    '"query" - the request in Russian without the excluded products: dish type, taste, way of cooking '
    'and the included products.\n'
    'If there are no products, leave the lists empty. Respond with JSON only.\n\n'
    'Example:\nRequest: хочу что-то сладкое клубничное, но без манго\n'
    'JSON: {"query": "сладкий десерт с клубникой", "include": ["клубника"], "exclude": ["манго"]}'
)

# Запросы с ограничениями и эталонные фильтры (по ним проверяем, соблюдает ли выдача ограничения)
REQUESTS = [
    ('Хочу что-то сладкое клубничное, но без манго', ['клубника'], ['манго']),
    ('Шоколадный десерт без яиц', ['шоколад'], ['яйцо']),
    ('Салат с курицей без майонеза', ['курица'], ['майонез']),
    ('Суп с грибами без картошки', ['грибы'], ['картофель']),
    ('Что приготовить из кабачков без сыра?', ['кабачок'], ['сыр']),
    ('Пирог с яблоками и корицей без дрожжей', ['яблоко', 'корица'], ['дрожжи']),
    ('Блюдо из свинины, только я не люблю чеснок', ['свинина'], ['чеснок']),
    ('Выпечка с творогом без сахара', ['творог'], ['сахар']),
    ('Рис с креветками', ['рис', 'креветки'], []),
    ('Печенье с орехами без сливочного масла', ['орехи'], ['масло сливочное']),
    ('Каша с тыквой на молоке', ['тыква', 'молоко'], []),
    ('Оладьи без кефира и без яиц', [], ['кефир', 'яйцо']),
    ('Курица с ананасами без сыра', ['курица', 'ананас'], ['сыр']),
    ('Мясо в духовке без майонеза и сметаны', [], ['майонез', 'сметана']),
]

stemmer = SnowballStemmer('russian')


def stems(text):
    return [stemmer.stem(w) for w in re.findall(r'[а-яa-z]+', text.lower().replace('ё', 'е'))]


def same_word(a, b):
    """Одно слово с точностью до окончания: «клубника» ~ «клубничный», «курица» ~ «куриное», но не «корица» ~ «кориандр»."""
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return a == b or (n >= 4 and max(len(a), len(b)) - n <= 2)


class IngredientIndex:
    """Для продукта находит все рецепты, в списке ингредиентов которых он есть."""

    def __init__(self, dataset):
        recipe_ingredients = [ast.literal_eval(x) for x in dataset['ingredients']]
        self.n_recipes = len(recipe_ingredients)
        self.vocab = {} 
        for recipe_id, ingredients in enumerate(recipe_ingredients):
            for ingredient in ingredients:
                self.vocab.setdefault(ingredient, []).append(recipe_id)
        self.vocab_stems = {ingredient: stems(ingredient) for ingredient in self.vocab}

    def recipes_with(self, product):
        product_stems = stems(product)
        matched = [ingredient for ingredient, ingredient_stems in self.vocab_stems.items()
                   if product_stems and all(any(same_word(p, s) for s in ingredient_stems) for p in product_stems)]
        if not matched:
            return None
        mask = np.zeros(self.n_recipes, dtype=bool)
        for ingredient in matched:
            mask[self.vocab[ingredient]] = True
        return mask

    def allowed(self, include=(), exclude=()):
        mask = np.ones(self.n_recipes, dtype=bool)
        for product in include:
            found = self.recipes_with(product)
            if found is not None:
                mask &= found
        for product in exclude:
            found = self.recipes_with(product)
            if found is not None:
                mask &= ~found
        return mask


def extract_filters(generate, requests):
    outputs = generate(requests, system=SELF_QUERY_SYSTEM, max_new_tokens=128, batch_size=8)
    filters = []
    for request, output in zip(requests, outputs):
        f = parse_json(output) or {}
        as_list = lambda x: [str(p) for p in x] if isinstance(x, list) else []
        filters.append({'query': str(f.get('query') or request),
                        'include': as_list(f.get('include')), 'exclude': as_list(f.get('exclude'))})
    return filters


def filtered_search(chunk_embeddings, chunk_recipe_ids, query_vector, mask, k=TOP_K):
    chunk_ids = np.flatnonzero(mask[chunk_recipe_ids])
    order = chunk_ids[np.argsort(-(chunk_embeddings[chunk_ids] @ query_vector))]
    recipes = chunk_recipe_ids[order]
    _, first = np.unique(recipes, return_index=True)  # лучший кусок каждого рецепта
    return recipes[np.sort(first)[:k]]


def self_query_search(generate, index, chunk_embeddings, chunk_recipe_ids, requests, k=TOP_K):
    filters = extract_filters(generate, requests)
    query_vectors = embed_queries([f['query'] for f in filters])
    results = [filtered_search(chunk_embeddings, chunk_recipe_ids, v, index.allowed(f['include'], f['exclude']), k)
               for f, v in zip(filters, query_vectors)]
    return results, filters


def satisfied_share(index, results, requests):
    return np.mean([np.mean(index.allowed(include, exclude)[found]) if len(found) else 0
                    for found, (_, include, exclude) in zip(results, requests)])


def same_filters(predicted, reference):
    norm = lambda products: {' '.join(stems(p)) for p in products}
    return norm(predicted) == norm(reference)


def main(data_path=DATA_PATH, requests=REQUESTS):
    dataset = load_recipes(data_path)
    names = list(dataset['name'])
    index = IngredientIndex(dataset)
    chunk_embeddings, chunk_recipe_ids = build_chunk_embeddings(dataset)
    db, _ = load_best_db(chunk_embeddings, chunk_recipe_ids)
    generate = get_generator()

    questions = [r[0] for r in requests]
    plain = [db.search(v, k=TOP_K)[0] for v in embed_queries(questions)]
    self_query, filters = self_query_search(generate, index, chunk_embeddings, chunk_recipe_ids, questions)

    table = pd.Series({
        'Обычный поиск': satisfied_share(index, plain, requests),
        'Self-Query': satisfied_share(index, self_query, requests),
    }, name=f'Доля рецептов в топ-{TOP_K}, соблюдающих ограничения')
    print(table.round(3).to_string())
    correct = [same_filters(f['include'], inc) and same_filters(f['exclude'], exc)
               for f, (_, inc, exc) in zip(filters, requests)]
    print(f'Фильтры выделены верно: {sum(correct)} из {len(requests)}\n')

    for (question, inc, exc), f, p, s, ok in zip(requests, filters, plain, self_query, correct):
        print(f"{question}\n  фильтры: include={f['include']}, exclude={f['exclude']}, query={f['query']!r}"
              f"{'' if ok else f'  (эталон: include={inc}, exclude={exc})'}\n"
              f"  обычный поиск: {'; '.join(names[r] for r in p[:3])}\n"
              f"  Self-Query:    {'; '.join(names[r] for r in s[:3])}")
    return table, filters


if __name__ == '__main__':
    main()
