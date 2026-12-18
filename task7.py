"""Генерация ответа в парадигме RAG"""
import functools

import torch

from task4 import build_chunk_embeddings, embed_queries
from task5 import TEST_SET_PATH, load_best_db, load_test_set
from tasks_1_2 import DATA_PATH, format_recipe, load_generator, load_recipes

get_generator = functools.cache(load_generator)

RAG_PROMPT = (
    'Ты - кулинарный ассистент, который отвечает на вопросы пользователя о напитках и блюдах.\n'
    'Для ответа на вопрос пользователя «{user_question}» была найдена следующая информация:\n\n'
    '{recipes}\n\n'
    'Тебе необходимо выдать ответ на вопрос пользователя, используя эту информацию. '
    'Отвечай на основе полученной информации. Не добавляй ничего от себя.\n'
    'Если информации недостаточно для ответа на вопрос, то ответь: информации недостаточно для ответа.\n'
    'Ссылайся на название блюда в ответе.\n'
    'Отвечай на русском.'
)

GEN_PARAMS = dict(do_sample=True, temperature=0.3, top_p=0.9)


def build_prompt(dataset, question, recipe_ids):
    recipes = '\n\n'.join(f'Рецепт {n}.\n{format_recipe(dataset[int(r)])}' for n, r in enumerate(recipe_ids, 1))
    return RAG_PROMPT.format(user_question=question, recipes=recipes)


def rag_answer(questions, db, dataset, generate, k=3, **gen_params):
    query_vecs = embed_queries(questions)
    contexts = [db.search(v, k=k)[0] for v in query_vecs]
    prompts = [build_prompt(dataset, q, ids) for q, ids in zip(questions, contexts)]
    answers = generate(prompts, max_new_tokens=512, batch_size=4, **{**GEN_PARAMS, **gen_params})
    return answers, contexts


def main(data_path=DATA_PATH, test_set_path=TEST_SET_PATH):
    dataset = load_recipes(data_path)
    names = list(dataset['name'])
    chunk_embeddings, chunk_recipe_ids = build_chunk_embeddings(dataset)
    db, _ = load_best_db(chunk_embeddings, chunk_recipe_ids)
    gold_items = [item for item in load_test_set(test_set_path) if item['recipe_ids']]
    generate = get_generator()

    torch.manual_seed(0)
    demo_questions = [
        gold_items[0]['question'],                                   
        gold_items[1]['question'],
        'Что можно приготовить из тыквы и манки?',                  
        'Сколько калорий в 100 граммах авокадо?',                  
    ]
    demo_answers, demo_contexts = rag_answer(demo_questions, db, dataset, generate)

    for question, answer, context in zip(demo_questions, demo_answers, demo_contexts):
        print(f'Question: {question}')
        print(f"Recipes: {'; '.join(names[r] for r in context)}")
        print(f'Answer: {answer}\n' + '=' * 100)
    return db, generate


if __name__ == '__main__':
    main()
