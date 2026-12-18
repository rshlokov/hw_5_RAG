"""Агент с инструментами."""
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch
import trafilatura
from ddgs import DDGS
from tqdm.auto import tqdm

from task4 import build_chunk_embeddings, embed_queries
from task5 import TEST_SET_PATH, load_best_db, load_test_set
from task7 import get_generator, rag_answer
from task8 import judge
from task9 import build_chunk_texts, rerank_search
from tasks_1_2 import DATA_PATH, format_recipe, load_recipes, parse_json

MAX_STEPS = 4             
N_RERANK = 10             
MAX_RECIPE_CHARS = 2500   # ограничение длины одного рецепта в контексте
MAX_PAGE_CHARS = 2000     # ограничение длины одной веб-страницы в контексте
MAX_CONTEXT_CHARS = 12000 
RESULTS_PATH = 'agent_results.json'

TOOLS = [
    {'type': 'function', 'function': {
        'name': 'search_recipes',
        'description': 'Search the database of user recipes. Returns several best matching recipes '
                       '(name, ingredients, text). Use it for questions about cooking dishes and drinks.',
        'parameters': {'type': 'object', 'required': ['query'], 'properties': {
            'query': {'type': 'string', 'description': 'Search query in Russian, e.g. the name of a dish'}}},
    }},
    {'type': 'function', 'function': {
        'name': 'web_search',
        'description': 'Search the internet. Returns the text of several found pages. Use it for questions '
                       'that recipes cannot answer: history of dishes, calories, properties of products.',
        'parameters': {'type': 'object', 'required': ['query'], 'properties': {
            'query': {'type': 'string', 'description': 'Search query'}}},
    }},
]

AGENT_SYSTEM = (
    'You are a culinary assistant. Use the tools to answer. '
    'For questions about cooking dishes, search the recipe database first (search_recipes). '
    'If the found recipes do not contain the answer or the question is not about cooking (history of dishes, '
    'calories, properties of products), search the internet (web_search). '
    'Answer only based on the tool results, do not make anything up. '
    'Refer to the name of the dish or the source. Answer briefly and in Russian.'
)
FINAL_PROMPT = 'The tool call limit is reached. Give the final answer based on the information already found.'

TOOL_CALL_RE = re.compile(r'<tool_call>(.*?)(?:</tool_call>|$)', re.S)  # формат вызова Qwen3


def find_pages(query, max_results):
    for backend in ('yandex', 'auto'): 
        try:
            results = DDGS().text(query, region='ru-ru', max_results=max_results, backend=backend)
            if results:
                return results
        except Exception:
            pass
    return []


def fetch_page(url):
    if not url.startswith('http'):  
        return None
    try:
        html = trafilatura.fetch_url(url)
        return trafilatura.extract(html) if html else None
    except Exception:
        return None


def web_search(query, n_pages=3):
    results = find_pages(query, max_results=n_pages * 2)  
    with ThreadPoolExecutor(max_workers=len(results) or 1) as pool:  
        texts = list(pool.map(fetch_page, [r['href'] for r in results]))
    pages = []
    for result, text in zip(results, texts):
        text = text or result.get('body')  
        if text:
            pages.append(f"Source: {result['title']} ({result['href']})\n{text[:MAX_PAGE_CHARS]}")
    return '\n\n'.join(pages[:n_pages]) or 'Nothing found.'


class CookingAgent:
    def __init__(self, dataset, db, chunk_texts, generate, max_steps=MAX_STEPS, max_new_tokens=512):
        self.dataset, self.db, self.chunk_texts = dataset, db, chunk_texts
        self.tokenizer, self.model = generate.tokenizer, generate.model
        self.max_steps, self.max_new_tokens = max_steps, max_new_tokens
        self.tools = {'search_recipes': self.search_recipes, 'web_search': web_search}

    def search_recipes(self, query, k=3):
        query_vector = embed_queries([query])[0]
        recipe_ids, _ = rerank_search(self.db, self.chunk_texts, query, query_vector, k=k, n=N_RERANK)
        return '\n\n'.join(f'Recipe {n}.\n{format_recipe(self.dataset[int(r)])[:MAX_RECIPE_CHARS]}'
                           for n, r in enumerate(recipe_ids, 1))

    @torch.inference_mode()
    def generate(self, messages, use_tools=True):
        inputs = self.tokenizer.apply_chat_template(
            messages, tools=TOOLS if use_tools else None, add_generation_prompt=True,
            return_tensors='pt', return_dict=True,
        ).to(self.model.device)
        output = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        text = self.tokenizer.decode(output[0, inputs['input_ids'].shape[1]:], skip_special_tokens=False)
        return text.replace('<|im_end|>', '').replace('<|endoftext|>', '').strip()

    def call_tool(self, raw_call):
        call = parse_json(raw_call)
        if not call:
            return None, 'Error not call'
        name, args = call.get('name'), call.get('arguments')
        if isinstance(args, str):  
            args = parse_json(args)
        if name not in self.tools:
            return None, f'Error name not in tools'
        if not isinstance(args, dict) or not isinstance(args.get('query'), str) or not args['query'].strip():
            return None, 'Error'
        try:
            return name, self.tools[name](args['query'])
        except Exception as e:
            return name, f'Error while running'

    def run(self, question):
        """Цикл агента: модель вызывает инструменты, пока не даст ответ без вызовов"""
        start = time.perf_counter()
        messages = [{'role': 'system', 'content': AGENT_SYSTEM}, {'role': 'user', 'content': question}]
        calls, results = [], []
        for _ in range(self.max_steps):
            text = self.generate(messages)
            raw_calls = TOOL_CALL_RE.findall(text)
            if not raw_calls:
                answer = text
                break
            messages.append({'role': 'assistant', 'content': text})
            for raw_call in raw_calls:
                name, result = self.call_tool(raw_call)
                calls.append(name)
                results.append(result)
                messages.append({'role': 'tool', 'content': result})
        else:  # лимит шагов исчерпан 
            messages.append({'role': 'user', 'content': FINAL_PROMPT})
            answer = TOOL_CALL_RE.sub('', self.generate(messages, use_tools=False)).strip()

        return {'question': question, 'answer': answer, 'tool_calls': calls,
                'context': '\n\n'.join(results), 'time': time.perf_counter() - start}


def is_refusal(answer):
    return 'информации недостаточно' in answer.lower()


def summarize(test_set, rag_answers, rag_scores, rag_time, traces, agent_scores):
    in_db = np.array([bool(item['recipe_ids']) for item in test_set])
    groups = {'есть в базе': in_db, 'нет в базе': ~in_db}
    systems = {
        'RAG (задание 7)': (rag_answers, rag_scores, np.full(len(test_set), rag_time)),
        'Агент': ([t['answer'] for t in traces], agent_scores, np.array([t['time'] for t in traces])),
    }
    quality = pd.DataFrame({
        (system, group): {
            'Обоснованность': np.nanmean(scores[mask, 0]),
            'Релевантность': np.nanmean(scores[mask, 1]),
            'Доля отказов': np.mean([is_refusal(a) for a, m in zip(answers, mask) if m]),
            'Время ответа, с': times[mask].mean(),
        }
        for system, (answers, scores, times) in systems.items() for group, mask in groups.items()
    }).T

    tools = pd.DataFrame({
        group: {
            'Вызывал search_recipes': np.mean([('search_recipes' in t['tool_calls']) for t, m in zip(traces, mask) if m]),
            'Вызывал web_search': np.mean([('web_search' in t['tool_calls']) for t, m in zip(traces, mask) if m]),
            'Выбрал нужный инструмент': np.mean([(expected in t['tool_calls'])
                                                 for t, m in zip(traces, mask) if m]),
            'Вызовов инструментов': np.mean([len(t['tool_calls']) for t, m in zip(traces, mask) if m]),
            'Некорректных вызовов': np.mean([t['tool_calls'].count(None) for t, m in zip(traces, mask) if m]),
        }
        for group, mask, expected in [('есть в базе', in_db, 'search_recipes'), ('нет в базе', ~in_db, 'web_search')]
    }).T
    return quality, tools


def main(data_path=DATA_PATH, test_set_path=TEST_SET_PATH):
    dataset = load_recipes(data_path)
    chunk_embeddings, chunk_recipe_ids = build_chunk_embeddings(dataset)
    db, _ = load_best_db(chunk_embeddings, chunk_recipe_ids)
    generate = get_generator()
    agent = CookingAgent(dataset, db, build_chunk_texts(dataset), generate)

    test_set = load_test_set(test_set_path)
    questions = [item['question'] for item in test_set]

    # базовый RAG 
    torch.manual_seed(0)
    start = time.perf_counter()
    rag_answers, rag_contexts = rag_answer(questions, db, dataset, generate)
    rag_time = (time.perf_counter() - start) / len(questions)
    rag_context_texts = ['\n\n'.join(format_recipe(dataset[int(r)]) for r in ids) for ids in rag_contexts]

    traces = [agent.run(q) for q in tqdm(questions)]
    with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
        json.dump([{k: v for k, v in t.items() if k != 'context'} for t in traces], f, ensure_ascii=False, indent=2)

    rag_scores = judge(generate, questions, rag_context_texts, rag_answers)
    agent_contexts = [t['context'][:MAX_CONTEXT_CHARS] or '(empty)' for t in traces]
    agent_scores = judge(generate, questions, agent_contexts, [t['answer'] for t in traces])
    quality, tools = summarize(test_set, rag_answers, rag_scores, rag_time, traces, agent_scores)
    print(quality.round(3).to_string(), '\n')
    print(tools.round(3).to_string(), '\n')

    for t in [traces[0], traces[-1], traces[-2]]:
        print(f"Question: {t['question']}\nTools: {t['tool_calls']}\nAnswer: {t['answer']}\n" + '=' * 100)
    return agent, traces, quality, tools


if __name__ == '__main__':
    main()
