"""LLM-as-a-judge и сверка с ручной разметкой"""
import numpy as np
import pandas as pd
import torch

from task4 import build_chunk_embeddings
from task5 import TEST_SET_PATH, load_best_db, load_test_set
from task7 import get_generator, rag_answer
from tasks_1_2 import DATA_PATH, format_recipe, load_recipes, parse_json

N_MANUAL = 20
CRITERIA = ['faithfulness', 'relevance']
RESULTS_PATH = 'judge_results.json'

JUDGE_SYSTEM = '''You are an LLM judge that rates the faithfulness and relevance of answers given by a culinary assistant model.

The culinary assistant model answers the user's question using the question itself and additional context.

Your tasks:
1. Based on the context and the user's question, give a binary faithfulness score:
   1 - the model's answer is consistent with the context. The model does not invent facts, and the answer is grounded in the context.
   0 - the model's answer is NOT consistent with the context.

2. Based on the user's question, give a binary relevance score:
   1 - the answer is useful and directly addresses the user's question.
   0 - the answer is not useful.

Respond in JSON format only, with no additional text:
{"faithfulness": <0 or 1>, "relevance": <0 or 1>}'''

JUDGE_INPUT = 'Question: {question}\n\nContext:\n{context}\n\nAnswer: {answer}'


def judge(generate, questions, contexts, answers, system=JUDGE_SYSTEM):
    prompts = [JUDGE_INPUT.format(question=q, context=c, answer=a) for q, c, a in zip(questions, contexts, answers)]
    verdicts = [parse_json(v) or {} for v in generate(prompts, system=system, max_new_tokens=32, batch_size=4)]
    return np.array([[v.get(c, np.nan) for c in CRITERIA] for v in verdicts], dtype=float)


def main(data_path=DATA_PATH, test_set_path=TEST_SET_PATH, questions=[], answers=[], recipe_ids=[], labels=[]):
    dataset = load_recipes(data_path)
    generate = get_generator()

    contexts = ['\n\n'.join(format_recipe(dataset[int(r)]) for r in ids) for ids in recipe_ids]
    labels = np.array(labels)
    scores = judge(generate, questions, contexts, answers)
    r = f = 0

    for i, question in enumerate(questions):
        my_f = labels[i][0]
        my_r = labels[i][1]
        judge_f = scores[i][0]
        judge_r = scores[i][1]

        if judge_r != my_r:
            print(f'question {i}: {question}')
            print(f'my r {my_r}, judge {judge_r}')
            r += 1
        if judge_f != my_f:
            print(f'question {i}: {question}')
            print(f'my f {my_f}, judge {judge_f}')
            f += 1

    print (f/len(questions), r/len(questions))
    return 

    

        




if __name__ == '__main__':
    main()
