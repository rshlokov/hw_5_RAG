import ast
import json
import re
from collections import defaultdict

import numpy as np

DATA_PATH = 'povarenok.csv'
N_RECIPES = 10000
MODEL_NAME = 'Qwen/Qwen3-4B-Instruct-2507'


def load_recipes(path=DATA_PATH, n=N_RECIPES):
    from datasets import load_dataset

    dataset = load_dataset('csv', data_files=[path], split='train')
    return dataset.select(range(n))


def load_generator(model_name=MODEL_NAME):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side='left')
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,  # T4 не поддерживает bf16
        device_map='auto',
    ).eval()

    @torch.inference_mode()
    def generate(prompts, system=None, max_new_tokens=512, batch_size=8, **gen_params):
        single = isinstance(prompts, str)
        if single:
            prompts = [prompts]

        texts = []
        for prompt in prompts:
            messages = [{'role': 'system', 'content': system}] if system else []
            messages.append({'role': 'user', 'content': prompt})
            texts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))

        answers = []
        for i in range(0, len(texts), batch_size):
            inputs = tokenizer(texts[i:i + batch_size], return_tensors='pt', padding=True).to(model.device)
            outputs = model.generate(**inputs, max_new_tokens=max_new_tokens, **{'do_sample': False, **gen_params})
            answers += tokenizer.batch_decode(outputs[:, inputs['input_ids'].shape[1]:], skip_special_tokens=True)
        return answers[0] if single else answers

    generate.tokenizer, generate.model = tokenizer, model  # нужны агенту (задание 10) для вызова инструментов
    return generate


def format_recipe(recipe):
    ingredients = ', '.join(ast.literal_eval(recipe['ingredients']))
    return f"Название: {recipe['name']}\nИнгредиенты: {ingredients}\nРецепт: {recipe['text']}"


def parse_json(text):
    """Достает первый JSON-объект из ответа модели"""
    match = re.search(r'\{.*\}', text, re.S)
    try:
        return json.loads(match.group())
    except (AttributeError, json.JSONDecodeError):
        return None


def build_name_to_ids(names):
    name_to_ids = defaultdict(list)
    for i, name in enumerate(names):
        name_to_ids[name.strip().lower()].append(i)
    return name_to_ids

FEW_SHOT = [
    (859, 'Сколько минут и при какой температуре выпекать закусочные маффины с сыром и кукурузой?',
     'При 180–200 градусах 25-30 минут.'),
    (7733, 'Сколько мариновать куриные крылья для шашлыка в маринаде из помидоров, болгарского перца и соевого соуса?',
     '2 часа в холодильнике, перемешав их за это время хотя бы один раз.'),
    (891, 'Как сделать, чтобы шоколад не осыпался с домашних творожных сырков?',
     'Смазать формы растопленным шоколадом в два слоя: после первого слоя убрать в морозилку на 2–3 минуты, '
     'затем нанести второй слой.'),
    (6541, 'Из какого мяса можно приготовить фарш «Муслин»?',
     'Из мякоти птицы, телятины, рыбы или дичи.'),
    (4386, 'Как сварить тыквенную кашу с манкой?',
     'Натереть тыкву на мелкой терке и сварить в кипящей воде до готовности, влить молоко и довести до кипения, '
     'добавить манку, соль и сахар и варить на маленьком огне до загустения. Подавать со сливочным маслом.'),
    (4327, 'Чем залить пирог с капустой на кефире перед выпеканием?',
     'Яйцом, смешанным с майонезом, а сверху посыпать зеленью.'),
    (6972, 'У меня есть свинина, чернослив и перец чили. Что можно приготовить?',
     'Острую свинину с черносливом: натереть надрезанное мясо смесью рубленого чернослива, перца чили, '
     'оливкового масла, соли и перца и запекать в пакете 40 минут при 200 градусах.'),
    (941, 'Сколько запекать запеканку из фарша индейки с грибами?',
     '40 минут в духовке при 200 градусах до румяной корочки.'),
    (2014, 'Из чего делают оранжевую «кожуру» для закуски «Сырные мандарины»?',
     'Из вареной моркови, натертой на мелкой терке.'),
    (8582, 'Какие пропорции теста для пиццы «Яркая»?',
     '1 стакан молока, 2 стакана муки, 25 г дрожжей, 4 ст. ложки растительного масла, соль и сахар по вкусу.'),
]

QG_SYSTEM = (
    'Ты помогаешь собрать тестовую выборку для кулинарного ассистента. '
    'По рецепту придумай один вопрос, который мог бы задать обычный человек, и короткий ответ на него строго по рецепту. '
    'Вопрос должен однозначно указывать на это блюдо: упоминай название или характерные ингредиенты, '
    'не задавай общих вопросов вроде «Как сделать тесто?». Человек не видел рецепт, поэтому не пиши «в рецепте» или «автор». '
    'Вопрос может быть про ингредиенты, количества, время, температуру или конкретный шаг приготовления. '
    'Верни только JSON вида {"question": "...", "answer": "..."}.'
)

UNANSWERABLE = [
    'В каком городе впервые приготовили бефстроганов и в честь кого он назван?',
    'Откуда произошло название десерта «Павлова»?',
    'Почему цезарь-салат называется именно так?',
    'В какой стране появились пельмени?',
    'Почему сыр рокфор покрыт голубой плесенью?',
    'В каком веке в Европе начали пить кофе?',
    'Откуда пришло блюдо шакшука?',
    'Почему торт «Наполеон» назвали в честь императора?',
    'Сколько белка содержится в 100 граммах куриной грудки?',
    'Чем отличается настоящий васаби от того, что подают в ресторанах?',
    'Почему хамон делают именно из иберийских свиней?',
    'Как появились чипсы?',
]


def build_few_shot_prompt(dataset):
    return '\n\n'.join(
        f'### Пример {k}\n{format_recipe(dataset[i])}\n'
        f'Результат: {json.dumps({"question": q, "answer": a}, ensure_ascii=False)}'
        for k, (i, q, a) in enumerate(FEW_SHOT, 1)
    )


def generate_questions(dataset, generate, n_samples=80, seed=42):
    names = dataset['name']
    lens = np.array([len(text.split()) for text in dataset['text']])
    name_to_ids = build_name_to_ids(names)
    few_shot_prompt = build_few_shot_prompt(dataset)

    # Корректировка по длине
    rng = np.random.default_rng(seed)
    few_shot_ids = {i for i, _, _ in FEW_SHOT}
    candidates = [
        i for i in range(len(dataset))
        if 30 <= lens[i] <= 500 and 'версия для печати' not in names[i] and i not in few_shot_ids
    ]
    sample_ids = rng.choice(candidates, size=n_samples, replace=False).tolist()

    prompts = [f'{few_shot_prompt}\n\n### Новый рецепт\n{format_recipe(dataset[i])}\nРезультат:' for i in sample_ids]
    outputs = generate(prompts, system=QG_SYSTEM, max_new_tokens=200, batch_size=4)

    generated = []
    for i, output in zip(sample_ids, outputs):
        qa = parse_json(output)
        if qa and str(qa.get('question', '')).strip().endswith('?') and qa.get('answer'):
            generated.append({
                'question': qa['question'].strip(),
                'answer': str(qa['answer']).strip(),
                'recipe_ids': name_to_ids[names[i].strip().lower()],
            })
    return generated


def build_test_set(generated, path='test_set.json'):
    test_set = generated + [{'question': q, 'answer': None, 'recipe_ids': []} for q in UNANSWERABLE]
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(test_set, f, ensure_ascii=False, indent=2)
    return test_set

SEPARATORS = ['\n\n', '\n', ' ', '']
CHUNK_SIZE = 500  
OVERLAP = CHUNK_SIZE // 2

def merge_parts(parts, sep, chunk_size, overlap):
    chunks, window, window_len = [], [], 0
    for part in parts:
        if window and window_len + len(sep) + len(part) > chunk_size:
            chunks.append(sep.join(window))
            while window and (window_len > overlap or window_len + len(sep) + len(part) > chunk_size):
                window_len -= len(window.pop(0)) + (len(sep) if window else 0)
        window_len += len(part) + (len(sep) if window else 0)
        window.append(part)
    if window:
        chunks.append(sep.join(window))
    return chunks


def split_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP, separators=SEPARATORS):
    text = text.strip()
    if len(text) <= chunk_size:
        return [text] if text else []

    sep, rest = separators[0], separators[1:]
    parts = [p.strip() for p in text.split(sep) if p.strip()] if sep else list(text)
    level_overlap = overlap if sep in (' ', '') else 0

    chunks, buffer = [], []
    for part in parts:
        if len(part) <= chunk_size:
            buffer.append(part)
        else: 
            chunks += merge_parts(buffer, sep, chunk_size, level_overlap)
            chunks += split_text(part, chunk_size, overlap, rest)
            buffer = []
    chunks += merge_parts(buffer, sep, chunk_size, level_overlap)
    return chunks


def split_recipes(texts):
    chunks, chunk_recipe_ids = [], []
    for recipe_id, text in enumerate(texts):
        for chunk in split_text(text):
            chunks.append(chunk)
            chunk_recipe_ids.append(recipe_id)
    return chunks, np.array(chunk_recipe_ids)

def main():
    dataset = load_recipes()

    generate = load_generator()
    generated = generate_questions(dataset, generate)
    for j, item in enumerate(generated):
        print(f"{j}. [{dataset[item['recipe_ids'][0]]['name']}] {item['question']}\n    - {item['answer']}")
    test_set = build_test_set(generated)


if __name__ == '__main__':
    main()
