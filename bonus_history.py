import json


from task4 import build_chunk_embeddings, embed_queries
from task5 import K, load_best_db
from task6 import retrieval_metrics
from task7 import GEN_PARAMS, build_prompt, get_generator
from tasks_1_2 import DATA_PATH, build_name_to_ids, load_recipes

RESULTS_PATH = 'history_rewrites.json'
MAX_ANSWER_CHARS = 300  

REWRITE_SYSTEM = (
    'You rewrite the last question of a user in a dialogue with a culinary assistant '
    'into a standalone search query for a recipe database.\n'
    'If the last question cannot be understood without the history (pronouns like "его", "их", "она" '
    'or omitted words, e.g. "А сколько их жарить?", "А можно без яиц?"), add the missing dish name '
    'and details from the history.\n'
    'If the last question is clear on its own or the user changes the topic, return it unchanged '
    'and do not add anything from the history.\n'
    'Do not answer the question. Write in Russian. Return only the rewritten question.\n\n'
    'Examples:\n'
    'History:\nUser: Как приготовить салат цезарь с курицей?\n'
    'Last question: А какую заправку сделать?\n'
    'Rewritten: Какую заправку сделать для салата цезарь с курицей?\n\n'
    'History:\nUser: Как сварить борщ?\n'
    'Last question: А теперь посоветуй десерт с яблоками\n'
    'Rewritten: Посоветуй десерт с яблоками'
)
REWRITE_INPUT = 'History:\n{history}\nLast question: {question}\nRewritten:'

DIALOGS = [
    (['Хочу приготовить куриные голени как-нибудь необычно', 'Как сделать куриные ножки в кока-коле?',
      'А сколько их держать в духовке?'],
     'Сколько держать в духовке куриные ножки в кока-коле?', 5991),
    (['Что такое олибах?', 'Как приготовить осетинский пирог олибах с картофелем и сыром?',
      'А сколько должно отдыхать тесто?'],
     'Сколько должно отдыхать тесто для осетинского пирога олибах?', 950),
    (['Как приготовить пиццу на баклажанах вместо теста?', 'А при какой температуре ее запекать?'],
     'При какой температуре запекать пиццу на баклажанах?', 3943),
    (['Хочу сырники без жарки', 'Как запечь сырники в духовке с абрикосовым конфитюром?',
      'А чем их обвалять вместо муки?'],
     'Чем обвалять запеченные сырники с абрикосовым конфитюром вместо муки?', 9028),
    (['Как сделать слойку с яблоками из готового слоеного теста?', 'А какие сухофрукты туда можно добавить?'],
     'Какие сухофрукты добавить в слойку с яблоками из слоеного теста?', 968),
    (['У меня есть вафельница, что испечь?', 'Как сделать вафли на кефире?',
      'А зачем в тесто манка и сколько ему стоять?'],
     'Зачем в тесто для вафель на кефире добавляют манку и сколько оно должно стоять?', 3657),
    (['Что такое рийет?', 'Как приготовить рийет из свинины с черносливом?', 'А можно без мультиварки?'],
     'Можно ли приготовить рийет из свинины с черносливом без мультиварки?', 1013),
    (['Хочу испечь пирог в мультиварке', 'Как сделать медово-кукурузный пирог?',
      'На какой программе и сколько его печь?'],
     'На какой программе и сколько печь медово-кукурузный пирог в мультиварке?', 9455),
    (['Как запечь окорок со сливовым соусом?', 'А сколько его держать в фольге?'],
     'Сколько держать в фольге окорок, запеченный со сливовым соусом?', 9593),
    (['Как закрыть помидоры на зиму в томатном соке?', 'А что положить на дно банок?'],
     'Что положить на дно банок для консервированных помидоров в томатном соке?', 3622),
    (['Купила замороженную иваси', 'Как засолить сельдь иваси пряного посола?', 'А сколько дней она солится?'],
     'Сколько дней солится сельдь иваси пряного посола?', 763),
    (['Как засолить форель дома?', 'А какие специи для этого нужны?'],
     'Какие специи нужны для засолки форели?', 2181),
    (['Как приготовить кролика в духовке?', 'А в чем его мариновать и сколько?'],
     'В чем и сколько мариновать кролика для запекания в духовке?', 2363),
    (['Хочу необычные пельмени', 'Как сделать пельмени с тыквенным тестом и кисло-сладким соусом?',
      'А из чего этот соус?'],
     'Из чего сделать кисло-сладкий соус для пельменей с тыквенным тестом?', 9353),
    (['Как приготовить свиные отбивные в апельсинах?', 'А сколько их мариновать?'],
     'Сколько мариновать свиные отбивные в апельсинах?', 5054),
    (['Как приготовить салат «Ташкент» с мясом и редькой?', 'А чем его заправить?'],
     'Чем заправить салат «Ташкент» с мясом и редькой?', 9358),
    (['Хочу испечь овсяное печенье с орехами и шоколадом', 'А сколько его выпекать?'],
     'Сколько выпекать овсяное печенье с орехами и шоколадом?', 3078),
    (['Как испечь хлеб в хлебопечке без дрожжей?', 'А какую программу выбрать?'],
     'Какую программу хлебопечки выбрать для бездрожжевого хлеба?', 8711),
    (['Как сделать пирожки с яблоками на сковороде?', 'А на чем замешивать тесто?'],
     'На чем замешивать тесто для пирожков с яблоками на сковороде?', 976),
    (['Как сделать куриные котлеты с салом?', 'А что добавить в фарш, чтобы они были сочными?'],
     'Что добавить в фарш для куриных котлет с салом, чтобы они были сочными?', 8133),
    (['Хочу кесадилью с курицей', 'А можно сделать ее в лаваше?', 'Какие овощи положить в начинку?'],
     'Какие овощи положить в начинку для кесадильи с курицей в лаваше?', 5146),
    (['Как приготовить лепешки с цукини и кориандром?', 'А какие еще специи туда идут?'],
     'Какие специи добавляют в лепешки с цукини и кориандром?', 7424),
    (['Как запечь свинину с ягодами?', 'С клюквой и крыжовником', 'Сколько ее запекать?'],
     'Сколько запекать свинину с клюквой и крыжовником?', 4070),
    (['Как сделать куриное филе с начинкой из крабовых палочек?', 'А как его панировать?'],
     'Как панировать куриное филе с начинкой из крабовых палочек?', 9411),
    (['Что такое курд?', 'Можно сделать его из красной смородины?', 'Сколько варить ягоды?'],
     'Сколько варить ягоды для курда из красной смородины?', 2028),
    (['Хочу постное блюдо из капусты', 'Как потушить капусту с соевым соусом?', 'А что еще добавить кроме капусты?'],
     'Что добавить в тушеную капусту с соевым соусом кроме капусты?', 8779),
    (['Как запечь семгу в сливочном соусе в виде розы?', 'При какой температуре и сколько?'],
     'При какой температуре и сколько запекать розу из семги в сливочном соусе?', 6468),
]

CONTROL_DIALOGS = [
    (['Как приготовить куриные ножки в кока-коле?', 'А теперь посоветуй десерт из груши'],
     'Посоветуй десерт из груши', 2471),
    (['Как засолить форель?', 'Как сделать закусочные сырные треугольники?'],
     'Как сделать закусочные сырные треугольники?', 1542),
    (['Как сделать пиццу на баклажанах?', 'Как запечь помидоры с сырной начинкой?'],
     'Как запечь помидоры с сырной начинкой?', 4919),
    (['Как приготовить кролика в духовке?', 'Спасибо! А как испечь медово-кукурузный пирог в мультиварке?'],
     'Как испечь медово-кукурузный пирог в мультиварке?', 9455),
    (['Как сделать вафли на кефире?', 'Сколько дней солится сельдь иваси пряного посола?'],
     'Сколько дней солится сельдь иваси пряного посола?', 763),
    (['Как приготовить салат «Ташкент»?', 'Хочу что-нибудь сладкое на завтрак: как запечь сырники с конфитюром?'],
     'Как запечь сырники с конфитюром на завтрак?', 9028),
    (['Как сделать курд из красной смородины?', 'А теперь подскажи, как приготовить отбивные в апельсинах'],
     'Как приготовить отбивные в апельсинах?', 5054),
    (['Как приготовить рийет из свинины?', 'Как сделать слойку с яблоками?'],
     'Как сделать слойку с яблоками?', 968),
]

def format_history(history):
    lines = []
    for role, text in history:
        if role == 'user':
            lines.append(f'User: {text}')
        else:
            lines.append(f'Assistant: {text[:MAX_ANSWER_CHARS]}')
    return '\n'.join(lines)


def clean(text):
    text = text.strip().split('\n')[0].removeprefix('Rewritten:').strip()
    return text.strip('"«»').strip()


def rewrite_queries(generate, histories, questions):
    prompts = [REWRITE_INPUT.format(history=format_history(h) or '(empty)', question=q)
               for h, q in zip(histories, questions)]
    outputs = generate(prompts, system=REWRITE_SYSTEM, max_new_tokens=64, batch_size=8)
    return [clean(out) or q for out, q in zip(outputs, questions)]


class ChatRAG:

    def __init__(self, db, dataset, generate, k=3):
        self.db, self.dataset, self.generate, self.k = db, dataset, generate, k
        self.history = []

    def ask(self, question):
        query = rewrite_queries(self.generate, [self.history], [question])[0] if self.history else question
        recipe_ids, _ = self.db.search(embed_queries([query])[0], k=self.k)
        answer = self.generate(build_prompt(self.dataset, query, recipe_ids), max_new_tokens=512, **GEN_PARAMS)
        self.history += [('user', question), ('assistant', answer)]
        return answer, query


def to_items(dialogs, name_to_ids, names):
    return [{'history': [('user', t) for t in turns[:-1]], 'question': turns[-1], 'reference': reference,
             'recipe_ids': name_to_ids[names[recipe_id].strip().lower()]}
            for turns, reference, recipe_id in dialogs]


METRICS = [f'Recall@{K}', 'MRR']


def search_metrics(db, queries, items):
    results = [db.search(v, k=K)[0] for v in embed_queries(queries)]
    metrics = retrieval_metrics(results, items)
    return {m: metrics[m] for m in METRICS}


def evaluate(db, generate, items):
    rewrites = rewrite_queries(generate, [it['history'] for it in items], [it['question'] for it in items])
    lower = search_metrics(db, [it['question'] for it in items], items)
    model = search_metrics(db, rewrites, items)
    upper = search_metrics(db, [it['reference'] for it in items], items)
    gap = {m: (model[m] - lower[m]) / (upper[m] - lower[m]) if upper[m] != lower[m] else float('nan')
           for m in METRICS}
    results = {'Последний вопрос': lower, 'Переформулировка модели': model, 'Эталон': upper, 'Закрыто разрыва': gap}
    return results, rewrites


def main(data_path=DATA_PATH):
    dataset = load_recipes(data_path)
    names = list(dataset['name'])
    name_to_ids = build_name_to_ids(names)
    chunk_embeddings, chunk_recipe_ids = build_chunk_embeddings(dataset)
    db, _ = load_best_db(chunk_embeddings, chunk_recipe_ids)
    generate = get_generator()

    items = to_items(DIALOGS, name_to_ids, names)
    control = to_items(CONTROL_DIALOGS, name_to_ids, names)

    results, rewrites = evaluate(db, generate, items)
    for option, metrics in results.items():
        print(f'{option:<25}' + '  '.join(f'{m} = {v:.3f}' for m, v in metrics.items()))

    control_rewrites = rewrite_queries(generate, [it['history'] for it in control], [it['question'] for it in control])
    print('Контрольные диалоги')
    for it, r in zip(control, control_rewrites):
        history = ' | '.join(text for _, text in it['history'])
        print(f"История: {history}\nВопрос: {it['question']}\nПереформулировка: {r}\n")

    with open(RESULTS_PATH, 'w', encoding='utf-8') as fp:
        json.dump([{**it, 'rewrite': r} for it, r in zip(items, rewrites)] +
                  [{**it, 'rewrite': r, 'control': True} for it, r in zip(control, control_rewrites)],
                  fp, ensure_ascii=False, indent=2)

    return results, rewrites, control_rewrites


if __name__ == '__main__':
    main()
