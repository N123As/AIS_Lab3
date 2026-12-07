"""Лабораторна 3, секції 4–6. Запуск: python nlp_playground.py."""
from pathlib import Path
import os
import gc
import json
import time
import numpy as np
import pandas as pd
import torch
from transformers import pipeline
from IPython.display import display

ROOT = Path(globals().get('LAB_ROOT', Path(__file__).resolve().parent))
torch.set_num_threads(2)
outputs = {}

def dispose(model):
    del model
    gc.collect()

def save_outputs():
    (ROOT / 'pipeline_outputs.json').write_text(json.dumps(outputs, ensure_ascii=False, indent=2,
        default=lambda value: value.item() if isinstance(value, np.generic) else value.tolist()), encoding='utf-8')

# Власні приклади зафіксовані до інференсу. 10 calibration + 10 test.
sentences = [
    ('Дякую за чудову підтримку, усе працює відмінно!', 1),
    ('Програма постійно зависає, я дуже розчарований.', 0),
    ('Це найкращий курс, який я проходив.', 1),
    ('Замовлення загубили, а гроші не повернули.', 0),
    ('Зручний інтерфейс і швидкі відповіді, рекомендую.', 1),
    ('Жахливий звук, слухати неможливо.', 0),
    ('Викладач пояснює зрозуміло й цікаво.', 1),
    ('Не купуйте це, якість дуже погана.', 0),
    ('Приємно здивований якістю та швидкістю.', 1),
    ('Після оновлення все зламалося, це жах.', 0),
    ('Мені дуже сподобався цей фільм, переглянув би ще.', 1),
    ('Нудна книга, шкодую витраченого часу.', 0),
    ('Майстер чудово відремонтував ноутбук.', 1),
    ('Сервіс огидний, більше сюди не повернуся.', 0),
    ('Доставка була швидкою, товар перевершив очікування.', 1),
    ('Зіпсований товар і грубий продавець.', 0),
    ('Навіть після складного дня ця музика підняла мені настрій.', 1),
    ('Обіцяли зручність, а я отримав самі проблеми.', 0),
    ('Спочатку сумнівався, але результат виявився чудовим.', 1),
    ('Дякую за ще одну помилку замість робочого рішення.', 0),
]
sentiment_data = pd.DataFrame(sentences, columns=['text', 'label'])
sentiment_data['split'] = ['calibration'] * 10 + ['test'] * 10
sentiment_data.to_csv(ROOT / 'sentiment_examples.csv', index=False)

import evaluate
accuracy_metric = evaluate.load('accuracy')
f1_metric = evaluate.load('f1')
def classification_metrics(y, p):
    return {'accuracy': accuracy_metric.compute(predictions=list(p), references=list(y))['accuracy'],
            'F1': f1_metric.compute(predictions=list(p), references=list(y), average='macro')['f1']}

def positive_probability(scores, model_id):
    mapping = {r['label'].lower(): r['score'] for r in scores}
    if 'nlptown/' in model_id:
        positive = sum(value for label, value in mapping.items() if label.startswith(('4', '5')))
        negative = sum(value for label, value in mapping.items() if label.startswith(('1', '2')))
    else:
        positive, negative = mapping['positive'], mapping['negative']
    return positive / max(positive + negative, 1e-12)

model_ids = ['lxyuan/distilbert-base-multilingual-cased-sentiments-student',
             'nlptown/bert-base-multilingual-uncased-sentiment']
score_arrays = {}
comparison = []
for model_id in model_ids:
    print('Sentiment:', model_id, flush=True)
    classifier = pipeline('sentiment-analysis', model=model_id, device=-1)
    _ = classifier(sentiment_data.text.iloc[0], top_k=None)
    start = time.perf_counter()
    score_lists = classifier(sentiment_data.text.tolist(), top_k=None, batch_size=2, truncation=True)
    elapsed = time.perf_counter() - start
    probabilities = np.array([positive_probability(scores, model_id) for scores in score_lists])
    score_arrays[model_id] = probabilities
    record = {'kind': 'sentiment', 'model': model_id, 'threshold': .5,
              'parameters': sum(p.numel() for p in classifier.model.parameters()), 'inference_seconds': elapsed,
              **classification_metrics(sentiment_data.label.iloc[10:], (probabilities[10:] >= .5).astype(int)),
              'calibration_accuracy': classification_metrics(sentiment_data.label.iloc[:10], (probabilities[:10] >= .5).astype(int))['accuracy']}
    comparison.append(record)
    outputs[model_id] = [{'text': text, 'positive_probability': float(probability), 'prediction': int(probability >= .5), 'reference': int(label)}
                         for (text, label), probability in zip(sentences, probabilities)]
    del classifier
    gc.collect()
    save_outputs()

best_model = sorted(comparison, key=lambda row: (-row['calibration_accuracy'], row['parameters']))[0]['model']
threshold_rows = []
for threshold in [.5, .35, .65, .8]:
    probabilities = score_arrays[best_model]
    row = {'kind': 'threshold', 'model': best_model, 'threshold': threshold,
           **classification_metrics(sentiment_data.label.iloc[10:], (probabilities[10:] >= threshold).astype(int)),
           'calibration_accuracy': classification_metrics(sentiment_data.label.iloc[:10], (probabilities[:10] >= threshold).astype(int))['accuracy']}
    threshold_rows.append(row)
best_threshold = sorted(threshold_rows, key=lambda row: (-row['calibration_accuracy'], abs(row['threshold'] - .5)))[0]['threshold']
nlp_results = pd.DataFrame(comparison + threshold_rows)
nlp_results.to_csv(ROOT / 'nlp_results.csv', index=False)
gpt = pd.read_csv(ROOT / 'results.csv')
gpt = gpt.loc[gpt.kind == 'mini-GPT']
pd.concat([gpt, nlp_results], ignore_index=True).to_csv(ROOT / 'results.csv', index=False)
display(nlp_results)

print('Zero-shot classification', flush=True)
classifier = pipeline('zero-shot-classification', model='MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli', device=-1)
outputs['zero_shot'] = classifier('Студент тренує нейронну мережу для розпізнавання тексту.',
    candidate_labels=['освіта й технології', 'спорт', 'кулінарія'], hypothesis_template='Цей текст про {}.')
display(outputs['zero_shot']); del classifier; gc.collect(); save_outputs()

print('Fill-mask', flush=True)
unmasker = pipeline('fill-mask', model='google-bert/bert-base-multilingual-cased', device=-1)
outputs['fill_mask'] = unmasker('Київ — столиця [MASK].', top_k=5)
display(outputs['fill_mask']); del unmasker; gc.collect(); save_outputs()

print('NER', flush=True)
ner = pipeline('ner', model='Davlan/distilbert-base-multilingual-cased-ner-hrl', aggregation_strategy='simple', device=-1)
outputs['ner'] = ner('Нікіта живе у Києві та навчається в Житомирській політехніці.')
for item in outputs['ner']:
    item['score'] = float(item['score'])
display(outputs['ner']); del ner; gc.collect(); save_outputs()

print('Table question answering', flush=True)
question_answerer = pipeline('table-question-answering', model='google/tapas-base-finetuned-wtq', device=-1)
table = pd.DataFrame({'Курс': ['Python', 'Java', 'SQL'], 'Студентів': ['24', '18', '12'], 'Викладач': ['Олена', 'Богдан', 'Марія']})
outputs['table_qa_uk'] = question_answerer(table=table, query='Скільки студентів вивчають Python?')
outputs['table_qa_control_en'] = question_answerer(table=pd.DataFrame({'Course': ['Python', 'Java', 'SQL'], 'Students': ['24', '18', '12']}), query='How many students study Python?')
display(outputs['table_qa_uk']); display(outputs['table_qa_control_en'])
# TAPAS англомовний: український приклад є реальною перевіркою обмеження, а не гарантією підтримки мови.
del question_answerer; gc.collect(); save_outputs()

print('Text generation', flush=True)
GENERATION_MODEL = 'HuggingFaceTB/SmolLM2-135M-Instruct'
generator = pipeline('text-generation', model=GENERATION_MODEL, device=-1, dtype=torch.float16)
prompt = generator.tokenizer.apply_chat_template([{'role': 'user', 'content': 'Продовж одним реченням: Якось студент створив програму, яка'}],
    tokenize=False, add_generation_prompt=True)
outputs['generation'] = []
for temperature in [.2, 1.4]:
    torch.manual_seed(42)
    start = time.perf_counter()
    result = generator(prompt, max_new_tokens=48, do_sample=True, temperature=temperature,
                       top_p=.9, return_full_text=False)
    outputs['generation'].append({'model': GENERATION_MODEL, 'temperature': temperature, 'top_p': .9, 'output': result,
                                  'seconds': time.perf_counter() - start})
display(outputs['generation']); del generator; gc.collect(); save_outputs()

selection = {'model': best_model, 'threshold': best_threshold,
             'selection': 'calibration accuracy; tie: smaller model and threshold nearer .5',
             'limits': 'Мала ручна вибірка; ймовірності не калібровані; сарказм і змішані емоції складні.'}
(ROOT / 'sentiment_selection.json').write_text(json.dumps(selection, ensure_ascii=False, indent=2), encoding='utf-8')

import gradio as gr
_ui_classifier = None
def analyze_review(text):
    global _ui_classifier
    if not text.strip():raise gr.Error('Введіть текст відгуку.')
    if len(text) > 3000:raise gr.Error('Обмежте відгук 3000 символами.')
    if _ui_classifier is None:
        _ui_classifier = pipeline('sentiment-analysis', model=best_model, device=-1, dtype=torch.float16)
    probabilities = _ui_classifier(text, top_k=None, truncation=True)
    probability = positive_probability(probabilities, best_model)
    sentiment = 'Позитивний' if probability >= best_threshold else 'Негативний'
    recommendation = 'Подякуйте за конкретний позитивний досвід.' if sentiment == 'Позитивний' else 'Уточніть проблему, запропонуйте конкретний наступний крок; не обіцяйте неперевіреного.'
    return sentiment, float(probability), recommendation

demo = gr.Interface(analyze_review, gr.Textbox(lines=5, label='Український відгук'),
    [gr.Textbox(label='Тональність'), gr.Number(label='Нормована оцінка позитивності'), gr.Textbox(label='Підказка для відповіді')],
    title='Майстерня відповідей на відгуки',
    description='Оцініть тональність і отримайте напрям відповіді. Мала модель може помилятися на сарказмі. Оцінка не є каліброваною ймовірністю.',
    examples=[['Дякую за швидку допомогу!'], ['Після оновлення зникли всі мої налаштування.']])
print('Gradio побудовано. Інференс інтерфейсу перевіряється окремим процесом після звільнення великих моделей.', flush=True)
if os.environ.get('LAB3_LAUNCH_APP', '0') == '1':
    demo.launch(share=False, server_name='127.0.0.1', prevent_thread_lock=True)
_ui_classifier = None;gc.collect()
print('Завершено всі 6 NLP-задач, порівняння та Gradio.', flush=True)
