"""Запуск: python sentiment_app.py (повторне навчання не потрібне)."""
from pathlib import Path
import json
import torch
import gradio as gr
from transformers import pipeline

ROOT=Path(__file__).resolve().parent
torch.set_num_threads(2)
selection=json.loads((ROOT/'sentiment_selection.json').read_text('utf-8'))
classifier=None

def analyze_review(text):
    global classifier
    if not text.strip():raise gr.Error('Введіть текст відгуку.')
    if len(text)>3000:raise gr.Error('Максимум 3000 символів.')
    if classifier is None:
        classifier=pipeline('sentiment-analysis',model=selection['model'],device=-1,dtype=torch.float16)
    scores={r['label'].lower():r['score'] for r in classifier(text,top_k=None,truncation=True)}
    if 'nlptown/' in selection['model']:
        positive=sum(v for k,v in scores.items() if k.startswith(('4','5')))
        negative=sum(v for k,v in scores.items() if k.startswith(('1','2')))
    else:positive,negative=scores['positive'],scores['negative']
    p=positive/max(positive+negative,1e-12)
    label='Позитивний' if p>=selection['threshold'] else 'Негативний'
    tip=('Подякуйте за конкретний позитивний досвід.' if label=='Позитивний' else
         'Уточніть проблему та запропонуйте наступний крок без неперевірених обіцянок.')
    return label,float(p),tip

def build_app():
    return gr.Interface(analyze_review,gr.Textbox(lines=5,label='Український відгук'),
        [gr.Textbox(label='Тональність'),gr.Number(label='Нормована оцінка позитивності'),gr.Textbox(label='Підказка для відповіді')],
        title='Майстерня відповідей на відгуки',
        description='Мала мультимовна модель. Може помилятися на сарказмі; оцінка не є каліброваною ймовірністю.',
        examples=[['Дякую за швидку допомогу!'],['Після оновлення зникли мої налаштування.']])

if __name__=='__main__':build_app().launch(server_name='127.0.0.1',share=False,inbrowser=True)
