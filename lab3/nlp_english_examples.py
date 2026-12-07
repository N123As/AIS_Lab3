"""Шість вихідних англійських прикладів курсу з явними компактними моделями."""
from pathlib import Path
import json,gc
import torch
import pandas as pd
from transformers import pipeline
from IPython.display import display

def run_examples(root):
    root=Path(root);torch.set_num_threads(2);answers={}
    classifier=pipeline('sentiment-analysis',model='lxyuan/distilbert-base-multilingual-cased-sentiments-student',device=-1)
    answers['sentiment']=classifier(["I've been waiting for a HuggingFace course my whole life.","I hate this so much!"])
    del classifier;gc.collect()
    classifier=pipeline('zero-shot-classification',model='MoritzLaurer/multilingual-MiniLMv2-L6-mnli-xnli',device=-1)
    answers['zero_shot']=classifier('This is a course about the Transformers library',candidate_labels=['education','politics','business'])
    del classifier;gc.collect()
    generator=pipeline('text-generation',model='HuggingFaceTB/SmolLM2-135M-Instruct',device=-1,dtype=torch.float16)
    torch.manual_seed(42)
    answers['generation']=generator('In this course, we will teach you how to',max_new_tokens=20,num_return_sequences=2,do_sample=True,temperature=.8,return_full_text=True)
    del generator;gc.collect()
    unmasker=pipeline('fill-mask',model='google-bert/bert-base-multilingual-cased',device=-1)
    answers['fill_mask']=unmasker('This course will teach you all about [MASK] models.',top_k=2)
    del unmasker;gc.collect()
    ner=pipeline('ner',model='Davlan/distilbert-base-multilingual-cased-ner-hrl',aggregation_strategy='simple',device=-1)
    answers['ner']=ner('My name is Sylvain and I work at Hugging Face in Brooklyn.')
    del ner;gc.collect()
    qa=pipeline('table-question-answering',model='google/tapas-base-finetuned-wtq',device=-1)
    table=pd.DataFrame({'Repository':['Transformers','Datasets','Tokenizers'],'Stars':['36542','4512','3934'],
                         'Contributors':['651','77','34'],'Programming language':['Python','Python','Rust, Python and NodeJS']})
    answers['table_qa']=qa(query='How many stars does the transformers repository have?',table=table)
    del qa;gc.collect()
    def cast(value):
        if hasattr(value,'item'):return value.item()
        if hasattr(value,'tolist'):return value.tolist()
        raise TypeError(type(value).__name__)
    (root/'english_pipeline_outputs.json').write_text(json.dumps(answers,ensure_ascii=False,indent=2,default=cast),encoding='utf-8')
    for task,result in answers.items():
        print(task);display(result)
    return answers
