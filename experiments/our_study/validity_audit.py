"""Non-executing syntax/input diagnostics; never run model-generated code."""
import ast
import json
import re
from pathlib import Path


def code_checks(text):
    fence = re.search(r'```(?:python|py)?\s*\n(.*?)(?:```|\Z)', text, flags=re.S | re.I)
    code = fence.group(1) if fence else text
    if code.startswith('python\n'):
        code = code[len('python\n'):]
    result = {'fence_present': fence is not None,
              'fence_closed': text.count('```') >= 2 if fence else None,
              'parseable': False, 'has_function': False, 'nontrivial_function_body': False}
    try:
        tree = ast.parse(code.strip())
        functions = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        result.update(parseable=True, has_function=bool(functions))
        def meaningful(n):
            if isinstance(n, ast.Pass):return False
            if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, (str, type(Ellipsis))):return False
            return True
        result['nontrivial_function_body'] = any(any(meaningful(n) for n in f.body) for f in functions)
    except (SyntaxError, ValueError, RecursionError) as exc:
        result['parse_error'] = str(exc)[:180]
    return result


def output_checks(row, length):
    text=row['text']
    d={'cap_reached': row['effective_token_length'] >= length,
       'excess_blank_lines': bool(re.search(r'\n(?:[ \t]*\n){4,}', text)),
       'clarification_phrase': any(s in text.casefold() for s in ['your message', 'let me clarify', 'message got', 'seems there', 'seems your']),
       'semantic_quality': 'not_scored'}
    if row.get('task')=='code':d['code']=code_checks(text)
    return d


def audit_saved_inputs(root, tokenizer=None):
    samples=[json.loads(l) for l in (root/'data/our_study/mini_multitask/samples.jsonl').read_text().splitlines()]
    baseline=[json.loads(l) for l in (root/'results/mini_multitask/outputs.jsonl').read_text().splitlines()]
    obs=[r for r in baseline if r['phase']=='observation']
    checks=[];source_cache={}
    for sample in samples:
        if sample['task'] not in ['summary','code']:continue
        rows=[r for r in obs if r['id']==sample['id']]
        assert len(rows)==2 and all(r['prompt']==sample['prompt'] for r in rows)
        d={'id':sample['id'],'task':sample['task'],'saved_prompt_equal':True,
           'same_prompt_token_ids_across_thresholds':rows[0]['prompt_token_ids']==rows[1]['prompt_token_ids']}
        if tokenizer:
            encoded=tokenizer.apply_chat_template([{'role':'user','content':sample['prompt']}],add_generation_prompt=True,tokenize=True)
            if hasattr(encoded,'keys'):encoded=encoded['input_ids']
            d['retokenized_equal']=all(encoded==r['prompt_token_ids'] for r in rows)
        if sample['task']=='summary':
            source=Path(sample['source_path'])
            if source.exists():
                if source not in source_cache:source_cache[source]=[json.loads(l) for l in source.read_text().splitlines() if l.strip()]
                original=source_cache[source][sample['source_index']]
                d['whole_source_article_equal']=sample['prompt']=='Summarize the following article in a short paragraph.\n\n'+original['dialogue'].strip()
                d['reference_summary_equal']=sample['reference']==original['summary']
        checks.append(d)
    return {'inputs':checks,'baseline_outputs':[dict(id=r['id'],task=r['task'],condition=r['condition'],**output_checks(r,128)) for r in obs if r['task'] in ['code','summary']],
            'scope':'Input equality and non-executing AST/format heuristics; not semantic correctness or code pass rate.'}
