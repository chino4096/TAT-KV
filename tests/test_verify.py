"""Damages copies of the records, one place at a time, and checks that receipts/verify.py reports every damage.

    python tests/test_verify.py
"""
import copy
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAG, REREAD, ADDED = 'runs/1048576-rag.json', 'runs/1048576-reread.json', 'runs/1048576-reread-chat.json'
HALF, WHOLE = 'runs/524288-answers.json', 'runs/1048576-answers.json'


def first(j: dict, **want) -> dict:
    return next(r for r in j['answers'] if all(r.get(k) == v for k, v in want.items()))


def drop(**want):
    return lambda j: j['answers'].remove(first(j, **want))


def double(**want):
    return lambda j: j['answers'].append(copy.deepcopy(first(j, **want)))


def change(new: dict, **want):
    return lambda j: first(j, **want).update(new)


def forget(key: str, **want):
    return lambda j: first(j, **want).pop(key)


def question(new: dict):
    return lambda j: next(q for q in j['questions'] if q['set'] == 'second_half').update(new)


CASES = [
    ('a question is missing', 'questions.json', lambda j: j['questions'].pop(0)),
    ('a question is listed twice', 'questions.json', lambda j: j['questions'].append(copy.deepcopy(j['questions'][0]))),
    ('a question belongs to another set', 'questions.json', question({'set': 'selected'})),
    ('a question belongs to an unknown set', 'questions.json', question({'set': 'other'})),
    ('the text of a question is missing', 'questions.json', question({'question': ''})),
    ('a negative page', 'questions.json', question({'pages': [-1]})),
    ('a page behind the end', 'questions.json', question({'pages': [16384]})),
    ('another expected answer', 'questions.json', question({'expected': 'XYZ'})),
    ('no expected answer', 'questions.json', question({'expected': ''})),
    ('a meeting has no issueID', 'questions.json', question({'meeting': 'October 2026'})),
    ('an answer is missing', WHOLE, drop(form='examples')),
    ('an answer without fetching is missing', WHOLE, drop(form='nothing')),
    ('a wrong answer is left out', WHOLE, drop(form='examples', right=False)),
    ('an answer is listed twice', WHOLE, double(form='examples')),
    ('a wrong answer is recorded as right', WHOLE, change({'right': True}, form='examples', right=False)),
    ('a right answer is recorded as wrong', WHOLE, change({'right': False}, form='examples', right=True)),
    ('the text of an answer was changed', WHOLE, change({'text': 'XYZ'}, form='examples', right=True)),
    ('the text of a wrong answer was emptied', WHOLE, change({'text': ''}, form='examples', right=False)),
    ('the text of a wrong answer was cut', WHOLE, change({'text': '\n'}, form='nothing', right=False, n_generated=9)),
    ('the text of an answer is missing', WHOLE, forget('text', form='examples', right=True)),
    ('the result is not true or false', WHOLE, change({'right': 1}, form='examples', right=True)),
    ('an answer to an unknown question', WHOLE, change({'question': 'Z99_99'}, form='chat')),
    ('an unknown prompt', WHOLE, change({'form': 'other'}, form='chat')),
    ('it is not known whether the pages were loaded', WHOLE, forget('answer_pages_fetched', form='examples')),
    ('an answer at 524,288 tokens is missing', HALF, drop(form='examples')),
    ('the text at 524,288 tokens is missing', HALF, forget('text', form='fewer_places')),
    ('a teacher-forced result is missing', HALF, forget('all_tokens_first', form='strict')),
    ('one of the 53 questions is missing', 'runs/258048-strict.json', drop()),
    ('one of the 53 questions is listed twice', 'runs/524288-strict-no-squeeze.json', double()),
    ('one of the 53 results is empty', 'runs/126976-strict-nothing-fetched.json', change({'all_tokens_first': None})),
    ('one of the 53 results was changed', 'runs/1048576-strict.json', change({'all_tokens_first': True}, all_tokens_first=False)),
    ('two of the 53 results were swapped', 'runs/1048576-strict.json', lambda j: (first(j, all_tokens_first=True).update(all_tokens_first=None),
                                                                                first(j, all_tokens_first=False).update(all_tokens_first=True),
                                                                                first(j, all_tokens_first=None).update(all_tokens_first=False))),
    ('a label is missing', 'rescoring.json', drop(tokens=524288)),
    ('a label is listed twice', 'rescoring.json', double(tokens=1048576)),
    ('an unknown label', 'rescoring.json', change({'chat': 'good'}, tokens=1048576)),
    ('a label was changed', 'rescoring.json', change({'examples': 'correct'}, examples='wrong')),
    ('a RAG answer is missing', RAG, drop(form='rag_8')),
    ('a RAG answer is listed twice', RAG, double(form='rag_3')),
    ('a wrong RAG answer is recorded as right', RAG, change({'right': True}, form='rag_8', right=False)),
    ('the text of a RAG answer was emptied', RAG, change({'text': ''}, form='rag_8', right=False)),
    ('an unknown RAG prompt', RAG, change({'form': 'rag_9'}, form='rag_8')),
    ('a RAG answer does not say how it ended', RAG, forget('stop_type', form='rag_8')),
    ('a RAG answer ended in an unknown way', RAG, change({'stop_type': 'other'}, form='rag_3')),
    ('a short RAG answer is said to have reached the limit', RAG, change({'stop_type': 'limit'}, form='rag_8', stop_type='eos')),
    ('a long RAG answer has one token', RAG, change({'n_generated': 1}, form='rag_8', right=True)),
    ('an answer of the experiment does not say how it ended', REREAD, forget('stop_reason', form='kv_and_text_3')),
    ('an answer of the experiment has no length', REREAD, forget('n_generated', form='kv_and_text_3')),
    ('another time of RAG', RAG, change({'prompt_ms': 90000.0}, form='rag_8')),
    ('another peak of VRAM with RAG', RAG, lambda j: j['runs'][1].update(local_vram_peak_gib=9.0)),
    ('an answer of the experiment is missing', REREAD, drop(form='text_3_only')),
    ('a result of the experiment was changed', REREAD, change({'right': True}, form='kv_and_text_3', right=False)),
    ('an answer of the second experiment is missing', ADDED, drop(form='kv_and_text_8_chat')),
    ('an answer of the second experiment is listed twice', ADDED, double(form='kv_and_text_8_chat')),
    ('a wrong answer of the second experiment is recorded as right', ADDED, change({'right': True}, form='kv_and_text_8_chat', right=False)),
    ('the text of an answer of the second experiment was changed', ADDED, change({'text': 'unknown\n'}, form='kv_and_text_8_chat', right=True)),
    ('another time of the second experiment', ADDED, change({'first_word_seconds': 90.0}, form='kv_and_text_8_chat')),
    ('another throughput', 'runs/1048576-read.json', lambda j: j['engine_report'].update(words_per_second=900.0)),
    ('another length', 'runs/258048-read.json', lambda j: j['engine_report']['args'].update(prefix=262144)),
    ('another peak of VRAM', 'runs/1048576-open.json', lambda j: j['measured_by_launcher'].update(local_vram_peak_gib=9.5)),
    ('another session was opened', 'runs/1048576-open.json', lambda j: j['engine_report'].update(shelf_sha256='0' * 64)),
    ('another session was opened in a second run', 'runs/1048576-open-oracle.json', lambda j: j['engine_report'].update(shelf_sha256='0' * 64)),
    ('answers from a run without an engine report', 'runs/524288-strict.json', lambda j: j['source'][0].update(sha256='0' * 64)),
    ('another size of the KV cache in VRAM', 'runs/258048-read.json', lambda j: j['engine_report'].update(kv_bytes=2 ** 30)),
    ('another peak of the whole card', 'runs/126976-read.json', lambda j: j['measured_by_launcher'].update(adapter_dedicated_vram_peak_gib=11.0)),
    ('no SHA-256 for the pages', ('runs/1048576-read.json', 'runs/1048576-open.json'), lambda j: j['engine_report'].update(shelf_sha256=None)),
    ('the baseline had fewer pages in VRAM', 'runs/126976-full-kv.json', lambda j: j['engine_report']['args'].update(pool_pages=512)),
    ('a number in README.md was changed', None, ('159/198', '169/198')),
    ('a number in the notes of README.md was changed', None, ('peaked at 11.6 GiB', 'peaked at 11.0 GiB')),
    ('a number of the comparison with RAG was changed', None, ('got 181 of 198', 'got 151 of 198')),
    ('a number of the second experiment was changed', None, ('gave 180 of 198', 'gave 190 of 198')),
    ('the same number in the limitations was changed', None, ('saved session, it got 180', 'saved session, it got 190')),
    ('a marker in README.md is missing', None, ('<!-- details:end -->', '')),
]


def main() -> int:
    missed = 0
    with tempfile.TemporaryDirectory() as folder:
        for name, file, damage in [('nothing was changed', None, None)] + CASES:
            place = Path(folder) / 'copy'
            shutil.copytree(ROOT / 'receipts', place / 'receipts', ignore=shutil.ignore_patterns('__pycache__'))
            shutil.copyfile(ROOT / 'README.md', place / 'README.md')
            for one in (file,) if isinstance(file, str) else file or ():
                target = place / 'receipts' / one
                j = json.loads(target.read_text('utf-8'))
                damage(j)
                target.write_text(json.dumps(j, ensure_ascii=False), 'utf-8')
            if damage and not file:
                target = place / 'README.md'
                text = target.read_text('utf-8')
                assert damage[0] in text
                target.write_text(text.replace(*damage, 1), 'utf-8')
            done = subprocess.run([sys.executable, '-B', str(place / 'receipts/verify.py')], capture_output=True, text=True, encoding='utf-8')
            good = done.returncode == 1 and 'PROBLEM:' in done.stdout if damage else done.returncode == 0
            missed += not good
            print('%-9s %s' % ('ok' if good else 'NOT FOUND', name))
            shutil.rmtree(place)
    print('%d of %d damages were found' % (len(CASES) - missed, len(CASES)) if not missed else 'FAILED: %d' % missed)
    return 1 if missed else 0


if __name__ == '__main__':
    sys.exit(main())
