"""Damages copies of the records, one place at a time, and checks that receipts/verify.py reports every damage.

    python tests/test_verify.py
"""
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAG, REREAD, ADDED = 'runs/1048576-rag.json', 'runs/1048576-reread.json', 'runs/1048576-reread-chat.json'
HALF, WHOLE = 'runs/524288-answers.json', 'runs/1048576-answers.json'
SHORT, LONG, FAST = 'runs/1048576-speed-short.json', 'runs/1048576-speed-long.json', 'runs/1048576-speed-256-draft-2.json'     # speed tests
RELAXED, STRICT, DEFAULT = '208-draft-4-relaxed', '208-draft-4', '208-draft-4-relaxed-text-8'
PLACES, FACTS, CODE = 'runs/1048576-several-places.json', 'runs/1048576-explanations.json', 'runs/1048576-code.json'
RELEASE, PREFILL, READING = 'runs/1048576-release.json', 'runs/prefill-builds.json', 'runs/1048576-long-text-reading.json'
LATER, NVIDIA = 'runs/1048576-release-021.json', 'runs/8128-nvidia-l4.json'
TWICE, LATEST, PACKAGE = 'runs/1048576-twice.json', 'runs/1048576-release-022.json', 'runs/1048576-release-022-package.json'
BROAD = 'runs/whole-text.json'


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


def inside(key: str, new: dict, **want):
    return lambda j: first(j, **want)[key].update(new)


def report(setting: str) -> str:
    return 'runs/1048576-speed-%s.json' % setting


def place(new: dict, **want):
    return lambda j: next(q for q in j['questions'] if all(q.get(k) == v for k, v in want.items())).update(new)


def marked(damage, **want):
    return lambda j: damage(next(m for m in j['marks'] if all(m[k] == v for k, v in want.items()) and len(set(m['covered'])) == 2))


def main_part(new: dict):
    return lambda j: first(j, form='rag_64', question=next(q['id'] for q in j['questions'] if q['part'] == 'main')).update(new)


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
    ('an answer of the speed test is missing', SHORT, drop(setting='256-draft-2')),
    ('an answer of the speed test is listed twice', SHORT, double(setting='512')),
    ('an answer of the speed test belongs to an unknown setting', SHORT, change({'setting': '128'}, setting='256')),
    ('a wrong answer of the speed test is recorded as right', SHORT, change({'right': True}, setting='256-draft-2', right=False)),
    ('a right and a wrong answer of the speed test are recorded the other way round', SHORT, lambda j: [r.update(right=not r['right']) for r in [first(j, setting='256', right=x) for x in (True, False)]]),
    ('the text of a right answer of the speed test was changed', SHORT, change({'text': 'XYZ'}, setting='256', right=True, n_generated=6)),
    ('a wrong answer differs from the earlier run with the same settings', SHORT, lambda j: first(j, setting='512-again', right=False).update(text=first(j, setting='512-again', right=False)['text'] + ' ')),
    ('it is not known whether the pages of the speed test were loaded', SHORT, forget('answer_pages_fetched', setting='512-again')),
    ('the first token came after the last one', SHORT, change({'first_word_seconds': 90.0}, setting='256')),
    ('the counts of the drafted tokens do not add up', SHORT, inside('mtp', {'accepted': 0}, setting='256-draft-2', n_generated=6)),
    ('more tokens were drafted than the setting allows', SHORT, inside('mtp', {'drafted': 90}, setting='512-draft-2')),
    ('the counts of the drafted tokens are missing', SHORT, forget('mtp', setting='512-draft-2')),
    ('a run without drafting has counts of drafted tokens', SHORT, change({'mtp': {'rounds': 1, 'drafted': 0, 'accepted': 0}}, setting='256', n_generated=2)),
    ('another time of the short answers', SHORT, inside('seconds', {'total': 90.0}, setting=RELAXED)),
    ('the answers of the speed test come from a run without an engine report', SHORT, lambda j: j['source'][3].update(sha256='0' * 64)),
    ('a long text is missing', LONG, drop(setting='256-draft-2')),
    ('a long text is listed twice', LONG, double(setting='512')),
    ('a long text is missing in all runs', LONG, lambda j: j.update(answers=[r for r in j['answers'] if r['question'] != j['answers'][0]['question']])),
    ('a long text is about an unknown question', LONG, lambda j: (lambda old: [r.update(question='Z99_99') for r in j['answers'] if r['question'] == old])(j['answers'][0]['question'])),
    ('a long text is shorter', LONG, change({'n_generated': 299}, setting='512')),
    ('another time of a long text', LONG, inside('seconds', {'total': 9.0}, setting='256-draft-2')),
    ('it is not known whether a long text repeats itself', LONG, forget('repeating', setting='256')),
    ('a repetition was hidden', LONG, change({'repeating': False}, setting='512', repeating=True)),
    ('a long text got a repetition', LONG, change({'repeating': True}, setting='256-draft-2')),
    ('the second run with the same settings wrote another text', LONG, change({'text_sha256': '0' * 64}, setting='512-again')),
    ('the long texts come from a run without an engine report', LONG, lambda j: j['source'][0].update(sha256='0' * 64)),
    ('other page slots than described', FAST, lambda j: j['engine_report']['args'].update(pool_pages=512)),
    ('another number of drafted tokens than described', FAST, lambda j: j['engine_report']['args'].update(mtp_draft=3)),
    ('the page slots were not reduced', FAST, lambda j: j['engine_report']['session'].pop('shrink_pool')),
    ('another size of the KV cache in the speed test', FAST, lambda j: j['engine_report'].update(kv_bytes=2 ** 30)),
    ('another session was opened in the speed test', FAST, lambda j: j['engine_report'].update(shelf_sha256='0' * 64)),
    ('another recurrent state was opened in the speed test', FAST, lambda j: j['engine_report'].update(recurrent_sha256='0' * 64)),
    ('another peak of VRAM in the speed test', FAST, lambda j: j['measured_by_launcher'].update(local_vram_peak_gib=9.0)),
    ('a peak of VRAM above the cutoff', FAST, lambda j: j['measured_by_launcher'].update(local_vram_peak_gib=9.6)),
    ('another share is enough to keep a drafted token', report(RELAXED), lambda j: j['engine_report']['args'].update(mtp_accept_ratio=0.1)),
    ('a strict run kept other tokens too', report(STRICT), lambda j: j['engine_report']['args'].update(mtp_accept_ratio=0.2)),
    ('nothing was drafted from the text', report(DEFAULT), lambda j: j['engine_report']['args'].update(mtp_lookup_min=0)),
    ('the drafts came from another list of tokens', report(DEFAULT), lambda j: j['engine_report']['args'].update(mtp_vocab_sha256='0' * 64)),
    ('the settings of the patch are missing', report(DEFAULT), lambda j: j.pop('environment')),
    ('another session was opened in the third speed test', report(DEFAULT), lambda j: j['engine_report'].update(shelf_sha256='0' * 64)),
    ('another peak of VRAM in the third speed test', report(DEFAULT), lambda j: j['measured_by_launcher'].update(local_vram_peak_gib=8.0)),
    ('an answer of the third speed test is missing', SHORT, drop(setting=DEFAULT)),
    ('a wrong answer of the third speed test is recorded as right', SHORT, change({'right': True}, setting=DEFAULT, right=False)),
    ('it is not known whether the evidence was in the text', SHORT, forget('evidence_in_prompt', setting=DEFAULT)),
    ('an answer without text says that the evidence was in the text', SHORT, change({'evidence_in_prompt': True}, setting=RELAXED)),
    ('the two relaxed runs wrote different answers', SHORT, lambda j: first(j, setting=RELAXED + '-again', right=False).update(text=first(j, setting=RELAXED + '-again', right=False)['text'] + ' ')),
    ('a strict answer has tokens that were not the first choice', SHORT, inside('mtp', {'loose': 1}, setting=STRICT)),
    ('a second pass is missing', LONG, drop(setting=DEFAULT, time=2)),
    ('a second pass wrote another text', LONG, change({'text_sha256': '0' * 64}, setting=DEFAULT, time=2)),
    ('a strict long text has tokens that were not the first choice', LONG, inside('mtp', {'loose': 1}, setting=STRICT)),
    ('more tokens were not the first choice than drafts were kept', LONG, inside('mtp', {'loose': 299}, setting=DEFAULT)),
    ('another number of tokens was not the first choice', LONG, inside('mtp', {'loose': 0}, setting=DEFAULT)),
    ('a topic was used for tuning after all', LONG, lambda j: j['topics_used_for_tuning'].append(first(j, setting=DEFAULT)['question'])),
    ('a topic is no longer named as used for tuning', LONG, lambda j: j['topics_used_for_tuning'].pop()),
    ('another time of the third speed test', LONG, inside('seconds', {'total': 9.0}, setting=DEFAULT)),
    ('a text of the third speed test got a repetition', LONG, change({'repeating': True}, setting=DEFAULT)),
    ('a question about several places is missing', PLACES, lambda j: j['questions'].pop()),
    ('a question about several places changed its part', PLACES, place({'part': 'main'}, part='choosing')),
    ('a question about several places has one place', PLACES, lambda j: j['questions'][0].update(pages=j['questions'][0]['pages'][:1])),
    ('an unknown kind of question', PLACES, place({'kind': 'other'}, kind='list')),
    ('a part of an expected answer is missing', PLACES, lambda j: next(q for q in j['questions'] if len(q['expected']) > 1 and first(j, question=q['id'], form='evidence_text')['right'])['expected'].pop()),
    ('another number of questions can be guessed', PLACES, place({'answerable_with_a_place_missing': False}, part='main', answerable_with_a_place_missing=True)),
    ('an answer about several places is missing', PLACES, drop(form='rag_64')),
    ('an answer about several places is listed twice', PLACES, double(form='kv_64')),
    ('a wrong answer about several places is recorded as right', PLACES, change({'right': True}, form='kv_64_and_text_8', right=False)),
    ('the text of a right answer about several places was changed', PLACES, change({'text': 'XYZ'}, form='rag_64', right=True)),
    ('it is not known whether the evidence was there', PLACES, forget('evidence_there', form='rag_64')),
    ('another length of a prompt about several places', PLACES, main_part({'n_prompt': 90000})),
    ('another time of an answer about several places', PLACES, main_part({'first_token_seconds': 900.0})),
    ('an explanation is missing', FACTS, drop(form='rag_64_in_sections')),
    ('an explanation has another number of facts', FACTS, lambda j: first(j, form='kv_64_and_text_8')['facts_written'].pop()),
    ('a fact is recorded the other way round', FACTS, lambda j: (lambda f: f.__setitem__(0, not f[0]))(first(j, form='kv_64_and_text_8_in_sections')['facts_written'])),
    ('a repetition in an explanation was hidden', FACTS, change({'repeating': False}, form='kv_64_and_text_8', repeating=True)),
    ('an explanation has no SHA-256', FACTS, forget('text_sha256', form='kv_8')),
    ('the first token of an explanation came after the last one', FACTS, change({'first_token_seconds': 900.0}, form='rag_64')),
    ('a task of the code test is missing', CODE, drop(setting='llama-server')),
    ('a failed task is recorded as solved', CODE, change({'passed_base': True, 'passed_plus': True}, setting=RELAXED, passed_plus=False)),
    ('a task passes the added tests, but not the original ones', CODE, change({'passed_base': False}, setting=STRICT, passed_plus=True)),
    ('another time of the code test', CODE, change({'seconds_after_first_token': 900.0}, setting=STRICT)),
    ('pages were fetched in the code test', CODE, lambda j: j['settings'][RELAXED].update(pages_fetched=5)),
    ('another session was opened in the code test', CODE, lambda j: j['settings'][STRICT].update(recurrent_sha256='0' * 64)),
    ('an answer of the published build is missing', RELEASE, lambda j: j['answers'].pop()),
    ('an answer of the published build is listed twice', RELEASE, lambda j: j['answers'].append(copy.deepcopy(j['answers'][0]))),
    ('a wrong answer of the published build counted as right', RELEASE, lambda j: next(a for a in j['answers'] if not a['right']).update(right=True)),
    ('a text of the published build is missing', RELEASE, lambda j: j['texts'].pop()),
    ('several texts of the published build were longer', RELEASE, lambda j: [a['seconds'].update(total=a['seconds']['total'] * 2) for a in j['texts'][:8]]),
    ('several texts of the published build differ', RELEASE, lambda j: [a.update(text_sha256='0' * 63 + str(i)) for i, a in enumerate(j['texts'][:3])]),
    ('an answer of the published build differs', RELEASE, lambda j: next(a for a in j['answers'] if a['same_prompt'] and not a['right']).update(text='x')),
    ('a prompt of the published build was called the same', RELEASE, lambda j: next(a for a in j['answers'] if not a['same_prompt']).update(same_prompt=True)),
    ('the memory of the published build was changed', RELEASE, lambda j: j['builds']['patched'].update(vram_peak_gib=j['builds']['patched']['vram_peak_gib'] - 1)),
    ('both builds of the check used the same libraries', RELEASE, lambda j: j['builds']['patched'].update(dll_manifest_sha256=j['builds']['unmodified']['dll_manifest_sha256'])),
    ('a text of the published build with the old settings is missing', RELEASE, lambda j: j['texts_v01'].pop()),
    ('several texts with the old settings took longer', RELEASE, lambda j: [a['seconds'].update(total=a['seconds']['total'] * 2) for a in j['texts_v01'][:8]]),
    ('a text with the old settings differs', RELEASE, lambda j: j['texts_v01'][0].update(text_sha256='0' * 64)),
    ('tokens were drafted with the old settings', RELEASE, lambda j: j['texts_v01'][0].update(mtp={'rounds': 1, 'drafted': 1, 'accepted': 1})),
    ('a text of the first run of the published build is missing', RELEASE, lambda j: j['texts_first'].pop()),
    ('a text of the first run of the published build differs', RELEASE, lambda j: j['texts_first'][0].update(text_sha256='0' * 64)),
    ('several texts of the first run took longer', RELEASE, lambda j: [a['seconds'].update(total=a['seconds']['total'] * 2) for a in j['texts_first'][:8]]),
    ('choosing the tokens took longer in the published build', RELEASE, lambda j: [a['seconds'].update(sample=a['seconds']['sample'] * 3) for a in j['texts']]),
    ('another time of the prefill with the release package', PREFILL, lambda j: j['builds']['release'].update(read_seconds=j['builds']['release']['read_seconds'] * 2)),
    ('the two builds prefilled different texts', PREFILL, lambda j: j['builds']['release'].update(tokens_sha256='0' * 64)),
    ('the two builds saved different pages', PREFILL, lambda j: j['builds']['release'].update(pages_sha256='0' * 64)),
    ('a run with the settings of v0.1 used other libraries', 'runs/524288-open.json', lambda j: j['engine_report'].update(dll_manifest_sha256='0' * 64)),
    ('a run of the speed tests used other libraries', 'runs/1048576-speed-208-draft-4.json', lambda j: j['engine_report'].update(dll_manifest_sha256='0' * 64)),
    ('the prefill with the release package used other libraries', PREFILL, lambda j: j['builds']['release'].update(dll_manifest_sha256='0' * 64)),
    ('the prefill with the patched build is missing', PREFILL, lambda j: j['builds'].pop('patched')),
    ('another speed of the prefill with the patched build', PREFILL, lambda j: j['builds']['patched'].update(tokens_per_second=j['builds']['patched']['tokens_per_second'] + 5)),
    ('a reading of a long text is missing', READING, lambda j: j['answers'].pop()),
    ('only one judge read a long text', READING, lambda j: j['answers'][0]['broken'][RELAXED].pop()),
    ('a judge called another long text broken', READING, lambda j: next(a for a in j['answers'] if a['broken'].get('512-later') == [False, False])['broken'].update({'512-later': [True, True]})),
    ('an answer of the engine of v0.2.1 is missing', LATER, lambda j: j['answers'].pop()),
    ('an answer of the engine of v0.2.1 is listed twice', LATER, lambda j: j['answers'].append(copy.deepcopy(j['answers'][0]))),
    ('a wrong answer of the engine of v0.2.1 counted as right', LATER, change({'right': True}, right=False)),
    ('an answer of the engine of v0.2.1 differs', LATER, change({'text': 'x'}, right=False)),
    ('a prompt for the engine of v0.2.1 had another length', LATER, lambda j: j['answers'][0].update(n_prompt=j['answers'][0]['n_prompt'] + 1)),
    ('a long text of the engine of v0.2.1 is missing', LATER, lambda j: j['texts'].pop()),
    ('a long text of the engine of v0.2.1 differs', LATER, lambda j: j['texts'][0].update(text_sha256='0' * 64)),
    ('a long text of the engine of v0.2.1 has another length', LATER, lambda j: j['texts'][0].update(n_generated=j['texts'][0]['n_generated'] - 1)),
    ('a long text of the engine of v0.2.1 is marked differently', LATER, lambda j: j['texts'][0].update(repeating=not j['texts'][0]['repeating'])),
    ('a long text of the first run is marked differently', RELEASE, lambda j: j['texts_first'][0].update(repeating=not j['texts_first'][0]['repeating'])),
    ('an answer of the engine of v0.2.1 has another length', LATER, lambda j: j['answers'][0].update(n_generated=j['answers'][0]['n_generated'] + 1)),
    ('the VRAM of the engine of v0.2.1 is not a number', LATER, lambda j: j.update(vram_peak_gib=True)),
    ('several long texts of the engine of v0.2.1 took longer', LATER, lambda j: [a['seconds'].update(total=a['seconds']['total'] * 2) for a in j['texts'][:8]]),
    ('the engine of v0.2.1 used other libraries', LATER, lambda j: j.update(dll_manifest_sha256='0' * 64)),
    ('the engine of v0.2.1 is the engine of v0.2', LATER, lambda j: j.update(engine_sha256=json.loads((ROOT / 'receipts' / RELEASE).read_text('utf-8'))['builds']['unmodified']['engine_sha256'])),
    ('an answer with the message twice is missing', TWICE, drop(form='ask', setting='208', times=2)),
    ('an answer with the message twice is listed twice', TWICE, double(form='ask', setting='208', times=2)),
    ('a wrong answer with the message once is recorded as right', TWICE, change({'right': True}, form='ask', setting='208', times=1, right=False)),
    ('the text of an answer with the message twice was changed', TWICE, change({'text': 'XYZ'}, form='evidence_text', setting='208', times=2, right=True)),
    ('a prompt with the message twice is one token longer', TWICE, lambda j: (lambda x: x.update(n_prompt=x['n_prompt'] + 1))(first(j, form='ask', setting='512', times=2))),
    ('the message once is called twice', TWICE, change({'times': 2}, form='rag_8', setting='llama-server', times=1)),
    ('other page slots for an answer with the message twice', TWICE, change({'setting': '256'}, form='ask', setting='208', times=2)),
    ('one of the new questions is missing', TWICE, lambda j: j['fresh_questions'].pop(0)),
    ('another expected answer of a new question', TWICE, lambda j: j['fresh_questions'][0].update(expected=['XYZ'])),
    ('a new question was used before', TWICE, lambda j: j['fresh_questions'][0].update(id='A021')),
    ('two new questions are the same', TWICE, lambda j: j['fresh_questions'][0].update(question=j['fresh_questions'][1]['question'])),
    ('a new question has no place in the text', TWICE, lambda j: j['fresh_questions'][0].update(pages=[])),
    ('an expected answer of a new question is empty', TWICE, lambda j: j['fresh_questions'][0].update(expected=[''])),
    ('the prompts for 512 page slots are other ones', TWICE, lambda j: [x.update(n_prompt=x['n_prompt'] + x['times']) for x in j['answers'] if x['setting'] == '512']),
    ('an answer is called cut, but is not', TWICE, change({'cut': True}, form='ask', setting='208', times=1)),
    ('the engine of the answers is not named', TWICE, lambda j: j.update(engine_sha256='')),
    ('a short answer of v0.2.2 is missing', LATEST, lambda j: j['answers'].pop(5)),
    ('a right answer of v0.2.2 is recorded as wrong', LATEST, change({'right': False}, right=True)),
    ('the text of an answer of v0.2.2 was changed', LATEST, change({'text': 'XYZ'}, right=True)),
    ('a prompt of v0.2.2 has the message only once', LATEST, lambda j: (lambda x: x.update(n_prompt=x['n_prompt'] // 2))(j['answers'][0])),
    ('the first token of v0.2.2 came later', LATEST, lambda j: [x.update(first_word_seconds=x['first_word_seconds'] + 0.5, seconds=dict(x['seconds'], total=x['seconds']['total'] + 0.5)) for x in j['answers']]),
    ('a long text of v0.2.2 is missing', LATEST, lambda j: j['texts'].pop(3)),
    ('a short question of v0.2.2 took less time than its answer', LATEST, lambda j: j['answers'][0].update(whole_seconds=0.01)),
    ('a long text with the message once got stuck', LATEST, lambda j: next(x for x in j['texts'] if x['times'] == 1).update(repeating=True)),
    ('a long text of v0.2.2 got stuck', LATEST, lambda j: next(x for x in j['texts'] if x['times'] == 2).update(repeating=True)),
    ('the long texts of v0.2.2 were written faster', LATEST, lambda j: [x['seconds'].update(total=x['first_word_seconds'] + 0.9 * (x['seconds']['total'] - x['first_word_seconds'])) for x in j['texts']]),
    ('v0.2.2 ran with another llama.cpp', LATEST, lambda j: j.update(dll_manifest_sha256='0' * 64)),
    ('v0.2.2 ran with another engine', LATEST, lambda j: j.update(engine_sha256='0' * 64)),
    ('a short answer with the release package is missing', PACKAGE, lambda j: j['answers'].pop(5)),
    ('a right answer with the release package is recorded as wrong', PACKAGE, change({'right': False}, right=True)),
    ('the text of an answer with the release package was changed', PACKAGE, change({'text': 'XYZ'}, right=True)),
    ('a prompt with the release package has the message only once', PACKAGE, lambda j: (lambda x: x.update(n_prompt=x['n_prompt'] // 2))(j['answers'][0])),
    ('a long text with the release package got stuck', PACKAGE, lambda j: next(x for x in j['texts'] if x['times'] == 2).update(repeating=True)),
    ('two long texts with the release package are the same', PACKAGE, lambda j: j['texts'][0].update({k: j['texts'][1][k] for k in ('text_sha256', 'n_generated')})),
    ('the prompts with the release package are other ones', PACKAGE, lambda j: [x.update(n_prompt=x['n_prompt'] + x['times']) for x in j['texts']]),
    ('the release package was another llama.cpp', PACKAGE, lambda j: j.update(dll_manifest_sha256='0' * 64)),
    ('a fact of an explanation with the message twice was not found', FACTS, lambda j: (lambda x: x.update(facts_written=[False] * len(x['facts_written'])))(first(j, form='kv_64_and_text_8_twice'))),
    ('an explanation with the message twice got stuck', FACTS, change({'repeating': True}, form='kv_64_and_text_8_twice')),
    ('an answer on the NVIDIA card is missing', NVIDIA, drop(form='defaults')),
    ('a question about the text as a whole is missing', BROAD, lambda j: j['questions'].pop(0)),
    ('a question about the text as a whole is listed twice', BROAD, lambda j: j['questions'].append(copy.deepcopy(j['questions'][0]))),
    ('a question about the text as a whole belongs to the other text', BROAD, lambda j: next(q for q in j['questions'] if q['text'] == 'transcripts').update(text='annual_reports')),
    ('two questions about the text as a whole are the same', BROAD, lambda j: j['questions'][0].update(question=j['questions'][1]['question'])),
    ('a key point is listed twice', BROAD, lambda j: j['questions'][0]['key_points'].__setitem__(0, j['questions'][0]['key_points'][1])),
    ('the key points are not a list', BROAD, lambda j: j['questions'][0].update(key_points='x' * len(j['questions'][0]['key_points']))),
    ('the same answer to two questions', BROAD, lambda j: [m.update(answer_sha256='1' * 64) for m in j['marks'] if m['form'] == 'text_64' and m['question'] in [q['id'] for q in j['questions'][:2]]]),
    ('the answers of two forms are the same', BROAD, lambda j: [m.update(answer_sha256=next(x['answer_sha256'] for x in j['marks'] if x['form'] == 'text_8' and x['question'] == m['question'])) for m in j['marks'] if m['form'] == 'text_8_session_open']),
    ('a key point of a question is missing', BROAD, lambda j: j['questions'][0]['key_points'].pop()),
    ('an answer about the text as a whole was not marked', BROAD, lambda j: j['marks'].pop(0)),
    ('an answer about the text as a whole is marked twice', BROAD, lambda j: j['marks'].append(copy.deepcopy(j['marks'][0]))),
    ('one more key point is marked as covered', BROAD, marked(lambda m: m['covered'].__setitem__(m['covered'].index(False), True), form='kv_64_and_text_8', judge='first')),
    ('one key point less is marked as covered', BROAD, marked(lambda m: m['covered'].__setitem__(m['covered'].index(True), False), form='text_64', judge='second')),
    ('one more wrong statement', BROAD, marked(lambda m: m.update(wrong_statements=m['wrong_statements'] + 1), form='text_8', judge='second')),
    ('the judges saw different answers', BROAD, marked(lambda m: m.update(answer_sha256='0' * 64), form='text_64', judge='second')),
    ('a form with another name', BROAD, marked(lambda m: m.update(form='text_32'), form='text_64')),
    ('a question of the second set is counted in the first', BROAD, lambda j: next(q for q in j['questions'] if q['group'] == 'second').update(group='first')),
    ('one more key point is marked in the second set', BROAD, marked(lambda m: m['covered'].__setitem__(m['covered'].index(False), True), form='text_64_fewer_headings', judge='first')),
    ('one key point less is marked in the second set', BROAD, marked(lambda m: m['covered'].__setitem__(m['covered'].index(True), False), form='text_64_fewer_headings', judge='second')),
    ('an answer of the second set was not marked', BROAD, lambda j: j['marks'].remove(next(m for m in j['marks'] if m['form'] == 'text_64_fewer_headings'))),
    ('an answer was not marked in the third round', BROAD, lambda j: j['marks'].remove(next(m for m in j['marks'] if (m['round'], m['form']) == (3, 'raw_64_and_text_8')))),
    ('an answer of a step was not marked in the first set', BROAD, lambda j: j['marks'].remove(next(m for m in j['marks'] if (m['round'], m['form']) == (1, 'raw_64_and_text_8')))),
    ('one key point less is marked for a step of the first set', BROAD, marked(lambda m: m['covered'].__setitem__(m['covered'].index(True), False), round=1, form='headed_64_and_text_8', judge='first')),
    ('a mark of the third round is counted in the second', BROAD, marked(lambda m: m.update(round=2), round=3, form='kv_64_and_text_8')),
    ('a mark of an unknown round', BROAD, marked(lambda m: m.update(round=4), round=3, form='text_8')),
    ('another answer was marked in the third round', BROAD, lambda j: [m.update(answer_sha256='2' * 64) for m in j['marks'] if (m['round'], m['question'], m['form']) == (3, j['questions'][-1]['id'], 'kv_64_and_text_8')]),
    ('one more key point is marked in the third round', BROAD, marked(lambda m: m['covered'].__setitem__(m['covered'].index(False), True), round=3, form='kv_64_short_context_and_text_8', judge='first')),
    ('one key point less is marked in the third round', BROAD, marked(lambda m: m['covered'].__setitem__(m['covered'].index(True), False), round=3, form='raw_64_and_text_8', judge='second')),
    ('the fetched KV helps in the second set too', BROAD, lambda j: [m.update(covered=[True] * len(m['covered'])) for m in j['marks'] if (m['round'], m['form']) == (3, 'kv_64_and_text_8')]),
    ('the headings matter in the second set too', BROAD, lambda j: [m.update(covered=[True] * len(m['covered'])) for m in j['marks'] if (m['round'], m['form']) == (3, 'headed_64_and_text_8')]),
    ('the long context matters in the first set too', BROAD, lambda j: [m.update(covered=[True] * len(m['covered'])) for m in j['marks'] if (m['round'], m['form']) == (1, 'kv_64_short_context_and_text_8')]),
    ('restoring the KV makes a difference', BROAD, lambda j: [m.update(covered=[True] * len(m['covered'])) for m in j['marks'] if (m['round'], m['form']) == (3, 'raw_64_and_text_8')]),
    ('the place of the windows makes a clear difference in the second set', BROAD, lambda j: [m.update(covered=[True] * len(m['covered'])) for m in j['marks'] if (m['round'], m['form']) == (3, 'text_64_fewer_headings')]),
    ('the separators make a difference', BROAD, lambda j: [m.update(covered=[True] * len(m['covered'])) for m in j['marks'] if (m['round'], m['form']) == (3, 'separated_64_and_text_8')]),
    ('plain RAG makes more wrong statements in the second set', BROAD, lambda j: [m.update(wrong_statements=9) for m in j['marks'] if (m['round'], m['form']) == (2, 'text_64')]),
    ('an answer on the NVIDIA card is listed twice', NVIDIA, double(form='no_drafting')),
    ('a right answer on the NVIDIA card is recorded as wrong', NVIDIA, change({'right': False}, form='defaults')),
    ('the text of an answer on the NVIDIA card was changed', NVIDIA, change({'text': 'XYZ'}, form='defaults')),
    ('no expected answer on the NVIDIA card', NVIDIA, change({'expected': ''}, form='no_drafting')),
    ('the first token on the NVIDIA card came after the last one', NVIDIA, change({'first_word_seconds': 900.0}, form='defaults')),
    ('an answer on the NVIDIA card was longer', NVIDIA, change({'n_generated': 60}, form='no_drafting')),
    ('another time of the prefill on the NVIDIA card', NVIDIA, lambda j: j['prefill'].update(read_seconds=9.0)),
    ('another peak of the VRAM on the NVIDIA card', NVIDIA, lambda j: j['sessions']['defaults'].update(vram_peak_mib=j['sessions']['defaults']['vram_peak_mib'] - 1024)),
    ('more VRAM than the NVIDIA card has', NVIDIA, lambda j: j['prefill'].update(vram_peak_mib=90000)),
    ('the session on the NVIDIA card was not checked', NVIDIA, lambda j: j['sessions']['defaults'].update(reopened_state_checked=False)),
    ('another session was opened on the NVIDIA card', NVIDIA, lambda j: j['sessions']['no_drafting'].update(recurrent_sha256='0' * 64)),
    ('tokens were drafted on the NVIDIA card without drafting', NVIDIA, lambda j: j['sessions']['no_drafting'].update(draft=4)),
    ('another driver of the NVIDIA card', NVIDIA, lambda j: j['machine'].update(driver='1.2.3')),
    ('another question on the NVIDIA card', NVIDIA, change({'question': 'X?'}, form='defaults')),
    ('another expected answer on the NVIDIA card', NVIDIA, change({'expected': 'a'}, form='defaults')),
    ('an answer on the NVIDIA card was cut off', NVIDIA, change({'stop_reason': 'max_new'}, form='no_drafting')),
    ('no page was copied for an answer on the NVIDIA card', NVIDIA, inside('seconds', {'copy': 0}, form='defaults')),
    ('an answer on the NVIDIA card took much longer as a whole', NVIDIA, change({'whole_seconds': 300.0}, form='defaults')),
    ('no page left the VRAM of the NVIDIA card', NVIDIA, lambda j: j['prefill'].update(evicted_pages=0)),
    ('the prefill on the NVIDIA card took no time', NVIDIA, lambda j: j['prefill'].update(read_seconds=0)),
    ('a session of another size on the NVIDIA card', NVIDIA, lambda j: j['sessions']['defaults'].update(kv_bytes=j['sessions']['defaults']['kv_bytes'] - 1)),
    ('the NVIDIA card has another size', NVIDIA, lambda j: j['machine'].update(vram_mib=15360)),
    ('a package without CUDA on the NVIDIA card', NVIDIA, lambda j: j['machine'].update(llama_cpp_package='llama-prism-b12220-41c86f7-bin-ubuntu-x64.tar.gz')),
    ('another file system in the NVIDIA check', NVIDIA, lambda j: j['machine'].update(file_system='ext4')),
    ('a library of the NVIDIA check is missing', NVIDIA, lambda j: j['libraries'].pop(0)),
    ('another self-test on the NVIDIA card', NVIDIA, lambda j: j['self_tests'].update(other=j['self_tests'].pop('file_functions'))),
    ('a self-test failed on the NVIDIA card', NVIDIA, lambda j: j['self_tests']['engine'].update(passed=14)),
    ('a number in README.md was changed', None, ('159/198', '169/198')),
    ('a number in the notes of README.md was changed', None, ('peaked at 11.6 GiB', 'peaked at 11.0 GiB')),
    ('a number of the comparison with RAG was changed', None, ('got 181 of 198', 'got 151 of 198')),
    ('a number of the second experiment was changed', None, ('gave 180 of 198', 'gave 190 of 198')),
    ('the same number in the limitations was changed', None, ('saved session, TAT-KV got 180', 'saved session, TAT-KV got 190')),
    ('the throughput in the headline was changed', None, (' tok/s** on texts of up to 300 tokens', '9 tok/s** on texts of up to 300 tokens')),
    ('the throughput in the table of the speed test was changed', None, (' tok/s** | ', '9 tok/s** | ')),
    ('a cutoff of the speed test was changed', None, (' times the throughput of v0.1', '9 times the throughput of v0.1')),
    ('a number of the answers that changed was changed', None, (' far questions right that v0.1 got wrong', '1 far questions right that v0.1 got wrong')),
    ('a number of the questions about several places was changed', None, ('TAT-KV got 42 and plain RAG 51', 'TAT-KV got 52 and plain RAG 51')),
    ('a number in the table about several places was changed', None, ('42/120', '52/120')),
    ('a number of the explanations was changed', None, ('165/210', '195/210')),
    ('a number of the code test was changed', None, ('138 (84%)', '148 (90%)')),
    ('the note about the two builds was changed', None, (' tok/s with the release package, and the saved KV pages', '9 tok/s with the release package, and the saved KV pages')),
    ('the note about broken texts was changed', None, ('both marked 14 of the 24 texts', 'both marked 4 of the 24 texts')),
    ('the comparison with v0.1 was changed', None, ('(18 instead of 22)', '(22 instead of 22)')),
    ('the interval of the code test was changed', None, ('points with relaxed (95% CI -', 'points with relaxed (95% CI +')),
    ('the note about an open session was changed', None, ('of 120 correctly (first token after ', 'of 120 correctly (first token after 1')),
    ('the size of the KV pages in a session was changed', None, (' GiB of it is offloaded KV pages', '5 GiB of it is offloaded KV pages')),
    ('a number of the message twice was changed', None, ('| 56 (47%) | 75 (62%) |', '| 56 (47%) | 76 (63%) |')),
    ('a number of the questions about the text as a whole was changed', None, ('| 24% | 17% |', '| 25% | 17% |')),
    ('the note about the missing headings was changed', None, ('plain RAG with all of them covered 0.4 points more', 'plain RAG with all of them covered 9.4 points more')),
    ('the note about the fetched KV in the second set was changed', None, ('alone in an empty context could be shown: +0.8 points', 'alone in an empty context could be shown: +8.8 points')),
    ('the note about the long context was changed', None, ('step 4 was the largest one (+13.0 points, p < 0.001', 'step 4 was the largest one (+13.0 points, p = 0.001')),
    ('a number of the steps was changed in the second set', None, ('| +13.0 (+5.4 to +20.5) | +12.7 |', '| +13.0 (+5.4 to +20.5) | +2.7 |')),
    ('a number of the steps was changed in the first set', None, ('| +2.9 (-3.2 to +9.0) | +2.9 |', '| +12.9 (+3.2 to +19.0) | +12.9 |')),
    ('the number of wrong statements in the text was changed', None, ('67 and 54, plain RAG 35 and 29', '67 and 54, plain RAG 65 and 29')),
    ('the correction for four comparisons was changed', None, ('only step 4 was clear (p = 0.002; step 1: p = 0.070)', 'only step 4 was clear (p = 0.002; step 1: p = 0.020)')),
    ('the note about the separators was changed', None, ('separators alone instead of raw tokens (-2.0 points', 'separators alone instead of raw tokens (+2.0 points')),
    ('a number of the NVIDIA card was changed', None, ('3 of 3 | 3 of 3', '3 of 3 | 4 of 3')),
    ('the machine with the NVIDIA card was changed', None, ('an NVIDIA L4 (24 GB, driver ', 'an NVIDIA L4 (16 GB, driver ')),
    ('a number of the engine of v0.2.1 was changed', None, (' long texts of the [check of v0.2]', '0 long texts of the [check of v0.2]')),
    ('a marker in README.md is missing', None, ('<!-- details:end -->', '')),
]


def found(folder: str, number: int, file, damage) -> bool:
    """Checks one damaged copy. Without damage, the records must be accepted."""
    place = Path(folder) / str(number)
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
        assert damage[0] in text, damage[0]
        target.write_text(text.replace(*damage, 1), 'utf-8')
    done = subprocess.run([sys.executable, '-B', str(place / 'receipts/verify.py')], capture_output=True, text=True, encoding='utf-8')
    shutil.rmtree(place)
    return done.returncode == 1 and 'PROBLEM:' in done.stdout if damage else done.returncode == 0


def main() -> int:
    cases = [('nothing was changed', None, None)] + CASES
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(min(8, os.cpu_count() or 1)) as pool:
        results = list(pool.map(lambda x: found(folder, x[0], *x[1][1:]), enumerate(cases)))
    for good, (name, _, _) in zip(results, cases):
        print('%-9s %s' % ('ok' if good else 'NOT FOUND', name))
    missed = results.count(False)
    print('%d of %d damages were found' % (len(CASES), len(CASES)) if not missed else 'FAILED: %d' % missed)
    return 1 if missed else 0


if __name__ == '__main__':
    sys.exit(main())
