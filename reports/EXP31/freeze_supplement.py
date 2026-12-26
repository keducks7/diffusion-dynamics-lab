"""Freeze a second, visually specific review stratum from archived candidate text."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import re

here = Path(__file__).resolve().parent
with (here / 'event_screen.csv').open() as stream:
    events = {r['event_id']: r for r in csv.DictReader(stream)}
with gzip.open(here / 'frozen_evidence.jsonl.gz', 'rt') as stream:
    first_images = {json.loads(line)['image_id'] for line in stream}
with gzip.open(here / 'historical_candidates.jsonl.gz', 'rt') as stream:
    candidates = [json.loads(line) for line in stream]

# Reserve six unreviewed R3 images for candidates with concrete lexical differences.
# Uses archived candidate and pre-frame context text, with no image or semantic labels.
# Keep this development stratum separate from the original balanced panel.
ignore = set(('the a an it to in and as on with is of for are at that by '
              'this they its he she her their from be has which while was '
              'some have image picture photo photograph shows show features '
              'depicts captures appears seems appear suggest suggesting '
              'scene setting overall there very looking view visible '
              'showing backdrop foreground background atmosphere moment '
              'stands standing can natural image scene surrounded indicates').split())
word = re.compile(r"[a-z]+")
broken = re.compile(r'[,.;]\s*[,.;]|\b(?:the|a|an|and|of|in|with|to|for)\s*[.!?]\s*$',
                    re.IGNORECASE)

ranked = []
for item in candidates:
    if events[item['event_id']]['kind'] != 'R3' or item['image_id'] in first_images or item['grid'] != 'EXACT':
        continue
    text = item['text'].strip()
    words = word.findall(text.lower())
    if not text or not text[0].isupper() or broken.search(text):
        continue
    if any(x == y for x, y in zip(words, words[1:])):
        continue
    if any(n > 2 for w, n in Counter(words).items() if w not in ignore):
        continue
    reference = set(word.findall(events[item['event_id']]['reference_text'].lower()))
    committed = set(word.findall(item['context_before_first'].lower()))
    additions = {w for w in words if len(w) >= 3} - ignore - reference - committed
    if not additions:
        continue
    score = (min(len(additions), 4), item['max_episode'] > 1,
             item['any_planned'], item['selected_step'] - item['first'],
             item['selection']['mean_p'] or 0)
    ranked.append((score, item['identifier'], item, sorted(additions)))
ranked.sort(key=lambda item: item[:2], reverse=True)

frozen = []
for label, writable, limit in [('R3_SPECIFIC_WRITABLE', True, 4),
                               ('R3_SPECIFIC_OBSERVED_ONLY', False, 2)]:
    selected = set()
    for _, _, item, additions in ranked:
        if item['any_full_writable'] != writable or item['image_id'] in selected:
            continue
        selected.add(item['image_id'])
        frozen.append(dict(item, review_stratum=label, lexical_additions=additions))
        if len(selected) == limit:
            break
    first_images.update(selected)

with gzip.open(here / 'supplement_evidence.jsonl.gz', 'wt') as stream:
    for item in frozen:
        print(json.dumps(item, ensure_ascii=False), file=stream)
keys = ['image_id', 'event_id', 'identifier', 'review_stratum', 'lexical_additions']
(here / 'supplement_panel.json').write_text(json.dumps(
    [{k: item[k] for k in keys} for item in frozen], indent=2) + '\n')
