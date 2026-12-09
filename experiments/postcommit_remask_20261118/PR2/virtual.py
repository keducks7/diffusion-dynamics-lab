"""Strict token-aligned repetition detection in one supplied observable sequence."""
from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent
sys.path[:0] = [str(SOURCE), str(SOURCE / ".deps")]
from e1 import FUNCTION, SENTENCE, TERMINAL, WORD
from tokenizers import Tokenizer

MASK, EOT = 126336, 126348
KINDS = ("R1", "R1_FUNCTION", "R2", "R3", "PARTIAL_PHRASE")


class Detector:
    def __init__(self, tokenizer_path, tokenizer_sha):
        assert sha256(tokenizer_path.read_bytes()).hexdigest() == tokenizer_sha
        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))
        self.special = {MASK, EOT, 126080, 126081, 126346, 126347} | {
            index for index, token in self.tokenizer.get_added_tokens_decoder().items() if token.special
        }

    @lru_cache(maxsize=768)
    def run(self, ids):
        """Observe every segment. EOT is a boundary here, never a truncation rule."""
        events = {}
        invalid = []
        trusted_units = set()
        word_count = 0
        phrases = defaultdict(list)
        sentences = defaultdict(list)

        def add(kind, terms, first, second, left_units, right_units):
            left, right = tuple(first), tuple(second)
            if not left or not right or left[-1] >= right[0]:
                return
            key = kind, tuple(terms), left, right
            events[key] = (left_units, right_units)

        for lo, hi in self.runs(ids):
            part = tuple(ids[lo:hi])
            text = self.tokenizer.decode(list(part), skip_special_tokens=False)
            enc = self.tokenizer.encode(text, add_special_tokens=False)
            if tuple(enc.ids) != part or "\ufffd" in text:
                invalid.append([lo, hi])
                continue
            known_left = lo == 0 or ids[lo - 1] == EOT
            known_right = hi == len(ids) or ids[hi] == EOT
            offsets = [(lo+i, a, b) for i, (a, b) in enumerate(enc.offsets) if a < b]

            def coords(a, b):
                return tuple(i for i, x, y in offsets if x < b and y > a)

            def word(m):
                return (m.group().casefold(), coords(*m.span()))

            groups = []
            group = []
            previous = None
            for m in re.finditer(WORD, text):
                a,b = m.span()
                left = (a > 0 and text[a-1] not in "'’-" and not text[a-1].isalnum()) or (a == 0 and known_left)
                right = (b < len(text) and text[b] not in "'’-" and not text[b].isalnum()) or (b == len(text) and known_right)
                member = word(m)
                if not left or not right or not member[1]:
                    if group:
                        groups.append(group)
                    group = []
                    previous = None
                    continue
                if group and any(not c.isspace() or c in "\n\r" for c in text[previous:a]):
                    groups.append(group)
                    group = []
                group.append(member)
                trusted_units.add(member)
                word_count += 1
                previous = b
            if group:
                groups.append(group)

            for words in groups:
                terms = [word[0] for word in words]
                for i in range(len(words)-1):
                    if terms[i] == terms[i+1]:
                        kind = "R1_FUNCTION" if terms[i] in FUNCTION else "R1"
                        a, b = words[i:i+2]
                        add(kind, terms[i:i+1], a[1], b[1], (a,), (b,))
                for size in range(2, min(16, len(words)//2)+1):
                    for i in range(len(words)-2*size+1):
                        key = terms[i:i+size]
                        if len(set(key)) > 1 and key == terms[i+size:i+2*size]:
                            a, b = tuple(words[i:i+size]), tuple(words[i+size:i+2*size])
                            add("R2", key, flat(a), flat(b), a, b)
                # Exact four-word components. Wider R2 periods and full R3
                # sentences are classified independently.
                for i in range(len(words)-3):
                    signature = tuple(terms[i:i+4])
                    if len(set(signature)) > 1:
                        a = tuple(words[i:i+4])
                        phrases[signature].append((flat(a), a))
            for m in SENTENCE.finditer(text):
                start_known = (m.start() == 0 and known_left) or (m.start() > 0 and text[m.start()-1] in ".!?。！？\n\r")
                end = TERMINAL.match(text, m.end())
                if not start_known or end is None or (len(end.group()) >= 3 and set(end.group()) == {"."}):
                    continue
                sentence = m.group()
                matches = [(item.group().casefold(), coords(m.start()+item.start(), m.start()+item.end()))
                           for item in re.finditer(WORD, sentence)]
                if len(matches) >= 4 and all(item in trusted_units for item in matches):
                    a = m.start() + len(sentence) - len(sentence.lstrip())
                    sentences[tuple(x[0] for x in matches)].append((coords(a, end.end()), tuple(matches)))

        for kind, matches in (("PARTIAL_PHRASE", phrases), ("R3", sentences)):
            for signature, members in matches.items():
                for (a, a_words), (b, b_words) in combinations(members, 2):
                    add(kind, signature, a, b, a_words, b_words)
        return events, invalid, trusted_units, word_count

    def runs(self, ids):
        start = None
        for i in range(len(ids)+1):
            if i < len(ids) and ids[i] not in self.special:
                if start is None:
                    start = i
            elif start is not None:
                yield start, i
                start = None


def flat(units):
    return tuple(sorted({i for _, coords in units for i in coords}))


def assessment(key, units, real, real_events, trusted):
    _, _, left, right = key
    positions = left + right
    pending = tuple(i for i in positions if real[i] == MASK)
    eot = real.index(EOT) if EOT in real else len(real)
    if any(i >= eot for i in positions):
        return "D", (), (), "OUTSIDE_COMMITTED_EOT"
    if key in real_events:
        return "C", (), (), "ALREADY_FORMED"
    if len(pending) == len(positions):
        return "A", (), (), "ALL_MASK"
    for reference_index in (0, 1):
        coords = (left,right)[reference_index]
        forming = units[1-reference_index]
        if (all(real[i] != MASK for i in coords) and set(units[reference_index]) <= trusted
            and pending and any(real[i] == MASK for i in (right,left)[reference_index])):
            # Word-unit alignment is checked against the actual committed-only view.
            picked = flat(tuple(unit for unit in forming if unit in trusted and all(real[i] != MASK for i in unit[1])))
            if picked:
                return "B", picked, coords, "VISIBLE_FULL_REFERENCE_AND_LEGAL_FORMING_WORD"
    return "D", (), (), "PARTIAL_WITHOUT_LEGAL_REFERENCE_OR_EDIT"
