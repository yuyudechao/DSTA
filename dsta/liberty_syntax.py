"""Liberty syntax used by the ASAP7 timing-table reader."""
import gzip
import itertools
import re
from dataclasses import dataclass
from pathlib import Path

# Scan plain runs inside quoted LUT rows in C-backed regex operations.
QUOTED = r'"[^"\\]*(?:\\.[^"\\]*)*"'
BRACES = re.compile(QUOTED+r'|[{}]', re.S)
PARENS = re.compile(QUOTED+r'|\\.|[()"]', re.S)
ATTRIBUTE_END = re.compile(QUOTED+r'|\\.|[;"\n]', re.S)
COMMENTS = re.compile(r'"(?:\\.|[^"\\])*"|/\*.*?\*/|//[^\n]*', re.S)
ENTRY = re.compile(r'\s*([\w]+)\s*([:(])')


def clean(text):
    return COMMENTS.sub(lambda m: m[0] if m[0].startswith('"') else ' ', text)


def unquote(text):
    text = text.strip()
    return text[1:-1] if text.startswith('"') and text.endswith('"') else text


@dataclass
class Group:
    kind: str
    args: str
    body: str


def entries(text):
    """Yield immediate attributes/groups, skipping nested LUT bodies intact."""
    pos = 0
    while pos < len(text):
        m = ENTRY.match(text, pos)
        if not m:
            if text[pos:].strip():
                raise ValueError('Unsupported Liberty syntax: ' + text[pos:pos + 100])
            break
        key, op = m.groups()
        pos = m.end()
        # Liberty strings may contain both parentheses and semicolons.
        start = pos
        level = 1
        tokens = PARENS if op=='(' else ATTRIBUTE_END
        for token in tokens.finditer(text,pos):
            c = token[0]
            if c=='"':
                raise ValueError('Unterminated Liberty string in ' + key)
            if c=='(':
                level += 1
            elif c==')':
                level -= 1
                if level==0:
                    break
            elif c==';' or (c=='\n' and ENTRY.match(text,token.start())):
                # Some SEQ libraries delimit a simple attribute by a newline.
                break
        else:
            raise ValueError('Unterminated Liberty entry ' + key)
        pos = token.start()
        value = text[start:pos].strip()
        pos += 1
        if op == ':':
            yield key, unquote(value)
            continue
        while pos < len(text) and text[pos].isspace():
            pos += 1
        if text[pos] == ';':
            pos += 1
            yield key, ('complex', value)
            continue
        if text[pos] != '{':
            raise ValueError('Expected group body for ' + key)
        depth = 1
        start = pos + 1
        for brace in BRACES.finditer(text, start):
            if brace[0] == '{':
                depth += 1
            elif brace[0] == '}':
                depth -= 1
            if depth == 0:
                yield key, Group(key, value, text[start:brace.start()])
                pos = brace.end()
                break
        else:
            raise ValueError('Unterminated group ' + key)


def attributes(items):
    return {k: v for k, v in items if isinstance(v, str)}


def boolean_key(expression):
    """Canonical truth table; fail closed for unsupported Liberty expressions."""
    if expression is None:
        return None
    token_re = re.compile(r'\s*([A-Za-z_][\w\[\]]*|[01]|[!~\'&*|+^()])')
    tokens = []
    pos = 0
    while pos < len(expression.rstrip()):
        m = token_re.match(expression, pos)
        if not m:
            raise ValueError('Unsupported Boolean expression: ' + expression)
        tokens.append(m[1])
        pos = m.end()
    cursor = 0

    def atom():
        nonlocal cursor
        t = tokens[cursor]
        cursor += 1
        if t in ('!', '~'):
            node = ('not', atom())
        elif t == '(':
            node = expr(0)
            if cursor >= len(tokens) or tokens[cursor] != ')':
                raise ValueError('Unbalanced Boolean expression')
            cursor += 1
        elif re.fullmatch(r'[A-Za-z_][\w\[\]]*|[01]', t):
            node = ('var', t)
        else:
            raise ValueError('Invalid Boolean atom ' + t)
        while cursor < len(tokens) and tokens[cursor] == "'":
            cursor += 1
            node = ('not', node)
        return node

    precedence = {'|': 1, '+': 1, '^': 2, '&': 3, '*': 3}

    def expr(minimum):
        nonlocal cursor
        node = atom()
        while cursor < len(tokens) and tokens[cursor] in precedence and precedence[tokens[cursor]] >= minimum:
            op = tokens[cursor]
            cursor += 1
            node = (op, node, expr(precedence[op] + 1))
        return node

    tree = expr(0)
    if cursor != len(tokens):
        raise ValueError('Unconsumed Boolean tokens: ' + expression)
    names = sorted(set(t for t in tokens if re.match(r'[A-Za-z_]', t)))
    if len(names) > 12:
        raise ValueError('Truth table exceeds bounded cell support')

    def evaluate(node, values):
        op = node[0]
        if op == 'var':
            return bool(int(node[1])) if node[1] in ('0', '1') else values[node[1]]
        if op == 'not':
            return not evaluate(node[1], values)
        a, b = evaluate(node[1], values), evaluate(node[2], values)
        return (a and b) if op in ('&', '*') else (a or b) if op in ('|', '+') else a != b
    truth = ''.join('1' if evaluate(tree, dict(zip(names, bits))) else '0'
                    for bits in itertools.product((False, True), repeat=len(names)))
    return {'variables': names, 'truth_table': truth}


def read_liberty(path):
    path = Path(path)
    if path.suffix == '.gz':
        with gzip.open(path, 'rt') as stream:
            return stream.read()
    return path.read_text()
