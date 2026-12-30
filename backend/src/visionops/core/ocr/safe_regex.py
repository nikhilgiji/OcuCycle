"""Guaranteed Linear-Time Thompson NFA Regular Expression Engine for Untrusted OCR Patterns (N01).

Replaces Python's backtracking ``re.fullmatch`` on caller-supplied patterns with a
classic Thompson lockstep NFA simulation guaranteeing worst-case ``O(|S| * |T|)`` time
and ``O(|S|)`` memory with zero external dependencies (pure Apache-2.0 Python).

Supported restricted regular-language subset:
  - Literals & common escapes (``\\d``, ``\\D``, ``\\w``, ``\\W``, ``\\s``, ``\\S``,
    ``\\n``, ``\\r``, ``\\t``, ``\\A``, ``\\Z``, and escaped punctuation)
  - Dot wildcard (``.``, matches any character except ``\\n``)
  - Character classes (``[abc]``, ``[A-Z0-9]``, ``[^...]``, shorthands inside classes)
  - Anchors (``^``, ``$``, ``\\A``, ``\\Z``)
  - Grouping (``(...)``, ``(?:...)``) and alternation (``|``)
  - Quantifiers (``?``, ``*``, ``+``, ``{m}``, ``{m,}``, ``{m,n}``, optional lazy ``?``)

Explicitly rejected non-regular / backtracking constructs:
  - Backreferences (``\\1``..``\\9``, ``(?P=...)``)
  - Lookahead / lookbehind / inline flags / atomic groups (``(?=...)``, ``(?!...)``,
    ``(?<=...)``, ``(?<!...)``, ``(?i)``, ``(?>...)``, etc.)
  - Patterns exceeding strict length, nesting depth, quantifier repeat, or NFA state budgets.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

MAX_REGEX_PATTERN_LEN = 256
MAX_REGEX_TEXT_LEN = 2048
MAX_REGEX_QUANTIFIER = 64
MAX_NFA_STATES = 512
MAX_NFA_STEPS = 250_000
MAX_REGEX_GROUP_DEPTH = 16


class SafeRegexError(ValueError):
    """Raised when an untrusted regex pattern violates linear-time grammar or resource limits."""


# ---- AST nodes ----
@dataclass(frozen=True)
class _EmptyNode:
    pass


@dataclass(frozen=True)
class _AnchorNode:
    kind: str  # "start" | "end"


@dataclass(frozen=True)
class _CharNode:
    pred: Callable[[str], bool]


@dataclass(frozen=True)
class _ConcatNode:
    items: tuple[Any, ...]


@dataclass(frozen=True)
class _AltNode:
    branches: tuple[Any, ...]


@dataclass(frozen=True)
class _QuantNode:
    inner: Any
    min_rep: int
    max_rep: int | None


# ---- Character predicates ----
def _pred_any(ch: str) -> bool:
    return ch != "\n"


def _pred_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _pred_non_digit(ch: str) -> bool:
    return not ("0" <= ch <= "9")


def _pred_word(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _pred_non_word(ch: str) -> bool:
    return not (ch.isalnum() or ch == "_")


def _pred_space(ch: str) -> bool:
    return ch.isspace()


def _pred_non_space(ch: str) -> bool:
    return not ch.isspace()


def _pred_literal(target: str) -> Callable[[str], bool]:
    return lambda ch, t=target: ch == t


def _pred_range(lo: int, hi: int) -> Callable[[str], bool]:
    return lambda ch, a=lo, b=hi: a <= ord(ch) <= b


def _pred_class(preds: tuple[Callable[[str], bool], ...], negated: bool) -> Callable[[str], bool]:
    if negated:
        return lambda ch, ps=preds: not any(p(ch) for p in ps)
    return lambda ch, ps=preds: any(p(ch) for p in ps)


_SHORTHAND_PREDS: dict[str, Callable[[str], bool]] = {
    "d": _pred_digit,
    "D": _pred_non_digit,
    "w": _pred_word,
    "W": _pred_non_word,
    "s": _pred_space,
    "S": _pred_non_space,
}
_CONTROL_ESCAPES: dict[str, str] = {"n": "\n", "r": "\r", "t": "\t"}
_ALLOWED_PUNCT_ESCAPES = frozenset(r".^$*+?{}[]\|()/-:_@#%,;=!'\"~`<> ")


# ---- Recursive-descent parser ----
class _Parser:
    def __init__(self, pattern: str) -> None:
        self.p = pattern
        self.n = len(pattern)
        self.pos = 0
        self.depth = 0

    def parse(self) -> Any:
        node = self._parse_expr()
        if self.pos != self.n:
            raise SafeRegexError(f"Unexpected character {self.p[self.pos]!r} at position {self.pos}")
        return node

    def _peek(self) -> str | None:
        return self.p[self.pos] if self.pos < self.n else None

    def _parse_expr(self) -> Any:
        branches = [self._parse_branch()]
        while self._peek() == "|":
            self.pos += 1
            branches.append(self._parse_branch())
        if len(branches) == 1:
            return branches[0]
        return _AltNode(tuple(branches))

    def _parse_branch(self) -> Any:
        items: list[Any] = []
        while self.pos < self.n and self.p[self.pos] not in "|)":
            items.append(self._parse_piece())
        if not items:
            return _EmptyNode()
        if len(items) == 1:
            return items[0]
        return _ConcatNode(tuple(items))

    def _parse_piece(self) -> Any:
        atom = self._parse_atom()
        ch = self._peek()
        if ch in {"?", "*", "+", "{"}:
            if isinstance(atom, _AnchorNode):
                raise SafeRegexError("Quantifiers cannot be applied to anchors (^, $, \\A, \\Z)")
            min_r, max_r = self._parse_quantifier()
            # Optional lazy '?' suffix has identical boolean fullmatch semantics
            if self._peek() == "?":
                self.pos += 1
            # Reject stacked ungrouped quantifiers (e.g. a**, a++, a*+, a{2}{3})
            if self._peek() in {"?", "*", "+", "{"}:
                raise SafeRegexError(f"Multiple consecutive quantifiers near position {self.pos}")
            return _QuantNode(atom, min_r, max_r)
        return atom

    def _parse_quantifier(self) -> tuple[int, int | None]:
        ch = self.p[self.pos]
        self.pos += 1
        if ch == "?":
            return 0, 1
        if ch == "*":
            return 0, None
        if ch == "+":
            return 1, None
        # '{m}', '{m,}', or '{m,n}'
        start = self.pos
        while self.pos < self.n and self.p[self.pos].isdigit():
            self.pos += 1
        if self.pos == start:
            raise SafeRegexError(f"Invalid quantifier '{{' at position {start - 1}")
        min_r = int(self.p[start : self.pos])
        max_r: int | None = min_r
        if self._peek() == ",":
            self.pos += 1
            m_start = self.pos
            while self.pos < self.n and self.p[self.pos].isdigit():
                self.pos += 1
            if self.pos == m_start:
                max_r = None
            else:
                max_r = int(self.p[m_start : self.pos])
        if self._peek() != "}":
            raise SafeRegexError(f"Unterminated quantifier starting at position {start - 1}")
        self.pos += 1
        if min_r > MAX_REGEX_QUANTIFIER or (max_r is not None and max_r > MAX_REGEX_QUANTIFIER):
            raise SafeRegexError(
                f"Regex quantifier repeat exceeds maximum allowed bound ({MAX_REGEX_QUANTIFIER})"
            )
        if max_r is not None and max_r < min_r:
            raise SafeRegexError(f"Invalid quantifier bounds {{{min_r},{max_r}}}: max < min")
        return min_r, max_r

    def _parse_atom(self) -> Any:
        ch = self.p[self.pos]
        if ch == "(":
            self.pos += 1
            if self._peek() == "?":
                if self.pos + 1 < self.n and self.p[self.pos + 1] == ":":
                    self.pos += 2  # Allow non-capturing group (?:...)
                else:
                    raise SafeRegexError(
                        "Unsupported regex group extension '(?...' — lookarounds, inline flags, "
                        "backreferences, and atomic groups are disabled for linear-time safety"
                    )
            self.depth += 1
            if self.depth > MAX_REGEX_GROUP_DEPTH:
                raise SafeRegexError(f"Regex group nesting exceeds maximum depth ({MAX_REGEX_GROUP_DEPTH})")
            inner = self._parse_expr()
            if self._peek() != ")":
                raise SafeRegexError("Unclosed '(' group in regex pattern")
            self.pos += 1
            self.depth -= 1
            return inner
        if ch == "[":
            return self._parse_char_class()
        if ch == ".":
            self.pos += 1
            return _CharNode(_pred_any)
        if ch == "^":
            self.pos += 1
            return _AnchorNode("start")
        if ch == "$":
            self.pos += 1
            return _AnchorNode("end")
        if ch == "\\":
            return self._parse_escape()
        if ch in {"*", "+", "?", "{"}:
            raise SafeRegexError(f"Nothing to repeat before {ch!r} at position {self.pos}")
        self.pos += 1
        return _CharNode(_pred_literal(ch))

    def _parse_escape(self) -> Any:
        self.pos += 1
        if self.pos >= self.n:
            raise SafeRegexError("Trailing backslash '\\' at end of regex pattern")
        esc = self.p[self.pos]
        self.pos += 1
        if esc in _SHORTHAND_PREDS:
            return _CharNode(_SHORTHAND_PREDS[esc])
        if esc in _CONTROL_ESCAPES:
            return _CharNode(_pred_literal(_CONTROL_ESCAPES[esc]))
        if esc == "A":
            return _AnchorNode("start")
        if esc == "Z":
            return _AnchorNode("end")
        if esc.isdigit():
            raise SafeRegexError(
                f"Backreference '\\{esc}' is disabled in linear-time regex validator"
            )
        if esc in _ALLOWED_PUNCT_ESCAPES:
            return _CharNode(_pred_literal(esc))
        raise SafeRegexError(f"Unsupported escape sequence '\\{esc}' in restricted linear-time regex")

    def _parse_class_item(self) -> tuple[str | None, Callable[[str], bool]]:
        """Return (single_literal_char_or_None, predicate) for one element inside [...]."""
        ch = self.p[self.pos]
        if ch == "\\":
            self.pos += 1
            if self.pos >= self.n:
                raise SafeRegexError("Trailing backslash inside character class [...]")
            esc = self.p[self.pos]
            self.pos += 1
            if esc in _SHORTHAND_PREDS:
                return None, _SHORTHAND_PREDS[esc]
            if esc in _CONTROL_ESCAPES:
                lit = _CONTROL_ESCAPES[esc]
                return lit, _pred_literal(lit)
            if esc.isdigit():
                raise SafeRegexError(f"Backreference '\\{esc}' is not allowed inside character class")
            if esc in _ALLOWED_PUNCT_ESCAPES:
                return esc, _pred_literal(esc)
            raise SafeRegexError(f"Unsupported escape '\\{esc}' inside character class")
        self.pos += 1
        return ch, _pred_literal(ch)

    def _parse_char_class(self) -> _CharNode:
        self.pos += 1  # consume '['
        negated = False
        if self._peek() == "^":
            negated = True
            self.pos += 1
        preds: list[Callable[[str], bool]] = []
        first = True
        while self.pos < self.n:
            if self.p[self.pos] == "]" and not first:
                self.pos += 1
                if not preds:
                    raise SafeRegexError("Empty character class '[]'")
                return _CharNode(_pred_class(tuple(preds), negated))
            first = False
            lit1, pred1 = self._parse_class_item()
            if self._peek() == "-" and (self.pos + 1 < self.n) and self.p[self.pos + 1] != "]":
                if lit1 is None:
                    raise SafeRegexError("Invalid range starting with character-class shorthand")
                self.pos += 1  # consume '-'
                lit2, _ = self._parse_class_item()
                if lit2 is None:
                    raise SafeRegexError("Invalid range ending with character-class shorthand")
                lo, hi = ord(lit1), ord(lit2)
                if lo > hi:
                    raise SafeRegexError(f"Reversed character range '{lit1}-{lit2}'")
                preds.append(_pred_range(lo, hi))
            else:
                preds.append(pred1)
        raise SafeRegexError("Unterminated character class '[' in regex pattern")


# ---- Thompson NFA Compiler & Lockstep Simulator ----
_OP_MATCH = 0
_OP_EPS = 1
_OP_SPLIT = 2
_OP_CHAR = 3
_OP_ANCHOR_START = 4
_OP_ANCHOR_END = 5


@dataclass
class _NfaState:
    op: int
    out1: int = -1
    out2: int = -1
    pred: Callable[[str], bool] | None = None


class SafeLinearRegex:
    """Compiled Thompson NFA guaranteeing ``O(|S| * |T|)`` worst-case fullmatch execution."""

    def __init__(self, pattern: str) -> None:
        if not isinstance(pattern, str) or not pattern:
            raise SafeRegexError("Regex pattern must be a non-empty string.")
        if len(pattern) > MAX_REGEX_PATTERN_LEN:
            raise SafeRegexError(
                f"Regex pattern length ({len(pattern)}) exceeds maximum ({MAX_REGEX_PATTERN_LEN})."
            )
        self.pattern = pattern
        ast = _Parser(pattern).parse()

        self._states: list[_NfaState] = []
        start, outs = self._compile(ast)
        match_id = self._emit(_NfaState(_OP_MATCH))
        self._patch(outs, match_id)
        self._start = start
        self._match = match_id

    @property
    def state_count(self) -> int:
        return len(self._states)

    def _emit(self, state: _NfaState) -> int:
        if len(self._states) >= MAX_NFA_STATES:
            raise SafeRegexError(
                f"Regex pattern exceeds maximum NFA state complexity ({MAX_NFA_STATES} states)."
            )
        idx = len(self._states)
        self._states.append(state)
        return idx

    def _patch(self, outs: list[tuple[int, int]], target: int) -> None:
        for sid, slot in outs:
            if slot == 1:
                self._states[sid].out1 = target
            else:
                self._states[sid].out2 = target

    def _compile(self, node: Any) -> tuple[int, list[tuple[int, int]]]:
        if isinstance(node, _EmptyNode):
            s = self._emit(_NfaState(_OP_EPS))
            return s, [(s, 1)]
        if isinstance(node, _AnchorNode):
            op = _OP_ANCHOR_START if node.kind == "start" else _OP_ANCHOR_END
            s = self._emit(_NfaState(op))
            return s, [(s, 1)]
        if isinstance(node, _CharNode):
            s = self._emit(_NfaState(_OP_CHAR, pred=node.pred))
            return s, [(s, 1)]
        if isinstance(node, _ConcatNode):
            if not node.items:
                s = self._emit(_NfaState(_OP_EPS))
                return s, [(s, 1)]
            start, outs = self._compile(node.items[0])
            for item in node.items[1:]:
                s2, outs2 = self._compile(item)
                self._patch(outs, s2)
                outs = outs2
            return start, outs
        if isinstance(node, _AltNode):
            cur_s, all_outs = self._compile(node.branches[0])
            for br in node.branches[1:]:
                bs, bouts = self._compile(br)
                sp = self._emit(_NfaState(_OP_SPLIT, out1=cur_s, out2=bs))
                cur_s = sp
                all_outs.extend(bouts)
            return cur_s, all_outs
        if isinstance(node, _QuantNode):
            fragments: list[tuple[int, list[tuple[int, int]]]] = []
            for _ in range(node.min_rep):
                fragments.append(self._compile(node.inner))
            if node.max_rep is None:
                # Zero-or-more Kleene closure
                bs, bouts = self._compile(node.inner)
                sp = self._emit(_NfaState(_OP_SPLIT, out1=bs))
                self._patch(bouts, sp)
                fragments.append((sp, [(sp, 2)]))
            else:
                for _ in range(node.max_rep - node.min_rep):
                    bs, bouts = self._compile(node.inner)
                    sp = self._emit(_NfaState(_OP_SPLIT, out1=bs))
                    fragments.append((sp, bouts + [(sp, 2)]))
            if not fragments:
                s = self._emit(_NfaState(_OP_EPS))
                return s, [(s, 1)]
            start, outs = fragments[0]
            for fs, fouts in fragments[1:]:
                self._patch(outs, fs)
                outs = fouts
            return start, outs
        raise SafeRegexError(f"Unsupported regex AST node: {type(node).__name__}")

    def fullmatch(self, text: str, *, max_text_len: int = MAX_REGEX_TEXT_LEN) -> bool:
        """Execute non-backtracking Thompson NFA fullmatch against ``text``."""
        if not isinstance(text, str):
            text = str(text)
        n = len(text)
        if n > max_text_len:
            raise SafeRegexError(f"Input text length ({n}) exceeds maximum ({max_text_len}).")

        states = self._states
        seen = [0] * len(states)
        gen = 0
        steps = 0

        def _closure(seeds: list[int], pos: int) -> list[int]:
            nonlocal gen, steps
            gen += 1
            stack = list(seeds)
            active: list[int] = []
            while stack:
                sid = stack.pop()
                if seen[sid] == gen:
                    continue
                seen[sid] = gen
                steps += 1
                if steps > MAX_NFA_STEPS:
                    raise SafeRegexError(
                        f"Regex execution exceeded maximum NFA step budget ({MAX_NFA_STEPS})."
                    )
                st = states[sid]
                op = st.op
                if op == _OP_EPS:
                    stack.append(st.out1)
                elif op == _OP_SPLIT:
                    stack.append(st.out2)
                    stack.append(st.out1)
                elif op == _OP_ANCHOR_START:
                    if pos == 0:
                        stack.append(st.out1)
                elif op == _OP_ANCHOR_END:
                    if pos == n:
                        stack.append(st.out1)
                else:
                    active.append(sid)
            return active

        current = _closure([self._start], 0)
        for pos, ch in enumerate(text):
            next_seeds: list[int] = []
            for sid in current:
                st = states[sid]
                if st.op == _OP_CHAR and st.pred is not None and st.pred(ch):
                    next_seeds.append(st.out1)
            if not next_seeds:
                return False
            current = _closure(next_seeds, pos + 1)
        return self._match in current


def compile_safe_regex(pattern: str) -> SafeLinearRegex:
    """Compile an untrusted OCR regex pattern into a guaranteed linear-time NFA."""
    return SafeLinearRegex(pattern)
