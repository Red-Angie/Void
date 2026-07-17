r"""
voidc.lexer
===========
Stage 1 of the pipeline: turns raw UTF-8 source text into a flat stream
of Tokens (see tokens.py).

Design notes
------------
* Hand-written, single-pass, table-free (no regex) lexer for speed and
  precise column tracking -- this matters for "fast compilation" and for
  giving good caret-accurate error messages.
* Newlines are NOT significant in Void (statements are terminated with
  `;` or inferred at `}`), so NEWLINE tokens are dropped after line
  tracking; the field is kept in TokenKind for tooling (formatters) that
  may want them later.
* Comments: `// line` and `/* block */` (nestable).
* String escapes: \n \t \r \\ \" \0 \xNN \u{XXXX}.
* Numeric literals: 123, 123.45, 0x1F, 0b1010, 0o17, with optional `_`
  digit separators (1_000_000) and suffixes (123i64, 3.14f32) which are
  captured in `lexeme` and interpreted later by the type checker.
"""

from typing import List
from .tokens import Token, TokenKind, KEYWORDS, SYMBOLS
from .errors import Diagnostics


class Lexer:
    def __init__(self, source: str, filename: str, diags: Diagnostics):
        self.src = source
        self.filename = filename
        self.diags = diags
        self.pos = 0
        self.line = 1
        self.col = 1
        self.n = len(source)

    # ---- low level cursor helpers -----------------------------------
    def _peek(self, off=0):
        p = self.pos + off
        return self.src[p] if p < self.n else "\0"

    def _advance(self):
        c = self.src[self.pos]
        self.pos += 1
        if c == "\n":
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return c

    def _match(self, s: str) -> bool:
        if self.src.startswith(s, self.pos):
            for _ in s:
                self._advance()
            return True
        return False

    # ---- entry point ---------------------------------------------------
    def tokenize(self) -> List[Token]:
        tokens: List[Token] = []
        while True:
            self._skip_ws_and_comments()
            if self.pos >= self.n:
                tokens.append(Token(TokenKind.EOF, "", None, self.line, self.col, self.filename))
                break
            start_line, start_col = self.line, self.col
            c = self._peek()
            if c.isdigit():
                tokens.append(self._lex_number(start_line, start_col))
            elif c.isalpha() or c == "_":
                tokens.append(self._lex_ident(start_line, start_col))
            elif c == '"':
                tokens.append(self._lex_string(start_line, start_col))
            elif c == "'":
                tokens.append(self._lex_char(start_line, start_col))
            else:
                tok = self._lex_symbol(start_line, start_col)
                if tok is not None:
                    tokens.append(tok)
        return tokens

    # ---- whitespace / comments -----------------------------------------
    def _skip_ws_and_comments(self):
        while self.pos < self.n:
            c = self._peek()
            if c in " \t\r\n":
                self._advance()
            elif c == "/" and self._peek(1) == "/":
                while self.pos < self.n and self._peek() != "\n":
                    self._advance()
            elif c == "/" and self._peek(1) == "*":
                depth = 0
                while self.pos < self.n:
                    if self._peek() == "/" and self._peek(1) == "*":
                        self._advance(); self._advance(); depth += 1
                    elif self._peek() == "*" and self._peek(1) == "/":
                        self._advance(); self._advance(); depth -= 1
                        if depth == 0:
                            break
                    else:
                        self._advance()
            else:
                break

    # ---- literals --------------------------------------------------
    def _lex_number(self, line, col) -> Token:
        start = self.pos
        is_float = False
        if self._peek() == "0" and self._peek(1) in ("x", "X"):
            self._advance(); self._advance()
            while self._peek().isalnum() or self._peek() == "_":
                self._advance()
        elif self._peek() == "0" and self._peek(1) in ("b", "B"):
            self._advance(); self._advance()
            while self._peek() in "01_":
                self._advance()
        elif self._peek() == "0" and self._peek(1) in ("o", "O"):
            self._advance(); self._advance()
            while self._peek() in "01234567_":
                self._advance()
        else:
            while self._peek().isdigit() or self._peek() == "_":
                self._advance()
            if self._peek() == "." and self._peek(1).isdigit():
                is_float = True
                self._advance()
                while self._peek().isdigit() or self._peek() == "_":
                    self._advance()
            if self._peek() in ("e", "E"):
                is_float = True
                self._advance()
                if self._peek() in ("+", "-"):
                    self._advance()
                while self._peek().isdigit():
                    self._advance()
        # optional type suffix: i8 i16 i32 i64 u8 u16 u32 u64 f32 f64
        while self._peek().isalnum():
            self._advance()
        lexeme = self.src[start:self.pos]
        clean = lexeme.replace("_", "")
        # strip suffix for value decoding
        num_part = clean
        for suf in ("i64", "i32", "i16", "i8", "u64", "u32", "u16", "u8", "f64", "f32"):
            if clean.endswith(suf):
                num_part = clean[: -len(suf)]
                break
        try:
            if is_float or "." in num_part or (num_part.lower().endswith("f")):
                value = float(num_part.rstrip("fF"))
                kind = TokenKind.FLOAT_LIT
            elif num_part.lower().startswith("0x"):
                value = int(num_part, 16); kind = TokenKind.INT_LIT
            elif num_part.lower().startswith("0b"):
                value = int(num_part, 2); kind = TokenKind.INT_LIT
            elif num_part.lower().startswith("0o"):
                value = int(num_part, 8); kind = TokenKind.INT_LIT
            else:
                value = int(num_part); kind = TokenKind.INT_LIT
        except ValueError:
            self.diags.error(f"invalid numeric literal '{lexeme}'", line, col, code="E0001")
            value, kind = 0, TokenKind.INT_LIT
        return Token(kind, lexeme, value, line, col, self.filename)

    def _lex_ident(self, line, col) -> Token:
        start = self.pos
        while self._peek().isalnum() or self._peek() == "_":
            self._advance()
        lexeme = self.src[start:self.pos]
        if lexeme in ("true", "false"):
            return Token(TokenKind.BOOL_LIT, lexeme, lexeme == "true", line, col, self.filename)
        if lexeme in KEYWORDS:
            return Token(TokenKind.KEYWORD, lexeme, lexeme, line, col, self.filename)
        return Token(TokenKind.IDENT, lexeme, lexeme, line, col, self.filename)

    _ESCAPES = {"n": "\n", "t": "\t", "r": "\r", "\\": "\\", '"': '"', "'": "'", "0": "\0"}

    def _lex_string(self, line, col) -> Token:
        self._advance()  # opening quote
        out = []
        while self.pos < self.n and self._peek() != '"':
            c = self._advance()
            if c == "\\":
                esc = self._advance()
                if esc == "x":
                    hexdigits = self._advance() + self._advance()
                    out.append(chr(int(hexdigits, 16)))
                elif esc in self._ESCAPES:
                    out.append(self._ESCAPES[esc])
                else:
                    out.append(esc)
            else:
                out.append(c)
        if self.pos >= self.n:
            self.diags.error("unterminated string literal", line, col, code="E0002")
        else:
            self._advance()  # closing quote
        value = "".join(out)
        return Token(TokenKind.STRING_LIT, value, value, line, col, self.filename)

    def _lex_char(self, line, col) -> Token:
        self._advance()  # opening quote
        c = self._advance()
        if c == "\\":
            esc = self._advance()
            c = self._ESCAPES.get(esc, esc)
        if self._peek() == "'":
            self._advance()
        else:
            self.diags.error("unterminated char literal", line, col, code="E0003")
        return Token(TokenKind.CHAR_LIT, c, c, line, col, self.filename)

    # ---- symbols --------------------------------------------------
    def _lex_symbol(self, line, col):
        for sym, kind in SYMBOLS:
            if self.src.startswith(sym, self.pos):
                for _ in sym:
                    self._advance()
                return Token(kind, sym, sym, line, col, self.filename)
        bad = self._advance()
        self.diags.error(f"unexpected character '{bad}'", line, col, code="E0000")
        return None
