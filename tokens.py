"""
voidc.tokens
============
Defines every lexical token kind recognized by the Void lexer, plus the
`Token` datatype that flows from the Lexer into the Parser.

A Token carries:
    kind      - one of the TokenKind enum values below
    lexeme    - the exact source text that produced the token
    value     - a decoded literal value (int/float/str/bool) or None
    line/col  - 1-based source position, used for diagnostics
    file      - source file name (for multi-file error reporting)
"""

from enum import Enum, auto
from dataclasses import dataclass
from typing import Any, Optional


class TokenKind(Enum):
    # Literals
    INT_LIT = auto()
    FLOAT_LIT = auto()
    STRING_LIT = auto()
    CHAR_LIT = auto()
    BOOL_LIT = auto()

    # Identifiers & keywords
    IDENT = auto()
    KEYWORD = auto()

    # Punctuation
    LPAREN = auto()      # (
    RPAREN = auto()      # )
    LBRACE = auto()      # {
    RBRACE = auto()      # }
    LBRACKET = auto()    # [
    RBRACKET = auto()    # ]
    COMMA = auto()        # ,
    SEMI = auto()          # ;
    COLON = auto()        # :
    DOUBLE_COLON = auto()  # ::
    ARROW = auto()         # ->
    FAT_ARROW = auto()     # =>
    DOT = auto()           # .
    DOTDOT = auto()        # ..
    QUESTION = auto()      # ?
    AT = auto()            # @  (attributes/annotations)

    # Operators
    PLUS = auto(); MINUS = auto(); STAR = auto(); SLASH = auto(); PERCENT = auto()
    PLUS_EQ = auto(); MINUS_EQ = auto(); STAR_EQ = auto(); SLASH_EQ = auto(); PERCENT_EQ = auto()
    ASSIGN = auto()
    EQ = auto(); NEQ = auto(); LT = auto(); GT = auto(); LE = auto(); GE = auto()
    AND_AND = auto(); OR_OR = auto(); NOT = auto()
    AMP = auto(); PIPE = auto(); CARET = auto(); TILDE = auto()
    SHL = auto(); SHR = auto()
    AMP_EQ = auto(); PIPE_EQ = auto(); CARET_EQ = auto(); SHL_EQ = auto(); SHR_EQ = auto()
    INCR = auto(); DECR = auto()

    NEWLINE = auto()
    EOF = auto()


KEYWORDS = {
    "let", "const", "mut", "fn", "return", "if", "else", "while", "do",
    "for", "foreach", "in", "break", "continue", "switch", "match", "case",
    "default", "struct", "enum", "union", "trait", "impl", "interface",
    "class", "extends", "implements", "virtual", "override", "abstract",
    "static", "public", "private", "protected", "module", "import",
    "export", "namespace", "true", "false", "null", "void", "int",
    "float", "double", "bool", "char", "string", "byte", "as", "new",
    "delete", "sizeof", "typeof", "this", "self", "super", "async",
    "await", "spawn", "thread", "channel", "mutex", "macro", "attribute",
    "unsafe", "ref", "ptr", "as_ref", "where", "generic",
}

# Multi-character punctuation must be tried longest-match-first in the lexer.
SYMBOLS = [
    ("::", TokenKind.DOUBLE_COLON), ("->", TokenKind.ARROW), ("=>", TokenKind.FAT_ARROW),
    ("==", TokenKind.EQ), ("!=", TokenKind.NEQ), ("<=", TokenKind.LE), (">=", TokenKind.GE),
    ("&&", TokenKind.AND_AND), ("||", TokenKind.OR_OR),
    ("<<=", TokenKind.SHL_EQ), (">>=", TokenKind.SHR_EQ),
    ("<<", TokenKind.SHL), (">>", TokenKind.SHR),
    ("+=", TokenKind.PLUS_EQ), ("-=", TokenKind.MINUS_EQ), ("*=", TokenKind.STAR_EQ),
    ("/=", TokenKind.SLASH_EQ), ("%=", TokenKind.PERCENT_EQ),
    ("&=", TokenKind.AMP_EQ), ("|=", TokenKind.PIPE_EQ), ("^=", TokenKind.CARET_EQ),
    ("++", TokenKind.INCR), ("--", TokenKind.DECR),
    ("..", TokenKind.DOTDOT),
    ("(", TokenKind.LPAREN), (")", TokenKind.RPAREN),
    ("{", TokenKind.LBRACE), ("}", TokenKind.RBRACE),
    ("[", TokenKind.LBRACKET), ("]", TokenKind.RBRACKET),
    (",", TokenKind.COMMA), (";", TokenKind.SEMI), (":", TokenKind.COLON),
    (".", TokenKind.DOT), ("?", TokenKind.QUESTION), ("@", TokenKind.AT),
    ("+", TokenKind.PLUS), ("-", TokenKind.MINUS), ("*", TokenKind.STAR),
    ("/", TokenKind.SLASH), ("%", TokenKind.PERCENT),
    ("=", TokenKind.ASSIGN), ("<", TokenKind.LT), (">", TokenKind.GT),
    ("!", TokenKind.NOT), ("&", TokenKind.AMP), ("|", TokenKind.PIPE),
    ("^", TokenKind.CARET), ("~", TokenKind.TILDE),
]


@dataclass
class Token:
    kind: TokenKind
    lexeme: str
    value: Optional[Any]
    line: int
    col: int
    file: str = "<input>"

    def __repr__(self):
        return f"Token({self.kind.name}, {self.lexeme!r}, {self.value!r}, {self.line}:{self.col})"
