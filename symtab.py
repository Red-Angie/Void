"""
voidc.symtab
============
Symbol table used by the Semantic Analyzer. Implements classic lexical
(block) scoping via a linked chain of `Scope` frames -- each `{ }` block,
function body, and the top-level module gets its own scope.

A `Symbol` records everything later stages need: its declared/inferred
type, whether it's mutable, and its "kind" (var, const, fn, param, type,
field...) which drives different validation rules (e.g. assigning to a
`const` or a non-`mut` `let` is an error).
"""

from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional, Dict, List, Any


class SymbolKind(Enum):
    VAR = auto()
    CONST = auto()
    PARAM = auto()
    FUNCTION = auto()
    STRUCT = auto()
    CLASS = auto()
    ENUM = auto()
    UNION = auto()
    TRAIT = auto()
    MODULE = auto()
    GENERIC_PARAM = auto()


@dataclass
class Symbol:
    name: str
    kind: SymbolKind
    type: Any = None            # types.Type (resolved) once known
    mutable: bool = False
    node: Any = None            # originating AST node
    initialized: bool = True


class Scope:
    def __init__(self, parent: Optional["Scope"] = None, name: str = ""):
        self.parent = parent
        self.name = name
        self.symbols: Dict[str, Symbol] = {}
        self.children: List["Scope"] = []

    def declare(self, sym: Symbol) -> bool:
        """Returns False if `sym.name` is already declared *in this scope*
        (shadowing an outer scope is allowed, redeclaring in the same
        block is not)."""
        if sym.name in self.symbols:
            return False
        self.symbols[sym.name] = sym
        return True

    def lookup(self, name: str) -> Optional[Symbol]:
        scope = self
        while scope is not None:
            if name in scope.symbols:
                return scope.symbols[name]
            scope = scope.parent
        return None

    def lookup_local(self, name: str) -> Optional[Symbol]:
        return self.symbols.get(name)

    def child(self, name: str = "") -> "Scope":
        s = Scope(self, name)
        self.children.append(s)
        return s


class SymbolTable:
    """Owns the global scope plus a per-type registry for struct/class/enum
    declarations, so the type checker can resolve `NamedType("Point")`
    to its field list without re-walking the AST."""

    def __init__(self):
        self.global_scope = Scope(None, "global")
        self.type_decls: Dict[str, Any] = {}     # name -> StructDecl/ClassDecl/EnumDecl/...
        self.functions: Dict[str, List[Any]] = {}  # name -> [FnDecl,...] (overload set)
        self.traits: Dict[str, Any] = {}

    def register_type(self, name: str, decl: Any):
        self.type_decls[name] = decl

    def register_function(self, name: str, decl: Any):
        self.functions.setdefault(name, []).append(decl)
