"""
voidc.types (now voidc/vtypes.py)
===========
The internal *semantic* type representation, distinct from `ast_nodes.TypeExpr`
(which is just parsed syntax). The Type Checker resolves every TypeExpr into
one of these `Type` instances, and it's these objects that get compared for
compatibility, unified for inference, and used to decide C codegen layout.

Type kinds
----------
* Primitive   : int, i8..i64, u8..u64, float(f32), double(f64), bool, char, byte, string, void
* Pointer     : *T
* Reference   : &T   (non-null, borrowed -- compiles to a C pointer but is
                       checked to never be re-assigned to null)
* ArrayType   : [N]T (fixed size, stack-allocatable) or []T (dynamic slice)
* TupleType   : (T1, T2, ...)
* FuncType    : fn(T1,T2)->R
* NamedType   : struct/class/enum/union/trait/generic-param, with optional
                type arguments (List<int>, Result<T,E>, ...)
* Unknown     : placeholder during inference, resolved by `unify()`
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple


class Type:
    def key(self) -> str:
        raise NotImplementedError

    def __eq__(self, other):
        return isinstance(other, Type) and self.key() == other.key()

    def __hash__(self):
        return hash(self.key())

    def __repr__(self):
        return self.key()


@dataclass(eq=False)
class Primitive(Type):
    name: str   # "int","i8","i16","i32","i64","u8","u16","u32","u64","f32","f64","bool","char","byte","string","void"

    def key(self):
        return self.name


@dataclass(eq=False)
class Pointer(Type):
    inner: Type

    def key(self):
        return f"*{self.inner.key()}"


@dataclass(eq=False)
class Reference(Type):
    inner: Type

    def key(self):
        return f"&{self.inner.key()}"


@dataclass(eq=False)
class ArrayType(Type):
    elem: Type
    size: Optional[int] = None   # None => dynamic slice/vector

    def key(self):
        return f"[{self.size if self.size is not None else ''}]{self.elem.key()}"


@dataclass(eq=False)
class TupleType(Type):
    elems: Tuple[Type, ...]

    def key(self):
        return "(" + ",".join(e.key() for e in self.elems) + ")"


@dataclass(eq=False)
class FuncType(Type):
    params: Tuple[Type, ...]
    ret: Type

    def key(self):
        return "fn(" + ",".join(p.key() for p in self.params) + f")->{self.ret.key()}"


@dataclass(eq=False)
class NamedType(Type):
    name: str
    args: Tuple[Type, ...] = ()

    def key(self):
        if self.args:
            return f"{self.name}<{','.join(a.key() for a in self.args)}>"
        return self.name


@dataclass(eq=False)
class OptionalType(Type):
    inner: Type

    def key(self):
        return f"{self.inner.key()}?"


@dataclass(eq=False)
class UnknownType(Type):
    id: int

    def key(self):
        return f"?{self.id}"


# ---- well known primitive singletons -------------------------------------
T_INT = Primitive("int")     # alias for i32
T_I8, T_I16, T_I32, T_I64 = Primitive("i8"), Primitive("i16"), Primitive("i32"), Primitive("i64")
T_U8, T_U16, T_U32, T_U64 = Primitive("u8"), Primitive("u16"), Primitive("u32"), Primitive("u64")
T_F32, T_F64 = Primitive("f32"), Primitive("f64")
T_FLOAT = T_F32
T_DOUBLE = T_F64
T_BOOL = Primitive("bool")
T_CHAR = Primitive("char")
T_BYTE = Primitive("byte")
T_STRING = Primitive("string")
T_VOID = Primitive("void")

INTEGER_TYPES = {"int", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "byte"}
FLOAT_TYPES = {"f32", "f64", "float", "double"}
NUMERIC_TYPES = INTEGER_TYPES | FLOAT_TYPES


def is_numeric(t: Type) -> bool:
    return isinstance(t, Primitive) and t.name in NUMERIC_TYPES


def is_integer(t: Type) -> bool:
    return isinstance(t, Primitive) and t.name in INTEGER_TYPES


class TypeInference:
    """A tiny Hindley-Milner-*flavoured* unifier used for `let` type
    inference and generic-argument inference at call sites. It is
    intentionally simple (no let-polymorphism / higher-rank types) --
    Void infers *local* types, and requires explicit annotations on
    function signatures, similar to Go/Zig rather than full ML inference.
    """

    def __init__(self):
        self._next_id = 0
        self.subst: Dict[int, Type] = {}

    def fresh(self) -> UnknownType:
        self._next_id += 1
        return UnknownType(self._next_id)

    def resolve(self, t: Type) -> Type:
        while isinstance(t, UnknownType) and t.id in self.subst:
            t = self.subst[t.id]
        return t

    def unify(self, a: Type, b: Type) -> bool:
        a, b = self.resolve(a), self.resolve(b)
        if isinstance(a, UnknownType):
            self.subst[a.id] = b
            return True
        if isinstance(b, UnknownType):
            self.subst[b.id] = a
            return True
        if isinstance(a, Primitive) and isinstance(b, Primitive):
            return a.name == b.name or (is_numeric(a) and is_numeric(b))
        if isinstance(a, Pointer) and isinstance(b, Pointer):
            return self.unify(a.inner, b.inner)
        if isinstance(a, Reference) and isinstance(b, Reference):
            return self.unify(a.inner, b.inner)
        if isinstance(a, ArrayType) and isinstance(b, ArrayType):
            return self.unify(a.elem, b.elem)
        if isinstance(a, NamedType) and isinstance(b, NamedType):
            if a.name != b.name or len(a.args) != len(b.args):
                return False
            return all(self.unify(x, y) for x, y in zip(a.args, b.args))
        if isinstance(a, TupleType) and isinstance(b, TupleType):
            if len(a.elems) != len(b.elems):
                return False
            return all(self.unify(x, y) for x, y in zip(a.elems, b.elems))
        return a.key() == b.key()