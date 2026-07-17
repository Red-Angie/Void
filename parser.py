"""
voidc.parser
============
Stage 2: recursive-descent parser for statements/declarations, combined
with a Pratt (precedence-climbing) parser for expressions.

Grammar (EBNF-ish, informal)
-----------------------------
program      := import* decl*
decl         := fn_decl | struct_decl | class_decl | enum_decl | union_decl
              | trait_decl | impl_block | module_decl | var_decl ';'
fn_decl      := attrs? vis? 'static'? 'fn' IDENT generics? '(' params ')'
                ('->' type)? (block | ';')
struct_decl  := vis? 'struct' IDENT generics? (':' IDENT (',' IDENT)*)? '{' member* '}'
class_decl   := vis? 'abstract'? 'class' IDENT generics?
                ('extends' IDENT)? ('implements' IDENT (',' IDENT)*)? '{' member* '}'
enum_decl    := vis? 'enum' IDENT generics? '{' variant (',' variant)* ','? '}'
stmt         := var_decl | if_stmt | while_stmt | do_while_stmt | for_stmt
              | foreach_stmt | switch_stmt | return_stmt | break_stmt
              | continue_stmt | block | expr_stmt
expr         := assignment
assignment   := ternary (('=' | '+=' | ...) assignment)?
ternary      := logic_or ('?' expr ':' expr)?
...precedence climbs down through || && | ^ & == != < > <= >= << >> + - * / % ...
unary        := ('!' | '-' | '~' | '&' | '*' | '++' | '--')? postfix
postfix      := primary ( '(' args ')' | '[' expr ']' | '.' IDENT | '++' | '--' )*
primary      := INT | FLOAT | STRING | CHAR | 'true' | 'false' | 'null'
              | IDENT | '(' expr ')' | array_lit | struct_lit | lambda | match_expr

This parser is hand-written (no parser-generator dependency) which keeps
the bootstrap compiler dependency-free and makes error recovery and
custom diagnostics straightforward.
"""

from typing import List, Optional
from .tokens import Token, TokenKind
from .errors import Diagnostics
from . import ast_nodes as A


class Parser:
    def __init__(self, tokens: List[Token], diags: Diagnostics):
        self.toks = tokens
        self.pos = 0
        self.diags = diags

    # ---- token stream helpers -----------------------------------------
    def _cur(self) -> Token:
        return self.toks[self.pos]

    def _peek(self, off=1) -> Token:
        p = self.pos + off
        return self.toks[p] if p < len(self.toks) else self.toks[-1]

    def _at_end(self) -> bool:
        return self._cur().kind == TokenKind.EOF

    def _advance(self) -> Token:
        t = self.toks[self.pos]
        if not self._at_end():
            self.pos += 1
        return t

    def _check(self, kind, lexeme=None) -> bool:
        t = self._cur()
        if t.kind != kind:
            return False
        if lexeme is not None and t.lexeme != lexeme:
            return False
        return True

    def _check_kw(self, kw: str) -> bool:
        return self._check(TokenKind.KEYWORD, kw)

    def _match(self, kind, lexeme=None) -> bool:
        if self._check(kind, lexeme):
            self._advance()
            return True
        return False

    def _match_kw(self, kw: str) -> bool:
        return self._match(TokenKind.KEYWORD, kw)

    def _expect(self, kind, lexeme=None, msg=None) -> Token:
        if self._check(kind, lexeme):
            return self._advance()
        t = self._cur()
        expected = msg or f"{lexeme or kind.name}"
        self.diags.error(f"expected {expected} but found '{t.lexeme}'", t.line, t.col, code="E0100")
        # error recovery: pretend token was there, don't consume
        return t

    def _expect_kw(self, kw: str) -> Token:
        return self._expect(TokenKind.KEYWORD, kw)

    # ---- entry point ---------------------------------------------------
    def parse_program(self) -> A.Program:
        prog = A.Program(line=1, col=1)
        while not self._at_end():
            if self._check_kw("import"):
                prog.imports.append(self._parse_import())
            else:
                prog.decls.append(self._parse_decl())
        return prog

    def _parse_import(self) -> A.ImportDecl:
        tok = self._expect_kw("import")
        names = []
        if self._match(TokenKind.LBRACE):
            while not self._check(TokenKind.RBRACE):
                names.append(self._expect(TokenKind.IDENT).lexeme)
                if not self._match(TokenKind.COMMA):
                    break
            self._expect(TokenKind.RBRACE)
            self._match_kw("from") if self._check_kw("from") else None
            # allow `import { a, b } from "path"` (from isn't reserved above; treat ident 'from')
            if self._check(TokenKind.IDENT, "from"):
                self._advance()
        path_tok = self._expect(TokenKind.STRING_LIT) if self._check(TokenKind.STRING_LIT) else None
        if path_tok is None:
            # import std::io; style (module path via :: separated idents)
            parts = [self._expect(TokenKind.IDENT).lexeme]
            while self._match(TokenKind.DOUBLE_COLON):
                parts.append(self._expect(TokenKind.IDENT).lexeme)
            path = "::".join(parts)
        else:
            path = path_tok.value
        alias = None
        if self._match(TokenKind.IDENT, "as") or (self._check(TokenKind.KEYWORD, "as") and self._advance()):
            alias = self._expect(TokenKind.IDENT).lexeme
        self._match(TokenKind.SEMI)
        return A.ImportDecl(path=path, alias=alias, names=names, line=tok.line, col=tok.col)

    # ---- top-level / member declarations --------------------------------
    def _parse_visibility(self) -> str:
        if self._match_kw("public"):
            return "public"
        if self._match_kw("private"):
            return "private"
        if self._match_kw("protected"):
            return "protected"
        return "public"

    def _parse_attributes(self) -> List[str]:
        attrs = []
        while self._check(TokenKind.AT):
            self._advance()
            name = self._expect(TokenKind.IDENT).lexeme
            if self._match(TokenKind.LPAREN):
                depth = 1
                while depth > 0 and not self._at_end():
                    if self._check(TokenKind.LPAREN):
                        depth += 1
                    elif self._check(TokenKind.RPAREN):
                        depth -= 1
                    self._advance()
            attrs.append(name)
        return attrs

    def _parse_decl(self) -> A.Stmt:
        attrs = self._parse_attributes()
        is_export = False
        if self._match_kw("export"):
            is_export = True
        vis = self._parse_visibility() if self._check_kw("public") or self._check_kw("private") or self._check_kw("protected") else ("public" if is_export else "private")
        is_static = self._match_kw("static")
        is_abstract = self._match_kw("abstract")

        if self._check_kw("fn"):
            fn = self._parse_fn_decl(vis, is_static, attrs)
            return fn
        if self._check_kw("struct"):
            return self._parse_struct_decl(vis)
        if self._check_kw("class"):
            return self._parse_class_decl(vis, is_abstract)
        if self._check_kw("enum"):
            return self._parse_enum_decl(vis)
        if self._check_kw("union"):
            return self._parse_union_decl(vis)
        if self._check_kw("trait") or self._check_kw("interface"):
            return self._parse_trait_decl(vis)
        if self._check_kw("namespace") or self._check_kw("module"):
            return self._parse_module_decl()
        if self._check_kw("let") or self._check_kw("const"):
            d = self._parse_var_decl()
            self._match(TokenKind.SEMI)
            return d
        # fallback: statement at top-level (mostly for REPL-ish use)
        return self._parse_stmt()

    def _parse_generics(self) -> List[A.GenericParam]:
        params = []
        if self._match(TokenKind.LT):
            while not self._check(TokenKind.GT):
                name = self._expect(TokenKind.IDENT).lexeme
                bound = None
                if self._match(TokenKind.COLON):
                    bound = self._expect(TokenKind.IDENT).lexeme
                params.append(A.GenericParam(name=name, bound=bound))
                if not self._match(TokenKind.COMMA):
                    break
            self._expect(TokenKind.GT)
        return params

    def _parse_type(self) -> A.TypeExpr:
        tok = self._cur()
        is_ref = self._match(TokenKind.AMP)
        is_ptr = self._match(TokenKind.STAR)
        if self._match(TokenKind.LBRACKET):
            size = None
            if self._check(TokenKind.INT_LIT):
                size = self._advance().value
            self._expect(TokenKind.RBRACKET)
            inner = self._parse_type()
            inner.is_array = True
            inner.array_size = size
            inner.is_ref = inner.is_ref or is_ref
            inner.is_ptr = inner.is_ptr or is_ptr
            return inner
        if self._check_kw("fn"):
            self._advance()
            self._expect(TokenKind.LPAREN)
            fn_params = []
            while not self._check(TokenKind.RPAREN):
                fn_params.append(self._parse_type())
                if not self._match(TokenKind.COMMA):
                    break
            self._expect(TokenKind.RPAREN)
            ret = None
            if self._match(TokenKind.ARROW):
                ret = self._parse_type()
            return A.TypeExpr(name="fn", fn_params=fn_params, fn_return=ret, is_ref=is_ref, is_ptr=is_ptr, line=tok.line, col=tok.col)
        name_tok = self._advance()
        name = name_tok.lexeme
        args = []
        if self._match(TokenKind.LT):
            while not self._check(TokenKind.GT):
                args.append(self._parse_type())
                if not self._match(TokenKind.COMMA):
                    break
            self._expect(TokenKind.GT)
        te = A.TypeExpr(name=name, args=args, is_ref=is_ref, is_ptr=is_ptr, line=tok.line, col=tok.col)
        if self._match(TokenKind.QUESTION):
            te.is_optional = True
        return te

    def _parse_params(self) -> List[A.Param]:
        params = []
        self._expect(TokenKind.LPAREN)
        while not self._check(TokenKind.RPAREN):
            name_tok = self._expect(TokenKind.IDENT)
            ptype = None
            if self._match(TokenKind.COLON):
                ptype = self._parse_type()
            default = None
            if self._match(TokenKind.ASSIGN):
                default = self._parse_expr()
            params.append(A.Param(name=name_tok.lexeme, type=ptype, default=default,
                                   line=name_tok.line, col=name_tok.col))
            if not self._match(TokenKind.COMMA):
                break
        self._expect(TokenKind.RPAREN)
        return params

    def _parse_fn_decl(self, vis="public", is_static=False, attrs=None) -> A.FnDecl:
        tok = self._expect_kw("fn")
        is_virtual = False
        is_override = False
        # allow "virtual"/"override" *before* fn too (handled by caller loop normally,
        # but support trailing forms for convenience)
        name = self._expect(TokenKind.IDENT).lexeme
        generics = self._parse_generics()
        params = self._parse_params()
        ret_type = None
        if self._match(TokenKind.ARROW):
            ret_type = self._parse_type()
        body = None
        if self._check(TokenKind.LBRACE):
            body = self._parse_block()
        else:
            self._match(TokenKind.SEMI)
        return A.FnDecl(name=name, params=params, return_type=ret_type, body=body,
                         generics=generics, visibility=vis, is_static=is_static,
                         attributes=attrs or [], line=tok.line, col=tok.col)

    def _parse_field(self) -> A.FieldDecl:
        vis = self._parse_visibility()
        is_static = self._match_kw("static")
        name_tok = self._expect(TokenKind.IDENT)
        self._expect(TokenKind.COLON)
        ftype = self._parse_type()
        default = None
        if self._match(TokenKind.ASSIGN):
            default = self._parse_expr()
        self._match(TokenKind.SEMI)
        return A.FieldDecl(name=name_tok.lexeme, type=ftype, default=default,
                            visibility=vis, is_static=is_static, line=name_tok.line, col=name_tok.col)

    def _parse_struct_decl(self, vis) -> A.StructDecl:
        tok = self._expect_kw("struct")
        name = self._expect(TokenKind.IDENT).lexeme
        generics = self._parse_generics()
        implements = []
        if self._match(TokenKind.COLON):
            implements.append(self._expect(TokenKind.IDENT).lexeme)
            while self._match(TokenKind.COMMA):
                implements.append(self._expect(TokenKind.IDENT).lexeme)
        self._expect(TokenKind.LBRACE)
        fields, methods = [], []
        while not self._check(TokenKind.RBRACE) and not self._at_end():
            if self._check_kw("fn") or self._check_kw("static") or self._peek_is_method():
                is_static = self._match_kw("static")
                fvis = "public"
                methods.append(self._parse_fn_decl(fvis, is_static))
            else:
                fields.append(self._parse_field())
        self._expect(TokenKind.RBRACE)
        return A.StructDecl(name=name, fields=fields, generics=generics, methods=methods,
                             implements=implements, visibility=vis, line=tok.line, col=tok.col)

    def _peek_is_method(self) -> bool:
        return self._check_kw("fn")

    def _parse_class_decl(self, vis, is_abstract) -> A.ClassDecl:
        tok = self._expect_kw("class")
        name = self._expect(TokenKind.IDENT).lexeme
        generics = self._parse_generics()
        base = None
        implements = []
        if self._match_kw("extends"):
            base = self._expect(TokenKind.IDENT).lexeme
        if self._match_kw("implements"):
            implements.append(self._expect(TokenKind.IDENT).lexeme)
            while self._match(TokenKind.COMMA):
                implements.append(self._expect(TokenKind.IDENT).lexeme)
        self._expect(TokenKind.LBRACE)
        fields, methods, ctors = [], [], []
        destructor = None
        while not self._check(TokenKind.RBRACE) and not self._at_end():
            is_virtual = self._match_kw("virtual")
            is_override = self._match_kw("override")
            is_static = self._match_kw("static")
            if self._check(TokenKind.IDENT) and self._cur().lexeme == name and self._peek().kind == TokenKind.LPAREN:
                # constructor: `New(...) { }` style using class name
                ctor_tok = self._advance()
                params = self._parse_params()
                body = self._parse_block()
                ctors.append(A.FnDecl(name=name, params=params, body=body, is_static=False,
                                       line=ctor_tok.line, col=ctor_tok.col))
            elif self._check(TokenKind.TILDE):
                self._advance()
                self._expect(TokenKind.IDENT)  # ~ClassName
                params = self._parse_params()
                body = self._parse_block()
                destructor = A.FnDecl(name="~" + name, params=params, body=body)
            elif self._check_kw("fn"):
                fn = self._parse_fn_decl("public", is_static)
                fn.is_virtual = is_virtual
                fn.is_override = is_override
                methods.append(fn)
            else:
                fields.append(self._parse_field())
        self._expect(TokenKind.RBRACE)
        return A.ClassDecl(name=name, fields=fields, methods=methods, constructors=ctors,
                            destructor=destructor, generics=generics, base=base,
                            implements=implements, is_abstract=is_abstract, visibility=vis,
                            line=tok.line, col=tok.col)

    def _parse_enum_decl(self, vis) -> A.EnumDecl:
        tok = self._expect_kw("enum")
        name = self._expect(TokenKind.IDENT).lexeme
        generics = self._parse_generics()
        self._expect(TokenKind.LBRACE)
        variants = []
        while not self._check(TokenKind.RBRACE) and not self._at_end():
            vname = self._expect(TokenKind.IDENT).lexeme
            fields = []
            value = None
            if self._match(TokenKind.LPAREN):
                while not self._check(TokenKind.RPAREN):
                    fields.append(self._parse_type())
                    if not self._match(TokenKind.COMMA):
                        break
                self._expect(TokenKind.RPAREN)
            elif self._match(TokenKind.ASSIGN):
                value = self._advance().value
            variants.append(A.EnumVariant(name=vname, fields=fields, value=value))
            if not self._match(TokenKind.COMMA):
                break
        self._expect(TokenKind.RBRACE)
        return A.EnumDecl(name=name, variants=variants, generics=generics, visibility=vis,
                           line=tok.line, col=tok.col)

    def _parse_union_decl(self, vis) -> A.UnionDecl:
        tok = self._expect_kw("union")
        name = self._expect(TokenKind.IDENT).lexeme
        self._expect(TokenKind.LBRACE)
        fields = []
        while not self._check(TokenKind.RBRACE) and not self._at_end():
            fields.append(self._parse_field())
        self._expect(TokenKind.RBRACE)
        return A.UnionDecl(name=name, fields=fields, visibility=vis, line=tok.line, col=tok.col)

    def _parse_trait_decl(self, vis) -> A.TraitDecl:
        tok = self._advance()  # 'trait' or 'interface'
        name = self._expect(TokenKind.IDENT).lexeme
        self._expect(TokenKind.LBRACE)
        methods = []
        while not self._check(TokenKind.RBRACE) and not self._at_end():
            self._expect_kw("fn")
            mname = self._expect(TokenKind.IDENT).lexeme
            params = self._parse_params()
            ret = None
            if self._match(TokenKind.ARROW):
                ret = self._parse_type()
            default_body = None
            if self._check(TokenKind.LBRACE):
                default_body = self._parse_block()
            else:
                self._match(TokenKind.SEMI)
            methods.append(A.TraitMethodSig(name=mname, params=params, return_type=ret, default_body=default_body))
        self._expect(TokenKind.RBRACE)
        return A.TraitDecl(name=name, methods=methods, visibility=vis, line=tok.line, col=tok.col)

    def _parse_module_decl(self) -> A.ModuleDecl:
        tok = self._advance()
        name = self._expect(TokenKind.IDENT).lexeme
        self._expect(TokenKind.LBRACE)
        body = []
        while not self._check(TokenKind.RBRACE) and not self._at_end():
            body.append(self._parse_decl())
        self._expect(TokenKind.RBRACE)
        return A.ModuleDecl(name=name, body=body, line=tok.line, col=tok.col)

    # ---- statements ------------------------------------------------------
    def _parse_block(self) -> A.Block:
        tok = self._expect(TokenKind.LBRACE)
        stmts = []
        while not self._check(TokenKind.RBRACE) and not self._at_end():
            stmts.append(self._parse_stmt())
        self._expect(TokenKind.RBRACE)
        return A.Block(stmts=stmts, line=tok.line, col=tok.col)

    def _parse_var_decl(self) -> A.VarDecl:
        tok = self._cur()
        is_const = self._match_kw("const")
        if not is_const:
            self._expect_kw("let")
        is_mut = self._match_kw("mut")
        name = self._expect(TokenKind.IDENT).lexeme
        vtype = None
        if self._match(TokenKind.COLON):
            vtype = self._parse_type()
        value = None
        if self._match(TokenKind.ASSIGN):
            value = self._parse_expr()
        return A.VarDecl(name=name, type=vtype, value=value, is_const=is_const, is_mut=is_mut,
                          line=tok.line, col=tok.col)

    def _parse_stmt(self) -> A.Stmt:
        if self._check_kw("let") or self._check_kw("const"):
            d = self._parse_var_decl()
            self._expect(TokenKind.SEMI)
            return d
        if self._check_kw("fn"):
            return self._parse_fn_decl()
        if self._check_kw("struct"):
            return self._parse_struct_decl("public")
        if self._check_kw("if"):
            return self._parse_if()
        if self._check_kw("while"):
            return self._parse_while()
        if self._check_kw("do"):
            return self._parse_do_while()
        if self._check_kw("for"):
            return self._parse_for()
        if self._check_kw("foreach"):
            return self._parse_foreach()
        if self._check_kw("switch"):
            return self._parse_switch()
        if self._check_kw("return"):
            tok = self._advance()
            value = None
            if not self._check(TokenKind.SEMI):
                value = self._parse_expr()
            self._match(TokenKind.SEMI)
            return A.ReturnStmt(value=value, line=tok.line, col=tok.col)
        if self._check_kw("break"):
            tok = self._advance()
            label = None
            if self._check(TokenKind.IDENT):
                label = self._advance().lexeme
            self._match(TokenKind.SEMI)
            return A.BreakStmt(label=label, line=tok.line, col=tok.col)
        if self._check_kw("continue"):
            tok = self._advance()
            label = None
            if self._check(TokenKind.IDENT):
                label = self._advance().lexeme
            self._match(TokenKind.SEMI)
            return A.ContinueStmt(label=label, line=tok.line, col=tok.col)
        if self._check(TokenKind.LBRACE):
            return self._parse_block()
        # expression statement
        tok = self._cur()
        expr = self._parse_expr()
        self._match(TokenKind.SEMI)
        return A.ExprStmt(expr=expr, line=tok.line, col=tok.col)

    def _parse_if(self) -> A.IfStmt:
        tok = self._expect_kw("if")
        self._expect(TokenKind.LPAREN)
        cond = self._parse_expr()
        self._expect(TokenKind.RPAREN)
        then_b = self._parse_block()
        else_b = None
        if self._match_kw("else"):
            if self._check_kw("if"):
                else_b = self._parse_if()
            else:
                else_b = self._parse_block()
        return A.IfStmt(cond=cond, then_branch=then_b, else_branch=else_b, line=tok.line, col=tok.col)

    def _parse_while(self) -> A.WhileStmt:
        tok = self._expect_kw("while")
        self._expect(TokenKind.LPAREN)
        cond = self._parse_expr()
        self._expect(TokenKind.RPAREN)
        body = self._parse_block()
        return A.WhileStmt(cond=cond, body=body, line=tok.line, col=tok.col)

    def _parse_do_while(self) -> A.DoWhileStmt:
        tok = self._expect_kw("do")
        body = self._parse_block()
        self._expect_kw("while")
        self._expect(TokenKind.LPAREN)
        cond = self._parse_expr()
        self._expect(TokenKind.RPAREN)
        self._match(TokenKind.SEMI)
        return A.DoWhileStmt(body=body, cond=cond, line=tok.line, col=tok.col)

    def _parse_for(self) -> A.ForStmt:
        tok = self._expect_kw("for")
        self._expect(TokenKind.LPAREN)
        init = None
        if not self._check(TokenKind.SEMI):
            if self._check_kw("let") or self._check_kw("const"):
                init = self._parse_var_decl()
            else:
                init = A.ExprStmt(expr=self._parse_expr())
        self._expect(TokenKind.SEMI)
        cond = None
        if not self._check(TokenKind.SEMI):
            cond = self._parse_expr()
        self._expect(TokenKind.SEMI)
        step = None
        if not self._check(TokenKind.RPAREN):
            step = A.ExprStmt(expr=self._parse_expr())
        self._expect(TokenKind.RPAREN)
        body = self._parse_block()
        return A.ForStmt(init=init, cond=cond, step=step, body=body, line=tok.line, col=tok.col)

    def _parse_foreach(self) -> A.ForeachStmt:
        tok = self._expect_kw("foreach")
        self._expect(TokenKind.LPAREN)
        first = self._expect(TokenKind.IDENT).lexeme
        index_name = None
        var_name = first
        if self._match(TokenKind.COMMA):
            second = self._expect(TokenKind.IDENT).lexeme
            index_name = first
            var_name = second
        self._expect_kw("in")
        iterable = self._parse_expr()
        self._expect(TokenKind.RPAREN)
        body = self._parse_block()
        return A.ForeachStmt(var_name=var_name, index_name=index_name, iterable=iterable,
                              body=body, line=tok.line, col=tok.col)

    def _parse_switch(self) -> A.SwitchStmt:
        tok = self._expect_kw("switch")
        self._expect(TokenKind.LPAREN)
        subject = self._parse_expr()
        self._expect(TokenKind.RPAREN)
        self._expect(TokenKind.LBRACE)
        cases = []
        while not self._check(TokenKind.RBRACE) and not self._at_end():
            values = []
            if self._match_kw("case"):
                values.append(self._parse_expr())
                while self._match(TokenKind.COMMA):
                    values.append(self._parse_expr())
            else:
                self._expect_kw("default")
            self._expect(TokenKind.COLON)
            stmts = []
            while not (self._check_kw("case") or self._check_kw("default") or self._check(TokenKind.RBRACE)):
                stmts.append(self._parse_stmt())
            cases.append(A.SwitchCase(values=values, body=A.Block(stmts=stmts)))
        self._expect(TokenKind.RBRACE)
        return A.SwitchStmt(subject=subject, cases=cases, line=tok.line, col=tok.col)

    # ---- expressions (Pratt / precedence climbing) ------------------------
    def _parse_expr(self) -> A.Expr:
        if self._check_kw("match"):
            return self._parse_match()
        return self._parse_assignment()

    _COMPOUND_ASSIGN_OPS = {
        TokenKind.ASSIGN: "=", TokenKind.PLUS_EQ: "+=", TokenKind.MINUS_EQ: "-=",
        TokenKind.STAR_EQ: "*=", TokenKind.SLASH_EQ: "/=", TokenKind.PERCENT_EQ: "%=",
        TokenKind.AMP_EQ: "&=", TokenKind.PIPE_EQ: "|=", TokenKind.CARET_EQ: "^=",
        TokenKind.SHL_EQ: "<<=", TokenKind.SHR_EQ: ">>=",
    }

    def _parse_assignment(self) -> A.Expr:
        left = self._parse_ternary()
        if self._cur().kind in self._COMPOUND_ASSIGN_OPS:
            op_tok = self._advance()
            op = self._COMPOUND_ASSIGN_OPS[op_tok.kind]
            right = self._parse_assignment()
            return A.Assign(op=op, target=left, value=right, line=op_tok.line, col=op_tok.col)
        return left

    def _parse_ternary(self) -> A.Expr:
        cond = self._parse_logic_or()
        if self._match(TokenKind.QUESTION):
            then_e = self._parse_expr()
            self._expect(TokenKind.COLON)
            else_e = self._parse_expr()
            return A.Ternary(cond=cond, then_expr=then_e, else_expr=else_e, line=cond.line, col=cond.col)
        return cond

    def _left_assoc(self, next_fn, ops: dict):
        left = next_fn()
        while self._cur().kind in ops:
            op_tok = self._advance()
            right = next_fn()
            left = A.BinOp(op=ops[op_tok.kind], left=left, right=right, line=op_tok.line, col=op_tok.col)
        return left

    def _parse_logic_or(self):
        return self._left_assoc(self._parse_logic_and, {TokenKind.OR_OR: "||"})

    def _parse_logic_and(self):
        return self._left_assoc(self._parse_bit_or, {TokenKind.AND_AND: "&&"})

    def _parse_bit_or(self):
        return self._left_assoc(self._parse_bit_xor, {TokenKind.PIPE: "|"})

    def _parse_bit_xor(self):
        return self._left_assoc(self._parse_bit_and, {TokenKind.CARET: "^"})

    def _parse_bit_and(self):
        return self._left_assoc(self._parse_equality, {TokenKind.AMP: "&"})

    def _parse_equality(self):
        return self._left_assoc(self._parse_relational, {TokenKind.EQ: "==", TokenKind.NEQ: "!="})

    def _parse_relational(self):
        return self._left_assoc(self._parse_shift, {
            TokenKind.LT: "<", TokenKind.GT: ">", TokenKind.LE: "<=", TokenKind.GE: ">="})

    def _parse_shift(self):
        return self._left_assoc(self._parse_additive, {TokenKind.SHL: "<<", TokenKind.SHR: ">>"})

    def _parse_additive(self):
        return self._left_assoc(self._parse_multiplicative, {TokenKind.PLUS: "+", TokenKind.MINUS: "-"})

    def _parse_multiplicative(self):
        return self._left_assoc(self._parse_cast, {
            TokenKind.STAR: "*", TokenKind.SLASH: "/", TokenKind.PERCENT: "%"})

    def _parse_cast(self):
        expr = self._parse_unary()
        while self._check_kw("as"):
            tok = self._advance()
            target = self._parse_type()
            expr = A.CastExpr(value=expr, target=target, line=tok.line, col=tok.col)
        return expr

    def _parse_unary(self) -> A.Expr:
        tok = self._cur()
        if tok.kind in (TokenKind.NOT, TokenKind.MINUS, TokenKind.TILDE):
            self._advance()
            operand = self._parse_unary()
            return A.UnaryOp(op=tok.lexeme, operand=operand, line=tok.line, col=tok.col)
        if tok.kind == TokenKind.AMP:
            self._advance()
            operand = self._parse_unary()
            return A.RefExpr(value=operand, line=tok.line, col=tok.col)
        if tok.kind == TokenKind.STAR:
            self._advance()
            operand = self._parse_unary()
            return A.DerefExpr(value=operand, line=tok.line, col=tok.col)
        if tok.kind in (TokenKind.INCR, TokenKind.DECR):
            self._advance()
            operand = self._parse_unary()
            return A.UnaryOp(op=tok.lexeme, operand=operand, line=tok.line, col=tok.col)
        return self._parse_postfix()

    def _parse_postfix(self) -> A.Expr:
        expr = self._parse_primary()
        while True:
            if self._check(TokenKind.LPAREN):
                expr = self._parse_call(expr)
            elif self._check(TokenKind.LBRACKET):
                tok = self._advance()
                idx = self._parse_expr()
                self._expect(TokenKind.RBRACKET)
                expr = A.Index(obj=expr, index=idx, line=tok.line, col=tok.col)
            elif self._check(TokenKind.DOT):
                tok = self._advance()
                name = self._expect(TokenKind.IDENT).lexeme
                expr = A.Field(obj=expr, name=name, line=tok.line, col=tok.col)
            elif self._cur().kind in (TokenKind.INCR, TokenKind.DECR):
                tok = self._advance()
                expr = A.UnaryOp(op=tok.lexeme, operand=expr, postfix=True, line=tok.line, col=tok.col)
            else:
                break
        return expr

    def _parse_call(self, callee: A.Expr) -> A.Call:
        tok = self._expect(TokenKind.LPAREN)
        args = []
        named = {}
        while not self._check(TokenKind.RPAREN):
            # named arg: IDENT ':' expr   (distinguished from ternary/labels by lookahead)
            if self._check(TokenKind.IDENT) and self._peek().kind == TokenKind.COLON:
                name = self._advance().lexeme
                self._advance()  # colon
                named[name] = self._parse_expr()
            else:
                args.append(self._parse_expr())
            if not self._match(TokenKind.COMMA):
                break
        self._expect(TokenKind.RPAREN)
        type_args = callee.type_args if isinstance(callee, A.Ident) else []
        return A.Call(callee=callee, args=args, named_args=named, type_args=type_args, line=tok.line, col=tok.col)

    def _try_parse_generic_args(self) -> List[A.TypeExpr]:
        """Speculatively parses `<Type, Type, ...>` and returns the list, but
        only commits (advances the cursor) if it's immediately followed by
        `(` or `{` -- otherwise this was really a less-than comparison and
        we rewind completely."""
        if not self._check(TokenKind.LT):
            return []
        save = self.pos
        try:
            self._advance()  # '<'
            targs = []
            if self._check(TokenKind.GT):
                self.pos = save
                return []
            while True:
                if not (self._check(TokenKind.IDENT) or self._check(TokenKind.KEYWORD)):
                    self.pos = save
                    return []
                targs.append(self._parse_type())
                if self._match(TokenKind.COMMA):
                    continue
                break
            if not self._match(TokenKind.GT):
                self.pos = save
                return []
            if self._check(TokenKind.LPAREN) or self._check(TokenKind.LBRACE):
                return targs
            self.pos = save
            return []
        except Exception:
            self.pos = save
            return []

    def _parse_match(self) -> A.MatchExpr:
        tok = self._expect_kw("match")
        subject = self._parse_expr_no_struct_lit()
        self._expect(TokenKind.LBRACE)
        arms = []
        while not self._check(TokenKind.RBRACE) and not self._at_end():
            pattern = self._parse_pattern()
            guard = None
            if self._match_kw("if"):
                guard = self._parse_expr()
            self._expect(TokenKind.FAT_ARROW)
            if self._check(TokenKind.LBRACE):
                body = self._parse_block()
            else:
                body = self._parse_expr()
            arms.append(A.MatchArm(pattern=pattern, guard=guard, body=body))
            self._match(TokenKind.COMMA)
        self._expect(TokenKind.RBRACE)
        return A.MatchExpr(subject=subject, arms=arms, line=tok.line, col=tok.col)

    def _parse_expr_no_struct_lit(self):
        # match's subject shouldn't greedily consume `{` as a struct literal
        return self._parse_logic_or()

    def _parse_pattern(self):
        if self._check(TokenKind.IDENT, "_"):
            self._advance()
            return A.WildcardPattern()
        if self._check(TokenKind.IDENT) and self._peek().kind == TokenKind.DOT:
            enum_name = self._advance().lexeme
            self._advance()  # dot
            variant = self._expect(TokenKind.IDENT).lexeme
            bindings = []
            if self._match(TokenKind.LPAREN):
                while not self._check(TokenKind.RPAREN):
                    bindings.append(self._expect(TokenKind.IDENT).lexeme)
                    if not self._match(TokenKind.COMMA):
                        break
                self._expect(TokenKind.RPAREN)
            return A.EnumPattern(enum_name=enum_name, variant=variant, bindings=bindings)
        # literal or identifier binding pattern
        return self._parse_ternary()

    def _parse_primary(self) -> A.Expr:
        tok = self._cur()
        if tok.kind == TokenKind.INT_LIT:
            self._advance()
            return A.IntLit(value=tok.value, line=tok.line, col=tok.col)
        if tok.kind == TokenKind.FLOAT_LIT:
            self._advance()
            return A.FloatLit(value=tok.value, line=tok.line, col=tok.col)
        if tok.kind == TokenKind.STRING_LIT:
            self._advance()
            return A.StringLit(value=tok.value, line=tok.line, col=tok.col)
        if tok.kind == TokenKind.CHAR_LIT:
            self._advance()
            return A.CharLit(value=tok.value, line=tok.line, col=tok.col)
        if tok.kind == TokenKind.BOOL_LIT:
            self._advance()
            return A.BoolLit(value=tok.value, line=tok.line, col=tok.col)
        if tok.kind == TokenKind.KEYWORD and tok.lexeme == "null":
            self._advance()
            return A.NullLit(line=tok.line, col=tok.col)
        if tok.kind == TokenKind.KEYWORD and tok.lexeme == "fn":
            return self._parse_lambda()
        if tok.kind == TokenKind.LPAREN:
            self._advance()
            if self._check(TokenKind.RPAREN):
                self._advance()
                return A.TupleLit(elements=[], line=tok.line, col=tok.col)
            first = self._parse_expr()
            if self._match(TokenKind.COMMA):
                elems = [first]
                while not self._check(TokenKind.RPAREN):
                    elems.append(self._parse_expr())
                    if not self._match(TokenKind.COMMA):
                        break
                self._expect(TokenKind.RPAREN)
                return A.TupleLit(elements=elems, line=tok.line, col=tok.col)
            self._expect(TokenKind.RPAREN)
            return first
        if tok.kind == TokenKind.LBRACKET:
            self._advance()
            elems = []
            while not self._check(TokenKind.RBRACKET):
                elems.append(self._parse_expr())
                if not self._match(TokenKind.COMMA):
                    break
            self._expect(TokenKind.RBRACKET)
            return A.ArrayLit(elements=elems, line=tok.line, col=tok.col)
        if tok.kind == TokenKind.LBRACE:
            # map literal: { key: value, ... }
            self._advance()
            keys, values = [], []
            while not self._check(TokenKind.RBRACE):
                k = self._parse_expr()
                self._expect(TokenKind.COLON)
                v = self._parse_expr()
                keys.append(k); values.append(v)
                if not self._match(TokenKind.COMMA):
                    break
            self._expect(TokenKind.RBRACE)
            return A.MapLit(keys=keys, values=values, line=tok.line, col=tok.col)
        if tok.kind == TokenKind.IDENT:
            self._advance()
            # Optional explicit generic type args: `name<T,U>(...)` or `Box<int>{ ... }`.
            # `<` is ambiguous with less-than, so we speculatively parse and backtrack
            # unless what follows immediately confirms a call or struct literal.
            type_args = self._try_parse_generic_args()
            # struct literal: Ident { field: value, ... }  (only when followed directly by `{`)
            if self._check(TokenKind.LBRACE) and self._looks_like_struct_lit():
                self._advance()
                fields = {}
                while not self._check(TokenKind.RBRACE):
                    fname = self._expect(TokenKind.IDENT).lexeme
                    self._expect(TokenKind.COLON)
                    fval = self._parse_expr()
                    fields[fname] = fval
                    if not self._match(TokenKind.COMMA):
                        break
                self._expect(TokenKind.RBRACE)
                return A.StructLit(type_name=tok.lexeme, fields=fields, type_args=type_args, line=tok.line, col=tok.col)
            return A.Ident(name=tok.lexeme, type_args=type_args, line=tok.line, col=tok.col)
        if tok.kind == TokenKind.KEYWORD and tok.lexeme in ("this", "self"):
            self._advance()
            return A.Ident(name="self", line=tok.line, col=tok.col)
        self.diags.error(f"unexpected token '{tok.lexeme}' in expression", tok.line, tok.col, code="E0101")
        self._advance()
        return A.NullLit(line=tok.line, col=tok.col)

    def _looks_like_struct_lit(self) -> bool:
        # Heuristic lookahead: `{` IDENT `:` => struct literal, else treat as block-ish (rare in expr position)
        save = self.pos
        ok = False
        if self._check(TokenKind.LBRACE):
            nxt = self._peek(1)
            nxt2 = self._peek(2)
            if nxt.kind == TokenKind.RBRACE:
                ok = True
            elif nxt.kind == TokenKind.IDENT and nxt2.kind == TokenKind.COLON:
                ok = True
        return ok

    def _parse_lambda(self) -> A.Lambda:
        tok = self._expect_kw("fn")
        params = self._parse_params()
        ret = None
        if self._match(TokenKind.ARROW):
            ret = self._parse_type()
        if self._match(TokenKind.FAT_ARROW):
            body = self._parse_expr()
        else:
            body = self._parse_block()
        return A.Lambda(params=params, return_type=ret, body=body, line=tok.line, col=tok.col)
