# The Void Programming Language

**Version:** 0.1.0-bootstrap
**Status:** Bootstrap compiler (`voidc`, written in Python) compiles a real subset of this
spec to native executables via C. Self-hosting is the next milestone (target: 18/7/26).

---

## 1. Philosophy

Void is a **multi-paradigm, statically-typed, compiled systems language**. It sits in the
same design space as Rust, Zig, Go, and C++, but with its own identity:

- **Low-level, high ergonomics.** Native compilation, manual/stack-first memory, real
  pointers — but with type inference, generics, closures, and pattern matching, so it
  doesn't feel like writing raw C.
- **`let` is immutable by default.** You write `let mut` when you actually intend to
  reassign a variable. This catches a whole category of accidental-mutation bugs at
  compile time.
- **No hidden control flow, no hidden allocation.** Conditions must be real `bool`s (no
  "truthy" integers). Heap allocation is explicit. What you see is what runs.
- **Compiles to C, links natively.** No VM, no bytecode, no mandatory garbage collector.

---

## 2. Memory Model

Void uses a **hybrid, stack-first memory model** — deliberately not a full Rust-style
borrow checker, and not a mandatory GC. Rationale is in full in `docs/06-memory-model.md`,
summarized here:

| Mechanism | Behavior |
|---|---|
| Locals, fixed arrays, structs passed by value | **Stack allocated**, freed automatically at end of scope |
| `new T(...)` | Explicit **heap allocation** |
| `Box<T>` | Unique heap-owned pointer (standard library) |
| `Rc<T>` | Reference-counted heap pointer (standard library) |
| `&T` / `&mut T` | **Reference** — a non-null borrowed pointer, lightly checked (never reassigned to null; basic dangling-return detection) |
| `*T` | Raw pointer — for low-level/unsafe interop, no compiler-enforced safety |
| `std::gc` (opt-in) | An arena/tracing collector module for subsystems that want Go-style convenience |

This was chosen over a full borrow checker so the bootstrap compiler (and the eventual
self-hosted one) stays achievable to build correctly, while leaving room to add a stricter
`voidc build --strict-borrow` mode later once the language stabilizes.

---

## 3. Lexical Structure

### Comments
```void
// line comment
/* block comment /* nestable */ */
```

### File extension & entry point
Void source files use the `.void` extension. Every executable program needs exactly one
`fn main() -> int { ... }` (or `-> void`).

---

## 4. Variables

```void
let x = 10;                    // immutable, type inferred as int
let mut y = 5;                  // mutable
let z: float = 3.14;             // explicit type annotation
const PI: double = 3.14159265;    // compile-time constant
y = y + 1;                        // ok — y is mut
// x = 99;                        // ERROR — x is not mut
```

---

## 5. Primitive Types

| Type | Meaning |
|---|---|
| `int` | 32-bit signed integer (alias for `i32`) |
| `i8` `i16` `i32` `i64` | signed integers of explicit width |
| `u8` `u16` `u32` `u64` | unsigned integers of explicit width |
| `byte` | alias for `u8` |
| `float` / `f32` | 32-bit IEEE-754 float |
| `double` / `f64` | 64-bit IEEE-754 float |
| `bool` | `true` / `false` |
| `char` | a single byte/character |
| `string` | length-prefixed string (not just a raw C char*) |
| `void` | "no value" — function return type only |

---

## 6. Collections

```void
let a: [5]int = [1, 2, 3, 4, 5];        // fixed-size array (stack allocated)
let s: []int = [1, 2, 3];                 // dynamic slice / vector
let v: Vector<int> = [1, 2, 3];
let m: Map<string, int> = { "a": 1, "b": 2 };
let st: Set<int>;
let t: (int, string, bool) = (1, "x", true);   // tuple
```

Vectors, Maps, Sets, Options, and Results are all **generic containers**, monomorphized
per concrete element type at compile time (e.g. `Vector<int>` and `Vector<string>` compile
to two distinct, fully-typed implementations — no boxing, no runtime type tags).

---

## 7. Functions

```void
fn add(a: int, b: int) -> int {
    return a + b;
}

fn greet(name: string = "world") -> void {   // default/optional parameter
    println("Hello, " + name);
}
greet();                    // uses default
greet(name: "Void");        // named argument

fn identity<T>(x: T) -> T { return x; }       // generic function
identity<int>(42);
identity<string>("hi");

let square = fn(x: int) -> int => x * x;       // expression-bodied lambda
let addTwo = fn(x: int) { return x + 2; };      // block-bodied lambda

fn max(a: int, b: int) -> int { return a > b ? a : b; }
fn max(a: float, b: float) -> float { return a > b ? a : b; }   // overload
```

Closures capture surrounding variables by value automatically (capture analysis is done
by the compiler; no explicit capture-list syntax needed).

---

## 8. Control Flow

```void
if (x > 0) { ... } else if (x < 0) { ... } else { ... }

switch (day) {
    case 1, 7: println("weekend"); break;
    default: println("weekday");
}

match (result) {
    Result.Ok(v) => println(v),
    Result.Err(e) => println(e),
    _ => println("unreachable"),
}

while (cond) { ... }
do { ... } while (cond);

for (let i = 0; i < 10; i++) { ... }

foreach (item in list) { ... }
foreach (i, item in list) { ... }     // with index

break;
continue;
return value;
```

Every `if`/`while`/`for` condition **must** be `bool` — there is no implicit
integer-to-bool conversion.

---

## 9. Operators

| Category | Operators |
|---|---|
| Arithmetic | `+ - * / %` |
| Comparison | `== != < > <= >=` |
| Logical | `&& \|\| !` |
| Bitwise | `& \| ^ ~ << >>` |
| Assignment | `=` |
| Compound assignment | `+= -= *= /= %= &= \|= ^= <<= >>=` |
| Unary | `-x !x ~x ++x x++ --x x--` |
| Ternary | `cond ? a : b` |
| Reference / deref | `&x` `*p` |
| Cast | `x as int` |

`->` is reserved specifically for **function return types**, e.g. `fn f() -> int`, and
for function-typed values: `let op: fn(int, int) -> int = add;`. Field access always
uses `.`, whether the left side is a value or a reference/pointer — the compiler picks
the correct underlying operation for you.

---

## 10. Structs, Enums, Unions

```void
struct Point {
    x: float;
    y: float;
    fn length(self) -> float { return sqrt(self.x * self.x + self.y * self.y); }
}
let p = Point { x: 1.0, y: 2.0 };

struct Box<T> { value: T; }             // generic struct
let b = Box<int>{ value: 5 };

enum Shape {
    Circle(float),
    Square(float),
}
let s = Shape.Circle(2.0);

union RawValue { i: int; f: float; }      // C-style union, unsafe by nature
```

`enum` compiles to a C tagged union under the hood, so `match` can safely check the tag
and extract payloads.

---

## 11. Classes (OOP)

```void
class Animal {
    public name: string;
    virtual fn speak(self) -> string { return "..."; }
}

class Dog extends Animal implements Speaker {
    Dog(name: string) { self.name = name; }     // constructor
    override fn speak(self) -> string { return "Woof"; }
    ~Dog() { /* destructor */ }
}
```

Supports single inheritance (`extends`), multiple interface implementation
(`implements`), `virtual`/`override` methods, `abstract` classes, `static` members, and
`public`/`private`/`protected` visibility.

---

## 12. Traits / Interfaces

```void
trait Speaker {
    fn speak(self) -> string;
}
```

A struct or class satisfies a trait by implementing all its required methods (checked
structurally), either inline or via a separate `impl Speaker for Dog { ... }` block.

---

## 13. Modules & Packages

```void
import std::io;
import std::string;
import { sqrt, pow } from "std::math";
import "./math_utils.void";

export fn publicFn() -> void { ... }    // visible outside this file
fn privateHelper() -> void { ... }        // file-local only

module geometry {
    struct Vector2 { x: float; y: float; }
}
```

A project is organized as:
```
myproject/
  src/
    main.void
    math_utils.void
  void.toml       # package manifest, like Cargo.toml / go.mod
```

> **Implementation status:** the parser fully understands `import`/`export`, but the
> bootstrap compiler currently only compiles a single file end-to-end — multi-file
> resolution is the next piece of real engineering, ahead of self-hosting.

---

## 14. Attributes

```void
@inline
@deprecated("use newFn instead")
fn oldFn() -> void { ... }
```

---

## 15. Error Handling

Void uses **`Result<T, E>`** rather than exceptions, in the spirit of Rust/Go:

```void
fn divide(a: int, b: int) -> Result<int, string> {
    if (b == 0) {
        return Result.Err("division by zero");
    }
    return Result.Ok(a / b);
}

match (divide(10, 0)) {
    Result.Ok(v) => println(v),
    Result.Err(e) => println("error: " + e),
}
```

`Option<T>` (`Some(v)` / `None`) covers the "value or nothing" case without needing
nullable types everywhere.

---

## 16. Concurrency

```void
let t = thread::spawn(fn() { println("in a thread"); });
t.join();

let m = mutex::new();
m.lock();
// critical section
m.unlock();

let ch = channel::new<int>(10);
ch.send(42);
let v = ch.recv();
```

Threads compile to real OS threads (pthreads on POSIX); channels are a bounded
producer/consumer ring buffer guarded by a mutex + condition variable in the runtime.

---

## 17. Standard Library (planned modules)

`io`, `math`, `string`, `filesystem`, `network`, `time`, `random`, `collections`,
`process`, `json`, `http`, `testing`, `threading`, `crypto` — organized under `std::`.

> **Implementation status:** only the runtime core (print, string concat/equality, the
> generic container macros for `Vector`/`Map`/`Set`/`Option`/`Result`, and the
> thread/mutex/channel wrappers) exists as real, tested code today. The higher-level
> modules above (e.g. `std::string::split`) are specified but not yet implemented.

---

## 18. Compiler Pipeline

```
source.void
  -> Lexer          tokens
  -> Parser          AST
  -> Semantic         checked AST + symbol table + type checking
  -> Code Generator    portable C99 source
  -> system cc          native executable
```

Run it with:
```
voidc build myfile.void -o myprogram      # compile to a native executable
voidc run myfile.void                       # compile + immediately execute
voidc check myfile.void                      # parse + type-check only, no codegen
```

---

## 19. Roadmap to Self-Hosting

1. **Bootstrap compiler** (current): `voidc` written in Python, targets C.
2. **Stdlib completion**: fill in `std::string`, `std::io`, `std::collections`, etc. as
   real, working code, plus multi-file `import` resolution.
3. **Rewrite the compiler in Void itself**, using the now-complete language + stdlib.
4. **Compile the Void-written compiler using the Python bootstrap compiler** — producing
   a first-generation native `voidc` binary.
5. **Recompile the Void-written compiler using itself** (the classic self-hosting
   verification step: build 2 should be reproducible from build 1).
6. **Retire the Python bootstrap** — `voidc` is now a real, self-hosted native compiler.

---

*This document reflects the language design in full; sections are explicitly marked
where the bootstrap compiler doesn't yet implement something, so you always know what
you can actually run today versus what's specified for the road ahead.*
