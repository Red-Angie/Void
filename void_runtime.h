/*
 * void_runtime.h
 * ==============
 * The Void native runtime. Every C file produced by voidc's code
 * generator (`#include "void_runtime.h"`) links against this. It
 * provides:
 *
 *   - VoidString: a length-prefixed string type (not NUL-terminated-only,
 *     so it works correctly with embedded data and O(1) length/slicing).
 *   - DEFINE_VOID_VEC / _OPTION / _RESULT / _MAP / _SET: C-preprocessor
 *     "generic templates" that expand to a concrete monomorphized
 *     container type + functions the first time a given element type is
 *     used (e.g. `DEFINE_VOID_VEC(i32)` -> `Vec_i32`). This is the same
 *     technique used by many generic C libraries (e.g. STC, klib) and
 *     mirrors what Rust/C++ do with real templates/monomorphization,
 *     just implemented with macros instead of a full generics engine.
 *   - VoidClosure: the lowering target for Void closures -- a function
 *     pointer plus an opaque captured-environment pointer.
 *   - print/assert helpers, and a minimal threading/mutex/channel API
 *     wrapping pthreads (POSIX) so `thread`/`mutex`/`channel` in Void
 *     source compile to real OS threads.
 *
 * This header is deliberately dependency-light (libc + pthreads only)
 * so a Void toolchain only needs a C99 compiler and system linker to
 * bootstrap on Linux, macOS, or Windows (via MinGW/pthreads-win32).
 */
#ifndef VOID_RUNTIME_H
#define VOID_RUNTIME_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <pthread.h>

/* ---------------------------------------------------------------- string */
typedef struct VoidString {
    char* data;
    int64_t len;
} VoidString;

static inline VoidString void_string_lit(const char* s) {
    VoidString v;
    v.len = (int64_t)strlen(s);
    v.data = (char*)s; /* string literals are static storage: no copy needed */
    return v;
}

static inline VoidString void_string_from_parts(char* data, int64_t len) {
    VoidString v; v.data = data; v.len = len; return v;
}

static inline VoidString void_string_concat(VoidString a, VoidString b) {
    char* buf = (char*)malloc((size_t)(a.len + b.len + 1));
    memcpy(buf, a.data, (size_t)a.len);
    memcpy(buf + a.len, b.data, (size_t)b.len);
    buf[a.len + b.len] = '\0';
    return void_string_from_parts(buf, a.len + b.len);
}

static inline bool void_string_eq(VoidString a, VoidString b) {
    return a.len == b.len && memcmp(a.data, b.data, (size_t)a.len) == 0;
}

/* ---------------------------------------------------------------- print */
static inline void void_print_i64(int64_t v) { printf("%lld", (long long)v); }
static inline void void_print_u64(uint64_t v) { printf("%llu", (unsigned long long)v); }
static inline void void_print_f64(double v) { printf("%g", v); }
static inline void void_print_bool(bool v) { printf("%s", v ? "true" : "false"); }
static inline void void_print_char(char v) { putchar(v); }
static inline void void_print_string(VoidString v) { fwrite(v.data, 1, (size_t)v.len, stdout); }

static inline void void_assert(bool cond, VoidString msg) {
    if (!cond) {
        fprintf(stderr, "assertion failed: ");
        fwrite(msg.data, 1, (size_t)msg.len, stderr);
        fprintf(stderr, "\n");
        abort();
    }
}

/* ---------------------------------------------------------------- input */
/* Reads one line from stdin (trailing newline stripped) and returns it as
 * a heap-allocated VoidString. Used by the `input()` builtin -- the
 * counterpart to `print`/`println` for interactive/console programs. */
static inline VoidString void_input_line(void) {
    char stackbuf[4096];
    if (!fgets(stackbuf, sizeof(stackbuf), stdin)) {
        char* empty = (char*)malloc(1);
        empty[0] = '\0';
        return void_string_from_parts(empty, 0);
    }
    size_t n = strlen(stackbuf);
    if (n > 0 && stackbuf[n - 1] == '\n') {
        stackbuf[n - 1] = '\0';
        n--;
    }
    char* copy = (char*)malloc(n + 1);
    memcpy(copy, stackbuf, n + 1);
    return void_string_from_parts(copy, (int64_t)n);
}

static inline int64_t void_string_to_int(VoidString s) {
    char tmp[64];
    size_t n = (size_t)s.len < sizeof(tmp) - 1 ? (size_t)s.len : sizeof(tmp) - 1;
    memcpy(tmp, s.data, n);
    tmp[n] = '\0';
    return (int64_t)atoll(tmp);
}

static inline double void_string_to_float(VoidString s) {
    char tmp[64];
    size_t n = (size_t)s.len < sizeof(tmp) - 1 ? (size_t)s.len : sizeof(tmp) - 1;
    memcpy(tmp, s.data, n);
    tmp[n] = '\0';
    return atof(tmp);
}

static inline VoidString void_int_to_string(int64_t v) {
    char tmp[32];
    int n = snprintf(tmp, sizeof(tmp), "%lld", (long long)v);
    char* copy = (char*)malloc((size_t)n + 1);
    memcpy(copy, tmp, (size_t)n + 1);
    return void_string_from_parts(copy, n);
}

static inline VoidString void_float_to_string(double v) {
    char tmp[64];
    int n = snprintf(tmp, sizeof(tmp), "%g", v);
    char* copy = (char*)malloc((size_t)n + 1);
    memcpy(copy, tmp, (size_t)n + 1);
    return void_string_from_parts(copy, n);
}

/* ---------------------------------------------------------------- closures */
typedef struct VoidClosure {
    void* fn;
    void* env;
} VoidClosure;

/* ---------------------------------------------------------------- Vector<T> */
#define DEFINE_VOID_VEC(T) \
    typedef struct Vec_##T { T* data; int64_t size; int64_t capacity; } Vec_##T; \
    static inline Vec_##T Vec_##T##_new(void) { \
        Vec_##T v; v.size = 0; v.capacity = 4; \
        v.data = (T*)malloc(sizeof(T) * (size_t)v.capacity); \
        return v; \
    } \
    static inline void Vec_##T##_push(Vec_##T* v, T item) { \
        if (v->size >= v->capacity) { \
            v->capacity *= 2; \
            v->data = (T*)realloc(v->data, sizeof(T) * (size_t)v->capacity); \
        } \
        v->data[v->size++] = item; \
    } \
    static inline T Vec_##T##_pop(Vec_##T* v) { return v->data[--v->size]; } \
    static inline T Vec_##T##_get(Vec_##T* v, int64_t i) { return v->data[i]; } \
    static inline void Vec_##T##_set(Vec_##T* v, int64_t i, T val) { v->data[i] = val; } \
    static inline void Vec_##T##_free(Vec_##T* v) { \
        free(v->data); \
        v->data = NULL; \
        v->size = v->capacity = 0; \
    }
/* ---------------------------------------------------------------- Option<T> */
#define DEFINE_VOID_OPTION(T) \
    typedef struct Option_##T { bool has_value; T value; } Option_##T; \
    static inline Option_##T Option_##T##_Some(T v) { Option_##T o; o.has_value = true; o.value = v; return o; } \
    static inline Option_##T Option_##T##_None(void) { Option_##T o; memset(&o, 0, sizeof(o)); o.has_value = false; return o; }

/* ---------------------------------------------------------------- Result<T,E> */
#define DEFINE_VOID_RESULT(T, E) \
    typedef struct Result_##T##_##E { bool is_ok; union { T ok; E err; } value; } Result_##T##_##E; \
    static inline Result_##T##_##E Result_##T##_##E##_Ok(T v) { \
        Result_##T##_##E r; r.is_ok = true; r.value.ok = v; return r; } \
    static inline Result_##T##_##E Result_##T##_##E##_Err(E e) { \
        Result_##T##_##E r; r.is_ok = false; r.value.err = e; return r; }

/* ---------------------------------------------------------------- Set<T> (open addressing, simple) */
#define DEFINE_VOID_SET(T) \
    typedef struct Set_##T { T* items; bool* occupied; int64_t cap; int64_t len; } Set_##T; \
    static inline Set_##T Set_##T##_new(void) { \
        Set_##T s; s.cap = 16; s.len = 0; \
        s.items = (T*)calloc((size_t)s.cap, sizeof(T)); \
        s.occupied = (bool*)calloc((size_t)s.cap, sizeof(bool)); return s; \
    } \
    static inline int64_t Set_##T##_hash(T v) { \
        unsigned char* p = (unsigned char*)&v; int64_t h = 1469598103934665603ULL; \
        for (size_t i = 0; i < sizeof(T); i++) { h ^= p[i]; h *= 1099511628211ULL; } \
        return h < 0 ? -h : h; \
    } \
    static inline void Set_##T##_add(Set_##T* s, T v) { \
        int64_t idx = Set_##T##_hash(v) % s->cap; \
        for (int64_t probe = 0; probe < s->cap; probe++) { \
            int64_t i = (idx + probe) % s->cap; \
            if (!s->occupied[i]) { s->occupied[i] = true; s->items[i] = v; s->len++; return; } \
            if (memcmp(&s->items[i], &v, sizeof(T)) == 0) return; \
        } \
    } \
    static inline bool Set_##T##_contains(Set_##T* s, T v) { \
        int64_t idx = Set_##T##_hash(v) % s->cap; \
        for (int64_t probe = 0; probe < s->cap; probe++) { \
            int64_t i = (idx + probe) % s->cap; \
            if (!s->occupied[i]) return false; \
            if (memcmp(&s->items[i], &v, sizeof(T)) == 0) return true; \
        } \
        return false; \
    }

/* ---------------------------------------------------------------- Map<K,V> (open addressing, simple) */
#define DEFINE_VOID_MAP(K, V) \
    typedef struct Map_##K##_##V##_Entry { K key; V value; bool occupied; } Map_##K##_##V##_Entry; \
    typedef struct Map_##K##_##V { Map_##K##_##V##_Entry* entries; int64_t cap; int64_t len; } Map_##K##_##V; \
    static inline Map_##K##_##V Map_##K##_##V##_new(void) { \
        Map_##K##_##V m; m.cap = 16; m.len = 0; \
        m.entries = (Map_##K##_##V##_Entry*)calloc((size_t)m.cap, sizeof(Map_##K##_##V##_Entry)); return m; \
    } \
    static inline int64_t Map_##K##_##V##_hash(K v) { \
        unsigned char* p = (unsigned char*)&v; int64_t h = 1469598103934665603ULL; \
        for (size_t i = 0; i < sizeof(K); i++) { h ^= p[i]; h *= 1099511628211ULL; } \
        return h < 0 ? -h : h; \
    } \
    static inline void Map_##K##_##V##_set(Map_##K##_##V* m, K k, V v) { \
        int64_t idx = Map_##K##_##V##_hash(k) % m->cap; \
        for (int64_t probe = 0; probe < m->cap; probe++) { \
            int64_t i = (idx + probe) % m->cap; \
            if (!m->entries[i].occupied || memcmp(&m->entries[i].key, &k, sizeof(K)) == 0) { \
                if (!m->entries[i].occupied) m->len++; \
                m->entries[i].occupied = true; m->entries[i].key = k; m->entries[i].value = v; return; \
            } \
        } \
    } \
    static inline Option_##V Map_##K##_##V##_get(Map_##K##_##V* m, K k) { \
        int64_t idx = Map_##K##_##V##_hash(k) % m->cap; \
        for (int64_t probe = 0; probe < m->cap; probe++) { \
            int64_t i = (idx + probe) % m->cap; \
            if (!m->entries[i].occupied) return Option_##V##_None(); \
            if (memcmp(&m->entries[i].key, &k, sizeof(K)) == 0) return Option_##V##_Some(m->entries[i].value); \
        } \
        return Option_##V##_None(); \
    }

/* ---------------------------------------------------------------- threads */
typedef struct VoidThread { pthread_t handle; } VoidThread;
typedef struct VoidMutex { pthread_mutex_t handle; } VoidMutex;

static inline VoidMutex void_mutex_new(void) {
    VoidMutex m; pthread_mutex_init(&m.handle, NULL); return m;
}
static inline void void_mutex_lock(VoidMutex* m) { pthread_mutex_lock(&m->handle); }
static inline void void_mutex_unlock(VoidMutex* m) { pthread_mutex_unlock(&m->handle); }

static inline VoidThread void_thread_spawn(void* (*fn)(void*), void* arg) {
    VoidThread t; pthread_create(&t.handle, NULL, fn, arg); return t;
}
static inline void void_thread_join(VoidThread* t) { pthread_join(t->handle, NULL); }

/* A minimal bounded channel: single-producer/single-consumer ring buffer
 * guarded by a mutex + condition variable. Enough to demonstrate
 * message-passing concurrency; the standard library's `channel` module
 * documents richer variants (unbounded, multi-producer) built on top. */
#define DEFINE_VOID_CHANNEL(T) \
    typedef struct Channel_##T { \
        T* buf; int64_t cap, head, tail, count; \
        pthread_mutex_t lock; pthread_cond_t not_empty, not_full; \
    } Channel_##T; \
    static inline Channel_##T Channel_##T##_new(int64_t cap) { \
        Channel_##T c; c.buf = (T*)malloc(sizeof(T) * (size_t)cap); c.cap = cap; \
        c.head = c.tail = c.count = 0; \
        pthread_mutex_init(&c.lock, NULL); pthread_cond_init(&c.not_empty, NULL); pthread_cond_init(&c.not_full, NULL); \
        return c; \
    } \
    static inline void Channel_##T##_send(Channel_##T* c, T v) { \
        pthread_mutex_lock(&c->lock); \
        while (c->count == c->cap) pthread_cond_wait(&c->not_full, &c->lock); \
        c->buf[c->tail] = v; c->tail = (c->tail + 1) % c->cap; c->count++; \
        pthread_cond_signal(&c->not_empty); pthread_mutex_unlock(&c->lock); \
    } \
    static inline T Channel_##T##_recv(Channel_##T* c) { \
        pthread_mutex_lock(&c->lock); \
        while (c->count == 0) pthread_cond_wait(&c->not_empty, &c->lock); \
        T v = c->buf[c->head]; c->head = (c->head + 1) % c->cap; c->count--; \
        pthread_cond_signal(&c->not_full); pthread_mutex_unlock(&c->lock); \
        return v; \
    }

#endif /* VOID_RUNTIME_H */