/* Soliton runtime C ABI (design/11-runtime.md, architecture/interfaces.md). It is token-id based; tokenizers stay
 * with the caller.
 *
 * Contract:
 * - Status codes are stable; new codes are only appended.
 * - Option structs begin with `uint32_t size`, the caller's sizeof: fields past it take their defaults, and fields
 *   this library does not know are ignored. A NULL options pointer means every default.
 * - Every soliton_bundle_open and soliton_session_create has a matching close or destroy.
 * - A bundle may be shared by sessions on any threads; a session is used from one thread at a time. The step
 *   programs of one bundle's sessions run one at a time.
 * - On an error, soliton_last_error() names the step, component, function and model where it arose.
 *
 * ABI 2 (ADR-048) keeps every call of ABI 1 as it was and adds the speculative driver: a session asks for its driver
 * by name (`driver`), and a speculative session steps by soliton_speculate. Fields added to an option struct begin past
 * the end of its ABI 1 sizeof (a `reserved` field fills what was its tail padding), so an ABI 1 caller's struct never
 * reaches them.
 *
 * ABI 3 keeps every call of ABI 2 as it was and adds soliton_stop_tokens, the tokens a speculative session's steps
 * end at. It also refuses, with SOLITON_E_INVALID, every prefill and step of a session that an earlier call left
 * part-way, until soliton_reset: ABI 2 ran them on states its position did not describe.
 *
 * ABI 4 keeps every call of ABI 3 as it was and adds soliton_prefill_rows, a prompt that holds something other than
 * text (a picture, say) as rows the caller gives, and soliton_picture_rows and soliton_encode_picture, which make a
 * picture's rows by the bundle's picture encoder. The caller's drafts given with a prompt's last token are now verified
 * beside it: ABI 2 and 3 verified none there and gave one token. A caller that gives none there steps as before.
 *
 * ABI 5 keeps every call of ABI 4 as it was and adds soliton_prompt, a whole prompt to its first token in one call.
 *
 * ABI 6 keeps every call of ABI 5 as it was and adds soliton_prompt_drafts, the same with the caller's drafts of the
 * tokens after the prompt, checked beside its last token; and soliton_rewind and soliton_can_rewind, which take a
 * session back to an earlier position and say whether it can go. */
#ifndef SOLITON_H
#define SOLITON_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SOLITON_ABI_VERSION 6u

typedef enum {
    SOLITON_OK = 0,
    SOLITON_E_INVALID = 1,        /* a bad argument, or a call out of order */
    SOLITON_E_IO = 2,             /* a file that cannot be read */
    SOLITON_E_FORMAT = 3,         /* a bundle this runtime refuses */
    SOLITON_E_UNSUPPORTED_OS = 4, /* the bundle needs a newer OS */
    SOLITON_E_RESIDENCY = 5,      /* a function that does not load */
    SOLITON_E_RUNTIME = 6,        /* a Core ML call failed, or a step's values are not what its program expects */
    SOLITON_E_CAPACITY = 7,       /* the step would pass the session's KV capacity */
    SOLITON_E_MEMORY = 8          /* an allocation failed */
} soliton_status;

typedef struct soliton_bundle soliton_bundle;
typedef struct soliton_session soliton_session;

typedef enum {
    SOLITON_UNITS_CPU_AND_NE = 0, /* Core ML's cpuAndNeuralEngine (the default) */
    SOLITON_UNITS_CPU_ONLY = 1    /* Core ML's cpuOnly, for checks on any Mac */
} soliton_units;

typedef enum {
    SOLITON_KV_SURFACE = 0, /* KV caches on IOSurface-backed buffers where their layout allows (the default) */
    SOLITON_KV_HOST = 1     /* KV caches on page-aligned host memory */
} soliton_kv_buffers;

typedef enum {
    SOLITON_LOAD_AHEAD = 0,  /* a run loads the functions it calls on background threads, ahead of its calls (the
                                default): every eager one, and the next on-demand ones within `load_window` */
    SOLITON_LOAD_ON_CALL = 1 /* each function loads when a run first calls it; one on-demand function at a time */
} soliton_loading;

typedef enum {
    SOLITON_RESIDENT_VERIFY = 0,       /* a speculative session holds the verify program's functions and its drafter's,
                                          in place of the decode program's (step 2.9's set, the default); a prompt's
                                          last token goes through verify */
    SOLITON_RESIDENT_VERIFY_DECODE = 1, /* the decode program's too; a prompt's last token goes through decode,
                                          unless the caller's drafts go beside it */
    SOLITON_RESIDENT_ALL = 2           /* every session, speculative or not: each function a run has loaded, until the
                                          bundle closes, so a prompt after the first waits for no load; for a machine
                                          whose memory holds every function's weights at once. A library older than
                                          this value refuses it (SOLITON_E_INVALID) */
} soliton_resident;

typedef struct soliton_open_opts {
    uint32_t size;
    uint32_t compute_units;       /* a soliton_units */
    uint32_t verify_content_hash; /* nonzero: re-hash every file at open, as the bundle writer hashed them */
    uint32_t kv_buffers;          /* a soliton_kv_buffers */
    const char* component;        /* the component to run; NULL: "text" */
    uint32_t loading;             /* a soliton_loading */
    uint32_t load_window;         /* SOLITON_LOAD_AHEAD: on-demand functions a run holds at once, the one it calls and
                                     those loading ahead (1: one at a time, eager ones still ahead); 0: 2 */
    uint32_t load_threads;        /* SOLITON_LOAD_AHEAD: loads in flight at once; 0: 4 */
    uint32_t reserved;            /* ABI 2: ignored (ABI 1's tail padding) */
    uint32_t resident;            /* ABI 2: a soliton_resident, the functions speculative sessions hold between steps */
} soliton_open_opts;

typedef struct soliton_sampling {
    uint32_t size;
    float temperature;            /* 0: greedy (the default) */
    float top_p;                  /* in (0, 1]; 0 or 1 (the default): every token top_k keeps */
    uint32_t top_k;               /* 0 (the default): every token */
    uint64_t seed;                /* the random stream's seed */
} soliton_sampling;

typedef enum {
    SOLITON_PREFILL_PROGRAM = 0, /* by the bundle's prefill program (by decode steps where it has none): the default */
    SOLITON_PREFILL_AUTO = 1,    /* by decode steps when the decode program's functions are loaded and the runtime's
                                    measured costs reach the first token sooner that way, else by the prefill program;
                                    the route, and so the logits, then depend on what the runtime measured before */
    SOLITON_PREFILL_DECODE = 2   /* by decode steps */
} soliton_prefill_route;

typedef enum {
    SOLITON_DRIVER_AUTOREGRESSIVE = 0, /* one token a soliton_decode step (ABI 1's driver, the default) */
    SOLITON_DRIVER_SPECULATIVE = 1     /* soliton_speculate's steps (ADR-042): greedy sessions of a component with a
                                          verify program, prefilled by the prefill program */
} soliton_driver;

typedef enum {
    SOLITON_DRAFTER_BUNDLE = 0, /* the drafter component the bundle's speculative pipeline names (the MTP head) */
    SOLITON_DRAFTER_CALLER = 1  /* the caller's drafts, given to each soliton_speculate */
} soliton_drafter;

typedef struct soliton_session_opts {
    uint32_t size;
    uint32_t capacity;                /* the KV capacity, one of the bundle's buckets; 0: the largest */
    const soliton_sampling* sampling; /* the sampler of the step programs' host.sample; NULL: greedy */
    uint32_t prefill;                 /* a soliton_prefill_route */
    uint32_t reserved;                /* ABI 2: ignored (ABI 1's tail padding) */
    uint32_t driver;                  /* ABI 2: a soliton_driver; ask for SOLITON_DRIVER_AUTOREGRESSIVE by name */
    uint32_t drafter;                 /* ABI 2, SOLITON_DRIVER_SPECULATIVE: a soliton_drafter */
    uint32_t depth;                   /* ABI 2, SOLITON_DRIVER_SPECULATIVE: the drafts a step verifies at most, below
                                         the verify program's rows; 0: 4 with a drafter of the bundle that reads
                                         the target's KV caches, else 3, S-1's starting depth */
} soliton_session_opts;

/* Diagnostics only: the harness takes its timings with its own driver. Counts run from the session's creation or
 * its last reset. On return, `size` holds the bytes this library wrote (no more than the caller's size). */
typedef struct soliton_step_stats {
    uint32_t size;
    uint32_t reserved;
    uint64_t position;               /* tokens in the session's states */
    uint64_t decode_steps;
    uint64_t prefill_tokens;
    uint64_t predictions;            /* Core ML calls */
    uint64_t loads;                  /* functions loaded by this session's runs */
    uint64_t load_ns;                /* the time those loads took */
    uint64_t last_decode_ns;         /* the last decode step, start to end */
    uint64_t last_decode_predict_ns; /* the part of it inside Core ML calls */
    uint64_t last_prefill_ns;        /* the last prefill, start to end, its loads included */
    uint64_t kv_handovers;           /* KV caches handed to Core ML without a copy (IOSurface-backed), over calls */
    uint64_t load_wait_ns;           /* the time the session's runs waited for loads; load_ns less this overlapped */
    uint64_t prefill_decode_tokens;  /* prefilled tokens that went through decode steps */
    uint64_t speculative_steps;      /* ABI 2: soliton_speculate steps */
    uint64_t drafted_tokens;         /* drafts those steps verified */
    uint64_t accepted_tokens;        /* drafts they accepted */
    uint64_t emitted_tokens;         /* tokens they emitted: the accepted drafts and one more a step */
    uint64_t snapshots;              /* snapshots of the states other than the KV caches (rollback (iii)) */
    uint64_t restores;               /* snapshots put back before a step that replays rows */
    uint64_t replayed_rows;          /* rows those steps replayed */
    uint64_t last_speculate_ns;      /* the last soliton_speculate, start to end, its drafter's work included */
    uint64_t draft_ns;               /* the time the drafter took to propose, over every step */
} soliton_step_stats;

/* The ABI version this library implements; bindings check it before any other call. */
uint32_t soliton_abi_version(void);

/* The calling thread's last error message, "" if none; valid until that thread's next call into this library. */
const char* soliton_last_error(void);

/* Open the bundle directory at `path`: its manifest read and checked, its embedding table mapped. No function loads
 * until a step program runs or soliton_prepare is called. */
soliton_status soliton_bundle_open(const char* path, const soliton_open_opts* opts, soliton_bundle** out);
void soliton_bundle_close(soliton_bundle* b);

/* A session on an open bundle, its states zero at position 0. The session keeps the bundle open until it is
 * destroyed. A speculative session (driver SOLITON_DRIVER_SPECULATIVE) is refused unless it is greedy, prefills by the
 * prefill program, its component has a verify program at its capacity (and, with SOLITON_RESIDENT_VERIFY_DECODE, a
 * decode program), and, with SOLITON_DRAFTER_BUNDLE, a speculative pipeline names a drafter for it with extend and
 * draft programs (the first such pipeline). An autoregressive session ignores `depth`. */
soliton_status soliton_session_create(soliton_bundle* b, const soliton_session_opts* opts, soliton_session** out);
void soliton_session_destroy(soliton_session* s);

/* Load the functions the decode program calls and release every other one, a drafter's included, so that the first
 * decode step is timed like the rest; for a speculative session, the functions it holds between steps
 * (soliton_resident) and its drafter's. */
soliton_status soliton_prepare(soliton_session* s);

/* Every token of `tokens` into the states, by the session's prefill route: the prefill program over the bundle's
 * chunks, or decode steps (always where the bundle has no prefill program). It gives no logits and draws nothing from
 * the session's sampler; a prompt's last token goes through soliton_decode. The two routes compute the states by
 * different functions, so the logits that follow differ by their rounding. A speculative session prefills by the
 * prefill program (verify calls where the bundle has none), its drafter taking the prompt's hidden rows, and a
 * prompt's last token goes through soliton_speculate.
 *
 * A prefill or a step refused for its arguments or the KV capacity changes nothing. So does one of an autoregressive
 * session that fails before any of its calls wrote a state other than a KV cache (a function that does not load, say):
 * it may be made again. Any other failure leaves the session part-way through the call: its states hold some of the
 * call's tokens, which its position does not count, and every later soliton_prefill, soliton_decode and
 * soliton_speculate is refused with SOLITON_E_INVALID until soliton_reset. */
soliton_status soliton_prefill(soliton_session* s, const int32_t* tokens, size_t n);

/* ABI 4. As soliton_prefill, for a prompt some of whose tokens are placeholders, the tokens the bundle's embedding
 * lookups name as standing for something other than text: `rows` holds `n_rows` rows of `width` floats, one after
 * another, the row of each placeholder in the prompt's order, as the bundle's encoder for them gives it and in place
 * of an embedding. The rows are copied. Refused with SOLITON_E_INVALID, changing nothing, when the bundle names no
 * placeholder or has no prefill program, when `n_rows` is not the number of placeholders in `tokens`, or when `width`
 * is not the program's. A prompt with rows goes through the prefill program whatever the session's route. Without
 * rows (`n_rows` 0) it is soliton_prefill, where a placeholder has its own row of the embedding table. */
soliton_status soliton_prefill_rows(soliton_session* s, const int32_t* tokens, size_t n, const float* rows,
                                    size_t n_rows, size_t width);

/* ABI 5. The whole of a prompt into the states and `*out_token`, the token after it: soliton_prefill_rows of all but the
 * last token (or soliton_prefill, with `n_rows` 0), then that token's step, soliton_decode or a soliton_speculate that
 * emits one token, whose logits and token soliton_logits and soliton_sample then give. Where the bundle's programs allow
 * it, the prefill program reads the last token too and only the rest of its step runs: fewer calls for the same tokens,
 * whose logits differ by the two programs' rounding. A prompt that ends in a placeholder is refused. Fails as the calls
 * it stands for do. */
soliton_status soliton_prompt(soliton_session* s, const int32_t* tokens, size_t n, const float* rows, size_t n_rows,
                              size_t width, int32_t* out_token);

/* ABI 6. soliton_prompt with the caller's drafts of the first tokens after the prompt, for a caller that can tell how
 * an answer is likely to begin (a fixed form of answer, say). The `n_drafts` drafts are verified beside the prompt's
 * last token, as soliton_speculate verifies a step's: `*out_n` tokens go into `out_tokens`, which has room for
 * `max_tokens` (at least 1), the drafts the verifier's greedy choices accept and its choice after the last of them. The
 * position is then past the prompt and the accepted drafts; the last emitted token is the next soliton_speculate's
 * `token`. The tokens are those of soliton_prompt and the steps after it, whatever the drafts, but for the rounding
 * soliton_prompt names: a wrong one, and every draft after it, is dropped and leaves nothing behind. They may be given
 * to any speculative session: one with the bundle's drafter takes these here and its drafter's in the steps after.
 * Where the prefill program reads the prompt's last token (soliton_prompt), it reads the drafts in the rows its last
 * chunk has left, so they add no call. Drafts that do not fit are left out, not run in a call of their own: those past
 * the rows left in that chunk, the verify program's rows (one fewer than it has, whatever the session's depth), the KV
 * capacity or `max_tokens` - 1, and those from a placeholder token on. soliton_stats counts the drafts verified and
 * accepted. A draft that is one of soliton_stop_tokens ends the call as it ends a step. Without drafts (`n_drafts` 0;
 * `drafts` may then be NULL) it is soliton_prompt, on any session; with them, an autoregressive session refuses it with
 * SOLITON_E_INVALID, changing nothing. Fails as the calls it stands for do. */
soliton_status soliton_prompt_drafts(soliton_session* s, const int32_t* tokens, size_t n, const float* rows,
                                     size_t n_rows, size_t width, const int32_t* drafts, size_t n_drafts,
                                     int32_t* out_tokens, size_t max_tokens, size_t* out_n);

/* ABI 4. The rows a picture of `width` x `height` pixels takes in a prompt, as many as the placeholder tokens that
 * stand for it, and the floats of each: what the bundle's picture encoder (its component of kind `encoder`) makes of
 * a picture of that size, which it resizes to the most patches it takes with the picture's proportions. `n_rows` and
 * `row_width` may be NULL. Nothing loads. Refused with SOLITON_E_INVALID when the bundle has no picture encoder, or
 * for a size that has no pixels or a side past 65,536. */
soliton_status soliton_picture_rows(soliton_bundle* b, size_t width, size_t height, size_t* n_rows, size_t* row_width);

/* ABI 4. The rows of a picture, for soliton_prefill_rows: `pixels` holds 8 bits each of red, green and blue, row by
 * row from the top, `row_bytes` from the start of one row to the next (0: 3 * `width`, no gaps). `rows` has room for
 * `capacity` rows and takes `*n_rows` of them, soliton_picture_rows's number, one after another. The encoder runs on
 * the units its component asks for, the CPU and the GPU for one the bundle writer made for the GPU, or on the CPU
 * alone in a bundle opened with SOLITON_UNITS_CPU_ONLY. It loads at the first picture, which so takes longer, and stays
 * loaded until the bundle closes. Calls on one bundle take turns with each other, and may overlap its sessions'. */
soliton_status soliton_encode_picture(soliton_bundle* b, const uint8_t* pixels, size_t width, size_t height,
                                      size_t row_bytes, float* rows, size_t capacity, size_t* n_rows);

/* One decode step of `token` at the session's position: its logits, and the token the program samples. Refused on a
 * speculative session. A step that fails may leave the session part-way (soliton_prefill). */
soliton_status soliton_decode(soliton_session* s, int32_t token);

/* ABI 2. One step of a speculative session from `token`, the token at its position: the verify program checks
 * `token` and the drafts after it in one call, and the step emits the drafts its greedy choices accept and its choice
 * after the last of them, `*out_n` tokens into `out_tokens`, which has room for `max_tokens` (at least 1): the step
 * emits no more than that. The position advances past `token` and the accepted drafts; the last emitted token is the
 * next step's `token`. The drafts are the bundle drafter's (`drafts` NULL, `n_drafts` 0) or, with
 * SOLITON_DRAFTER_CALLER, the caller's: the step verifies as many as its depth, its call's rows (after any it replays,
 * rollback (iii)), the KV capacity and `max_tokens` - 1 allow. A prompt's last token's step (the first after a
 * prefill, a reset or the session's creation) verifies the caller's drafts too (ABI 4), but none of the bundle
 * drafter's (ADR-047). With no draft to verify, the token goes through verify with one live row, or through decode with
 * SOLITON_RESIDENT_VERIFY_DECODE. Refused on an autoregressive session. A step that fails past its arguments and the KV
 * capacity leaves the session part-way (soliton_prefill). */
soliton_status soliton_speculate(soliton_session* s, int32_t token, const int32_t* drafts, size_t n_drafts,
                                 int32_t* out_tokens, size_t max_tokens, size_t* out_n);

/* ABI 3. The tokens a speculative session's steps end at, `n` of them (0: none, the default; `tokens` may then be
 * NULL), in place of any set before; a reset keeps them. A step emits such a token last: a draft after it is not
 * accepted, however right, and is rolled back as a rejected one, so the position and the states are those of plain
 * decoding to that token. A caller that ends a turn at a token (an end-of-text id, say) names it here first: without
 * it, the step that emits the token may accept drafts after it, which the states then hold and the next turn follows.
 * Refused on an autoregressive session, whose steps emit one token each. */
soliton_status soliton_stop_tokens(soliton_session* s, const int32_t* tokens, size_t n);

/* The last decode step's float32 logits, n of them (the vocabulary); valid until the session's next call. After a
 * speculative step, the rows its emitted tokens were chosen from, one after another: n is their number times the
 * vocabulary. */
soliton_status soliton_logits(const soliton_session* s, const float** out, size_t* n);

/* A token from the last decode step's logits: with `params` NULL, the one the step program drew with the session's
 * sampler; otherwise a draw with `params` from the session's random stream. After a speculative step: its last
 * emitted token, or a draw from that token's row of logits. */
soliton_status soliton_sample(soliton_session* s, const soliton_sampling* params, int32_t* out_token);

/* Zero every state, start the sampler's stream again from its seed and return to position 0, as a new session; a
 * speculative session's drafter too. */
soliton_status soliton_reset(soliton_session* s);

/* ABI 6. Forget every token from `position` on: the session then holds the first `position` of the tokens it has read,
 * as if it had read no more, and goes on from there by any call. So a prompt that begins as the last one did need only
 * be given from where the two part, a picture's rows before that included, and a caller that cuts an answer short goes
 * on from the last token it keeps. No model runs. What comes after is what a session that has read those tokens alone
 * gives, but for the rounding soliton_prompt names where that one reads them in other calls: a prompt read again from
 * where a call of its first read began, or from a whole number of the bundle's prefill chunks after that, gives what
 * reading all of it anew gives, bit for bit; from any other position its tokens fall into other chunks. A step's last
 * emitted token is not in the states yet: after a step from `token` at position p that emitted n tokens, the session is
 * at p + n, and going back to p + k keeps `token` and the first k - 1 of them.
 * The logits and the token of the last step are gone, as after a prefill. The stop tokens stay, the sampler's stream
 * goes on where it was and soliton_stats goes on counting, at position 0 too: soliton_reset is what begins anew. The
 * bundle's drafter goes back with the session. It drafts again from the next step where `position` keeps a token that
 * the last call checked (a soliton_speculate, or a soliton_prompt_drafts with drafts), else from the one after it, as
 * after a prefill.
 * At the session's own position it changes nothing. Refused with SOLITON_E_INVALID, changing nothing, for a `position`
 * past the session's, on a session a failed call left part-way (until soliton_reset), and for any `position` on a
 * session that soliton_can_rewind says cannot. */
soliton_status soliton_rewind(soliton_session* s, size_t position);

/* ABI 6. Whether soliton_rewind takes the session back: `*out` is 1 where it does and 0 where it does not, from the
 * session's creation to its end. It does where every state of the session's component is a KV cache with a column for
 * each position of the capacity (in the bundle's manifest, `kind` "kv" and a "T" in `shape_per_layer`), whatever the
 * span a layer attends to. It does not where the component has conv or recurrent states, whose values hold every token
 * read, nor on a session with a bundle drafter that has KV caches of its own. */
soliton_status soliton_can_rewind(const soliton_session* s, uint32_t* out);

soliton_status soliton_stats(const soliton_session* s, soliton_step_stats* out);

#ifdef __cplusplus
}
#endif

#endif /* SOLITON_H */
