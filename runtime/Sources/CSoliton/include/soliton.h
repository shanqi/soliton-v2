/* Soliton runtime C ABI. Status codes are stable; new codes are only appended. */
#ifndef SOLITON_H
#define SOLITON_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SOLITON_ABI_VERSION 0u

typedef enum {
    SOLITON_OK = 0,
    SOLITON_E_INVALID = 1,
    SOLITON_E_IO = 2,
    SOLITON_E_FORMAT = 3,
    SOLITON_E_UNSUPPORTED_OS = 4,
    SOLITON_E_RESIDENCY = 5,
    SOLITON_E_RUNTIME = 6,
    SOLITON_E_CAPACITY = 7,
    SOLITON_E_MEMORY = 8
} soliton_status;

/* The ABI version this library implements; bindings check it before any other call. */
uint32_t soliton_abi_version(void);

#ifdef __cplusplus
}
#endif

#endif /* SOLITON_H */
