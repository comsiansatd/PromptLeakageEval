#ifndef SECU_TA_H
#define SECU_TA_H
/* Our pipeline secure-world prototype: AES-GCM channel, KV cache held in secure memory, attention step */
#define TA_SECU_UUID { 0x5ec0b7a1, 0x2c4e, 0x4d8a, { 0x9b, 0x31, 0x6f, 0x2e, 0x11, 0x7a, 0xc4, 0x52 } }
#define CMD_SETKEY   0   /* memref key[32] */
#define CMD_LOAD     1   /* memref nonce|tag|ct of tokens*2*dim floats; value a=tokens b=dim */
#define CMD_STEP     2   /* memref in nonce|tag|ct(q, dim floats); memref out nonce|tag|ct(dim floats) */
#define CMD_ALLOCMAX 3   /* value out a=max bytes allocatable in 64 KiB chunks */
#define CMD_FREE     4
#endif
