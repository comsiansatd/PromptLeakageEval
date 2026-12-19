#ifndef USER_TA_HEADER_DEFINES_H
#define USER_TA_HEADER_DEFINES_H
#include <secu_ta.h>
#define TA_UUID TA_SECU_UUID
#define TA_FLAGS (TA_FLAG_SINGLE_INSTANCE | TA_FLAG_INSTANCE_KEEP_ALIVE)
#define TA_STACK_SIZE (16 * 1024)
#ifndef SECU_HEAP
#define SECU_HEAP (12 * 1024 * 1024)
#endif
#define TA_DATA_SIZE SECU_HEAP
#define TA_VERSION "1.0"
#define TA_DESCRIPTION "Our pipeline secure KV prototype"
#endif
