#ifndef XC_UCI_H
#define XC_UCI_H

#include <stddef.h>
#include "net.h"

typedef struct {
    int batch;           /* MCTS positions evaluated together (config `threads`) */
    int overhead_ms;     /* config uci_move_overhead_ms */
    int delay_ms;        /* config uci_kaggle_delay_ms */
    int rollouts;        /* batches for a `go` without limits (config `rollouts`) */
    size_t tree_bytes;   /* search tree memory (config mcts_memory_kb) */
} EngineOptions;

int uci_loop(Net *net, const EngineOptions *o);

#endif
