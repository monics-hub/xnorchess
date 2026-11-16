/*
 * Step 2 of training: supervised learning on the prepared CCRL positions, the
 * same procedure as train.py:
 *
 *     xnorc train [--config <file>] [--resume] [--benchmark [N]]
 *
 *   value  : game result for the side to move (+1/0/-1), mean squared error
 *   policy : the move played, cross-entropy over the 4608 move indices
 *   loss   = value_loss_weight * value + policy; Adam; cosine learning rate
 *            from learning_rate to lr_final over all steps.
 *
 * Checkpoints: <models_dir>/<run_name>/epoch_<n>.ckpt and latest.ckpt.
 * latest.ckpt is also refreshed every `c_save_every_minutes` and when you press
 * Ctrl+C, so --resume continues from the exact batch where training stopped.
 */
#include "common.h"
#include "config.h"
#include "encode.h"
#include "net.h"

#include <fcntl.h>
#include <math.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

typedef struct { const Record *r; long n; } Data;

static int open_data(const char *split, Data *d) {
    char path[XC_PATH_MAX];
    snprintf(path, sizeof path, "%s/%s.bin", cfg_str("prepared_dir", "data/ccrl"), split);
    d->r = NULL;
    d->n = 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    struct stat st;
    fstat(fd, &st);
    if (st.st_size < (off_t)sizeof(Record)) { close(fd); return 0; }
    void *m = mmap(NULL, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m == MAP_FAILED) die("cannot map %s", path);
    madvise(m, st.st_size, MADV_RANDOM);
    d->r = m;
    d->n = st.st_size / sizeof(Record);
    return 1;
}

static double lr_at(long step, long total) {
    double lr0 = cfg_float("learning_rate", 0.001), lr1 = cfg_float("lr_final", 0.00005);
    double x = (double)(step < total ? step : total) / (total > 1 ? total : 1);
    return lr1 + 0.5 * (lr0 - lr1) * (1 + cos(M_PI * x));
}

/* ---- one batch --------------------------------------------------------------------- */
typedef struct {
    Net *net;
    int B;
    const int *policy;
    const float *target;
    double *ce, *correct;      /* per task */
    float scale;               /* 1/B for gradients, 0 = no gradients */
} LossJob;

#define LOSS_ROWS 8

static void loss_task(void *ctx, int task, int tid) {
    LossJob *J = ctx;
    Net *n = J->net;
    int b0 = task * LOSS_ROWS, b1 = b0 + LOSS_ROWS < J->B ? b0 + LOSS_ROWS : J->B;
    int stride = n->a.policy_fc ? 64 : n->N;
    double ce = 0, correct = 0;
    for (int b = b0; b < b1; b++) {
        const float *base = n->a.policy_fc ? n->logits + (size_t)b * POLICY_SIZE : n->logits + b * 64;
        float mx = -INFINITY;
        int arg = 0;
        for (int p = 0; p < NUM_MOVE_PLANES; p++)
            for (int s = 0; s < 64; s++) {
                float l = base[(size_t)p * stride + s];
                if (l > mx) { mx = l; arg = p * 64 + s; }
            }
        double sum = 0;
        for (int p = 0; p < NUM_MOVE_PLANES; p++)
            for (int s = 0; s < 64; s++) sum += exp(base[(size_t)p * stride + s] - mx);
        int t = J->policy[b];
        float lt = base[(size_t)(t >> 6) * stride + (t & 63)];
        ce += log(sum) + mx - lt;
        correct += arg == t;
        if (J->scale > 0) {
            size_t off = n->a.policy_fc ? (size_t)b * POLICY_SIZE : (size_t)b * 64;
            float *g = n->glogits + off;
            float inv = (float)(1.0 / sum);
            for (int p = 0; p < NUM_MOVE_PLANES; p++)
                for (int s = 0; s < 64; s++) {
                    size_t i = (size_t)p * stride + s;
                    g[i] = expf(base[i] - mx) * inv * J->scale;
                }
            g[(size_t)(t >> 6) * stride + (t & 63)] -= J->scale;
        }
    }
    J->ce[task] = ce;
    J->correct[task] = correct;
}

typedef struct { double value_mse, policy_ce, top1; } Metrics;

static int *g_policy;
static float *g_target;

static void load_batch(Net *n, const Data *d, const long *idx, int B) {
    int N = B * 64;
    for (int b = 0; b < B; b++) {
        const Record *r = &d->r[idx[b]];
        record_planes(r, n->in + b * 64, N);
        g_policy[b] = r->policy;
        g_target[b] = r->value;
    }
}

/* forward (+ backward and Adam step when lr > 0); returns the batch metrics */
static Metrics run_batch(Net *n, int B, float value_weight, float lr, long t) {
    int train = lr > 0;
    if (train) net_zero_grad(n);
    net_forward(n, B, train);
    double vsum = 0;
    for (int b = 0; b < B; b++) {
        float diff = n->value[b] - g_target[b];
        vsum += diff * diff;
        if (train) n->gvalue[b] = value_weight * 2.0f * diff / B;
    }
    int tasks = (B + LOSS_ROWS - 1) / LOSS_ROWS;
    double ce[tasks], correct[tasks];
    LossJob J = {n, B, g_policy, g_target, ce, correct, train ? 1.0f / B : 0.0f};
    pool_run(tasks, loss_task, &J);
    Metrics m = {vsum / B, 0, 0};
    for (int i = 0; i < tasks; i++) m.policy_ce += ce[i], m.top1 += correct[i];
    m.policy_ce /= B;
    m.top1 /= B;
    if (train) {
        net_backward(n, B);
        net_adam_step(n, lr, t);
    }
    return m;
}

static Metrics validate(Net *n, const Data *d, long count, int B) {
    Metrics tot = {0, 0, 0};
    if (!d->n) return tot;
    if (count > d->n) count = d->n;
    /* fixed random subset (seed 12345), the same every epoch */
    long *idx = xmalloc(count * sizeof(long));
    Rng r;
    rng_seed(&r, 12345);
    if (count == d->n) for (long i = 0; i < count; i++) idx[i] = i;
    else {
        /* Floyd's algorithm would need a set; a partial shuffle of a lazily built index works */
        long *perm = xmalloc(d->n * sizeof(long));
        for (long i = 0; i < d->n; i++) perm[i] = i;
        for (long i = 0; i < count; i++) {
            long k = i + (long)rng_below(&r, d->n - i), t = perm[i];
            perm[i] = perm[k]; perm[k] = t;
            idx[i] = perm[i];
        }
        free(perm);
    }
    for (long s = 0; s < count; s += B) {
        int b = (int)(count - s < B ? count - s : B);
        load_batch(n, d, idx + s, b);
        Metrics m = run_batch(n, b, 1.0f, 0, 0);
        tot.value_mse += m.value_mse * b;
        tot.policy_ce += m.policy_ce * b;
        tot.top1 += m.top1 * b;
    }
    free(idx);
    tot.value_mse /= count;
    tot.policy_ce /= count;
    tot.top1 /= count;
    return tot;
}

static volatile sig_atomic_t g_stop;
static void on_signal(int sig) { (void)sig; g_stop = 1; }

static void make_order(long *order, long n, long seed, int epoch) {
    Rng r;
    rng_seed(&r, (uint64_t)seed * 1000003ULL + (uint64_t)epoch);
    for (long i = 0; i < n; i++) order[i] = i;
    for (long i = n - 1; i > 0; i--) {
        long k = (long)rng_below(&r, i + 1), t = order[i];
        order[i] = order[k]; order[k] = t;
    }
}

static void benchmark(Net *n, const Data *d, int B, int steps) {
    Rng r;
    rng_seed(&r, 0);
    long *idx = xmalloc(B * sizeof(long));
    if (!d->n) printf("(no prepared data yet: timing on random positions)\n");
    double t0 = 0;
    for (int s = 0; s < steps + 3; s++) {
        if (s == 3) t0 = now_sec();
        if (d->n) {
            for (int b = 0; b < B; b++) idx[b] = (long)rng_below(&r, d->n);
            load_batch(n, d, idx, B);
        } else {
            for (long i = 0; i < (long)NUM_PLANES * B * 64; i++) n->in[i] = rng_uniform(&r) < 0.1 ? 1.0f : 0.0f;
            for (int b = 0; b < B; b++) {
                g_policy[b] = (int)rng_below(&r, POLICY_SIZE);
                g_target[b] = (float)((int)rng_below(&r, 3) - 1);
            }
        }
        run_batch(n, B, 1.0f, 1e-4f, s + 1);
    }
    double total_t = now_sec() - t0, rate = steps * (double)B / total_t;
    if (getenv("XC_PROFILE")) {
        double sum = 0;
        for (int i = 0; i < 7; i++) sum += net_prof[i];
        printf("time per batch: %.1f ms\n", 1000 * total_t / steps);
        for (int i = 0; i < 7; i++)
            printf("  %-12s %6.1f ms\n", net_prof_names[i], 1000 * net_prof[i] / (steps + 3));
        printf("  %-12s %6.1f ms\n", "other", 1000 * (total_t - sum * steps / (steps + 3)) / steps);
    }
    long epochs = cfg_int("num_epochs", 10);
    printf("training speed: %.0f positions/s  (batch %d, %d threads)\n", rate, B, pool_threads());
    if (d->n)
        printf("one epoch = %ld positions = %.2f h; %ld epochs = %.1f h\n", d->n, d->n / rate / 3600, epochs,
               d->n * (double)epochs / rate / 3600);
    else {
        long games = cfg_int("max_train_games", 0);
        long per = cfg_int("positions_per_game", 10);
        double npos = (double)(games ? games : 2000000) * (per ? per : 80);
        printf("with the current data settings (~%.0f positions): one epoch ~ %.2f h, %ld epochs ~ %.1f h\n", npos,
               npos / rate / 3600, epochs, npos * epochs / rate / 3600);
    }
    free(idx);
}

static void check_arch(Net *n, const char *path) {
    Arch cfg;
    arch_from_config(&cfg);
    if (!arch_equal(&cfg, &n->a)) {
        arch_print_mismatch(&n->a, &cfg, path);
        exit(1);
    }
}

int cmd_train(int argc, char **argv) {
    int resume = 0, bench = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--resume")) resume = 1;
        else if (!strcmp(argv[i], "--benchmark")) {
            bench = 30;
            if (i + 1 < argc && argv[i + 1][0] != '-') bench = atoi(argv[++i]);
        } else die("unknown option %s (use --resume or --benchmark [N])", argv[i]);
    }
    pool_init((int)cfg_int("num_threads", 8));
    int B = (int)cfg_int("batch_size", 256);
    char run_dir[XC_PATH_MAX], latest[XC_PATH_MAX], path[XC_PATH_MAX];
    path_join(run_dir, sizeof run_dir, cfg_str("models_dir", "models"), cfg_str("run_name", "run"));
    path_join(latest, sizeof latest, run_dir, "latest.ckpt");
    printf("config: %s\nrun:    %s\n", CFG.file, run_dir);

    Data train, val;
    open_data("train", &train);
    open_data("test", &val);
    g_policy = xmalloc(B * sizeof(int));
    g_target = xmalloc(B * sizeof(float));

    int start_epoch = 0;
    long start_batch = 0, step = 0;
    Net *n;
    if (resume) {
        if (!file_exists(latest)) die("nothing to resume: %s does not exist", latest);
        n = net_load_any(latest, B, 1, &start_epoch, &start_batch, &step);
        check_arch(n, latest);
        printf("resumed %s: epoch %d, batch %ld, step %ld\n", latest, start_epoch + 1, start_batch, step);
    } else if (cfg_bool("load_from_existing_model", 0)) {
        cfg_c_model(path, sizeof path);
        n = net_load_any(path, B, 1, NULL, NULL, NULL);
        check_arch(n, path);
        Param *pp = n->params;
        for (int i = 0; i < n->np; i++)                 /* weights only: fresh optimizer */
            if (pp[i].m) { memset(pp[i].m, 0, pp[i].n * 4); memset(pp[i].v, 0, pp[i].n * 4); }
        printf("starting from the weights of %s\n", path);
    } else {
        Arch a;
        arch_from_config(&a);
        n = net_create(&a, B, 1);
        net_init_random(n, (uint64_t)cfg_int("seed", 1));
    }
    char desc[256];
    arch_describe(&n->a, desc, sizeof desc);
    printf("network: %s, %zu trainable values, %d threads\n", desc, net_trainable_count(n), pool_threads());

    if (bench) { benchmark(n, &train, B, bench); return 0; }
    if (!train.n)
        die("no training data in %s. Run `xnorc prepare` (or ./xnor.sh prepare_ccrl.py) first.",
            cfg_str("prepared_dir", "data/ccrl"));

    int epochs = (int)cfg_int("num_epochs", 10), log_every = (int)cfg_int("log_every", 200);
    long steps_per_epoch = train.n / B, total = steps_per_epoch * epochs, seed = cfg_int("seed", 1);
    float vw = (float)cfg_float("value_loss_weight", 1.0);
    double save_every = cfg_float("c_save_every_minutes", 15) * 60;
    printf("training positions: %ld; validation: %ld; %ld batches per epoch\n", train.n, val.n, steps_per_epoch);
    if (mkdirs(run_dir)) die("cannot create %s", run_dir);
    char history[XC_PATH_MAX];
    path_join(history, sizeof history, run_dir, "history_c.jsonl");
    signal(SIGINT, on_signal);
    signal(SIGTERM, on_signal);

    long *order = xmalloc(train.n * sizeof(long));
    double last_save = now_sec();
    for (int epoch = start_epoch; epoch < epochs; epoch++) {
        make_order(order, train.n, seed, epoch);
        double t0 = now_sec(), t_log = now_sec(), sv = 0, sp = 0, sa = 0;
        int count = 0;
        long b = epoch == start_epoch ? start_batch : 0;
        for (; b < steps_per_epoch; b++) {
            float lr = (float)lr_at(step, total);
            load_batch(n, &train, order + b * B, B);
            Metrics m = run_batch(n, B, vw, lr, step + 1);
            sv += m.value_mse; sp += m.policy_ce; sa += m.top1;
            count++;
            step++;
            if (count == log_every || b == steps_per_epoch - 1) {
                double rate = count * (double)B / (now_sec() - t_log);
                double left = (steps_per_epoch - b - 1) * (double)B / rate;
                printf("epoch %d/%d  batch %ld/%ld  value %.4f  policy %.4f  top1 %.1f%%  lr %.2e  "
                       "%.0f pos/s  ~%.0f min left in epoch\n", epoch + 1, epochs, b + 1, steps_per_epoch,
                       sv / count, sp / count, 100 * sa / count, lr_at(step, total), rate, left / 60);
                fflush(stdout);
                sv = sp = sa = 0;
                count = 0;
                t_log = now_sec();
            }
            if (g_stop || (save_every > 0 && now_sec() - last_save > save_every)) {
                net_save_ckpt(n, latest, epoch, b + 1, step);
                last_save = now_sec();
                if (g_stop) {
                    printf("stopped: saved %s (epoch %d, batch %ld of %ld).\n"
                           "Continue with the same command plus --resume.\n",
                           latest, epoch + 1, b + 1, steps_per_epoch);
                    return 0;
                }
            }
        }
        Metrics v = validate(n, &val, cfg_int("val_positions", 100000), B);
        if (val.n)
            printf("epoch %d validation: value MSE %.4f  policy CE %.4f  move accuracy %.1f%%  (%.1f min)\n",
                   epoch + 1, v.value_mse, v.policy_ce, 100 * v.top1, (now_sec() - t0) / 60);
        snprintf(path, sizeof path, "%s/epoch_%d.ckpt", run_dir, epoch + 1);
        net_save_ckpt(n, path, epoch + 1, 0, step);
        net_save_ckpt(n, latest, epoch + 1, 0, step);
        last_save = now_sec();
        FILE *h = fopen(history, "a");
        if (h) {
            if (val.n)
                fprintf(h, "{\"epoch\": %d, \"step\": %ld, \"validation\": {\"value_mse\": %.6f, "
                           "\"policy_ce\": %.6f, \"policy_top1\": %.6f}, \"implementation\": \"c\"}\n",
                        epoch + 1, step, v.value_mse, v.policy_ce, v.top1);
            else
                fprintf(h, "{\"epoch\": %d, \"step\": %ld, \"validation\": null, \"implementation\": \"c\"}\n",
                        epoch + 1, step);
            fclose(h);
        }
        printf("saved %s/epoch_%d.ckpt and latest.ckpt\n", run_dir, epoch + 1);
        fflush(stdout);
    }
    free(order);
    return 0;
}

/* xnorc trainstep <in.ckpt> <out.ckpt> <lr> <split> <index>...: one training step on
 * the given records, for comparing with PyTorch (tests/compare_with_python.py). */
int cmd_trainstep(int argc, char **argv) {
    if (argc < 6) die("usage: xnorc trainstep <in.ckpt> <out.ckpt> <lr> <train|test> <index>...");
    pool_init((int)cfg_int("num_threads", 8));
    int B = argc - 5;
    Data d;
    if (!open_data(argv[4], &d)) die("no prepared %s data", argv[4]);
    Net *n = net_load_any(argv[1], B, 1, NULL, NULL, NULL);
    long *idx = xmalloc(B * sizeof(long));
    for (int i = 0; i < B; i++) idx[i] = atol(argv[5 + i]);
    g_policy = xmalloc(B * sizeof(int));
    g_target = xmalloc(B * sizeof(float));
    load_batch(n, &d, idx, B);
    Metrics m = run_batch(n, B, (float)cfg_float("value_loss_weight", 1.0), (float)atof(argv[3]), 1);
    printf("value_mse %.8f policy_ce %.8f top1 %.6f\n", m.value_mse, m.policy_ce, m.top1);
    net_save_ckpt(n, argv[2], 0, 0, 1);
    return 0;
}
