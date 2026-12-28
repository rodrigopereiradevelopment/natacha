/**
 * bench_dp.cu — medicao isolada para decidir o data parallel em 2 GPUs.
 *
 * Reaproveita as classes/kernels de main_train_cuda_v2.cu (incluindo o
 * arquivo com main renomeado) sem alterar o caminho de treino nem os gates.
 *
 * Mede:
 *   1. bytes exatos de gradiente do modelo;
 *   2. all-reduce de 2 GPUs (sum de N floats) via cudaMemcpyPeerAsync quando
 *      cudaDeviceCanAccessPeer permite, e via host staging (pinned) como
 *      fallback; valida o resultado (1 + 2 = 3) e reporta ms/iteracao;
 *   3. tempo por passo com batch=8 em 1 GPU (forward+backward+sgd);
 *   4. tempo por passo de 2 GPUs em compute-only (4 seqs por GPU, concorrente);
 *   5. estimativa do ganho liquido: t_1gpu / (t_2gpu_compute + t_allreduce),
 *      assumindo gradientes em buffer contiguo (sem pack/unpack).
 *
 * Compilacao (Kaggle, sm_75):
 *   nvcc -std=c++17 -O3 -arch=sm_75 -I./src/embeddings -I./src/attention_eigen \
 *       -I./src/treino -I/usr/include/eigen3 \
 *       src/treino/bench_dp.cu src/attention_eigen/attention_eigen.cpp \
 *       -o bench_dp -lpthread -lcublas -lcudart
 *
 * Uso:
 *   ./bench_dp --pesos ckpt.bin \
 *       --vocab dados/embeddings/bpe_16k/vocab_16k.json \
 *       --holdout dados/corpus_mix/mix_holdout.txt \
 *       --batch 8 --steps 10 --warmup 2 --lr 3e-4
 */
#define main natacha_trainer_main
#include "main_train_cuda_v2.cu"
#undef main

#ifdef __CUDACC__

#include <condition_variable>
#include <mutex>

namespace bench_dp {

struct Barrier {
    std::mutex m;
    std::condition_variable cv;
    int count = 0;
    int generation = 0;
    int total = 0;

    explicit Barrier(int total_threads) : total(total_threads) {}

    void wait() {
        std::unique_lock<std::mutex> lk(m);
        const int gen = generation;
        if (++count == total) {
            count = 0;
            ++generation;
            cv.notify_all();
        } else {
            cv.wait(lk, [&]() { return generation != gen; });
        }
    }
};

struct GradInfo {
    std::vector<float*> ptrs;
    std::vector<size_t> elems;
    size_t total_elems = 0;
    size_t bytes_grads = 0;
};

static GradInfo collect_grads(CudaModelBuffers& b) {
    GradInfo g;
    auto add = [&](float* p, size_t n) {
        if (p == nullptr || n == 0) return;
        g.ptrs.push_back(p);
        g.elems.push_back(n);
        g.total_elems += n;
    };
    const int d = b.dim;
    const int V = b.vocab;
    const int ms = b.max_seq;
    add(b.d_d_emb, (size_t)V * d);
    add(b.d_d_pos, (size_t)ms * d);
    for (auto& bb : b.block_bufs) {
        const int ff = bb.ff_dim;
        add(bb.d_dWq, (size_t)d * d); add(bb.d_dbq, (size_t)d);
        add(bb.d_dWk, (size_t)d * d); add(bb.d_dbk, (size_t)d);
        add(bb.d_dWv, (size_t)d * d); add(bb.d_dbv, (size_t)d);
        add(bb.d_dWo, (size_t)d * d); add(bb.d_dbo, (size_t)d);
        add(bb.d_dW1, (size_t)ff * d); add(bb.d_db1, (size_t)ff);
        add(bb.d_dW2, (size_t)d * ff); add(bb.d_db2, (size_t)d);
        add(bb.d_dg1, (size_t)d); add(bb.d_dbeta1, (size_t)d);
        add(bb.d_dg2, (size_t)d); add(bb.d_dbeta2, (size_t)d);
    }
    add(b.d_dg_final, (size_t)d); add(b.d_dbeta_final, (size_t)d);
    add(b.d_dW_lm, (size_t)d * V); add(b.d_db_lm, (size_t)V);
    g.bytes_grads = g.total_elems * sizeof(float);
    return g;
}

__global__ void bench_fill_kernel(float* dst, float value, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) dst[i] = value;
}

__global__ void bench_add_kernel(float* a, const float* b, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) a[i] += b[i];
}

static bool check_all_close(const float* h, size_t n, float expected,
                            float& max_diff) {
    max_diff = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        const float d = std::fabs(h[i] - expected);
        if (d > max_diff) max_diff = d;
    }
    return max_diff <= 1e-5f;
}

struct AllReduceTiming {
    bool ok = false;
    bool p2p = false;
    double avg_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
    float verify_max_diff = -1.0f;
    std::string erro;
};

static bool enable_peer(int dev, int peer) {
    int can = 0;
    CUDA_CHECK(cudaSetDevice(dev));
    cudaError_t e = cudaDeviceCanAccessPeer(&can, dev, peer);
    if (e != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    if (!can) return false;
    e = cudaDeviceEnablePeerAccess(peer, 0);
    if (e != cudaSuccess && e != cudaErrorPeerAccessAlreadyEnabled) {
        cudaGetLastError();
        return false;
    }
    cudaGetLastError();
    return true;
}

static AllReduceTiming bench_allreduce_path(bool p2p, size_t n_elems,
                                            int iters, int warmup) {
    AllReduceTiming r;
    r.p2p = p2p;
    const size_t bytes = n_elems * sizeof(float);
    float *g0 = nullptr, *p0 = nullptr, *g1 = nullptr, *p1 = nullptr;
    float *h0 = nullptr, *h1 = nullptr;
    cudaStream_t s0 = nullptr, s1 = nullptr;

    try {
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMalloc(&g0, bytes));
        CUDA_CHECK(cudaMalloc(&p0, bytes));
        CUDA_CHECK(cudaStreamCreate(&s0));

        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaMalloc(&g1, bytes));
        CUDA_CHECK(cudaMalloc(&p1, bytes));
        CUDA_CHECK(cudaStreamCreate(&s1));

        CUDA_CHECK(cudaHostAlloc(&h0, bytes, cudaHostAllocDefault));
        CUDA_CHECK(cudaHostAlloc(&h1, bytes, cudaHostAllocDefault));

        const int block = 256;
        const int grid = (int)((n_elems + block - 1) / block);

        auto sync_both = [&]() {
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaStreamSynchronize(s0));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaStreamSynchronize(s1));
        };

        auto reset = [&]() {
            CUDA_CHECK(cudaSetDevice(0));
            bench_fill_kernel<<<grid, block, 0, s0>>>(g0, 1.0f, n_elems);
            bench_fill_kernel<<<grid, block, 0, s0>>>(p0, 0.0f, n_elems);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaSetDevice(1));
            bench_fill_kernel<<<grid, block, 0, s1>>>(g1, 2.0f, n_elems);
            bench_fill_kernel<<<grid, block, 0, s1>>>(p1, 0.0f, n_elems);
            CUDA_CHECK(cudaGetLastError());
            sync_both();
        };

        auto run_once = [&]() {
            if (p2p) {
                // Fase 1: cada GPU envia seu gradiente para o buffer peer da
                // outra (simultaneo). Fase 2: soma local g += peer.
                CUDA_CHECK(cudaSetDevice(0));
                CUDA_CHECK(cudaMemcpyPeerAsync(p0, 0, g1, 1, bytes, s0));
                CUDA_CHECK(cudaSetDevice(1));
                CUDA_CHECK(cudaMemcpyPeerAsync(p1, 1, g0, 0, bytes, s1));
                sync_both();
                CUDA_CHECK(cudaSetDevice(0));
                bench_add_kernel<<<grid, block, 0, s0>>>(g0, p0, n_elems);
                CUDA_CHECK(cudaGetLastError());
                CUDA_CHECK(cudaSetDevice(1));
                bench_add_kernel<<<grid, block, 0, s1>>>(g1, p1, n_elems);
                CUDA_CHECK(cudaGetLastError());
                sync_both();
            } else {
                // Fallback sem peer access: D2H das duas GPUs, soma no host,
                // H2D do resultado para as duas GPUs (staging pinned).
                CUDA_CHECK(cudaSetDevice(0));
                CUDA_CHECK(cudaMemcpyAsync(h0, g0, bytes,
                                           cudaMemcpyDeviceToHost, s0));
                CUDA_CHECK(cudaSetDevice(1));
                CUDA_CHECK(cudaMemcpyAsync(h1, g1, bytes,
                                           cudaMemcpyDeviceToHost, s1));
                sync_both();
                for (size_t i = 0; i < n_elems; ++i) h0[i] += h1[i];
                CUDA_CHECK(cudaSetDevice(0));
                CUDA_CHECK(cudaMemcpyAsync(g0, h0, bytes,
                                           cudaMemcpyHostToDevice, s0));
                CUDA_CHECK(cudaSetDevice(1));
                CUDA_CHECK(cudaMemcpyAsync(g1, h0, bytes,
                                           cudaMemcpyHostToDevice, s1));
                sync_both();
            }
        };

        reset();
        run_once();
        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaMemcpy(h0, g0, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaMemcpy(h1, g1, bytes, cudaMemcpyDeviceToHost));
        float md0 = 0.0f, md1 = 0.0f;
        const bool ok0 = check_all_close(h0, n_elems, 3.0f, md0);
        const bool ok1 = check_all_close(h1, n_elems, 3.0f, md1);
        r.verify_max_diff = std::max(md0, md1);
        if (!ok0 || !ok1) {
            r.erro = "verificacao 1+2=3 falhou (max_diff=" +
                     std::to_string(r.verify_max_diff) + ")";
            r.ok = false;
        } else {
            reset();
            for (int w = 0; w < warmup; ++w) run_once();

            double sum_ms = 0.0;
            double min_ms = 1e30;
            double max_ms = 0.0;
            for (int i = 0; i < iters; ++i) {
                const auto t0 = std::chrono::steady_clock::now();
                run_once();
                const auto t1 = std::chrono::steady_clock::now();
                const double ms =
                    std::chrono::duration<double, std::milli>(t1 - t0).count();
                sum_ms += ms;
                if (ms < min_ms) min_ms = ms;
                if (ms > max_ms) max_ms = ms;
            }
            r.avg_ms = sum_ms / (double)iters;
            r.min_ms = min_ms;
            r.max_ms = max_ms;
            r.ok = true;
        }

        if (s0) { cudaSetDevice(0); cudaStreamDestroy(s0); }
        if (s1) { cudaSetDevice(1); cudaStreamDestroy(s1); }
        if (g0) { cudaSetDevice(0); cudaFree(g0); }
        if (p0) { cudaSetDevice(0); cudaFree(p0); }
        if (g1) { cudaSetDevice(1); cudaFree(g1); }
        if (p1) { cudaSetDevice(1); cudaFree(p1); }
        if (h0) cudaFreeHost(h0);
        if (h1) cudaFreeHost(h1);
        cudaGetLastError();
    } catch (const std::exception& e) {
        r.ok = false;
        r.erro = e.what();
    }
    return r;
}

static double bench_step_1gpu(
    const Model& model,
    const std::vector<std::vector<std::vector<int>>>& lotes,
    int warmup, int steps, int batch, float lr) {
    CUDA_CHECK(cudaSetDevice(0));
    CudaContext ctx(0);
    CudaModelBuffers buf;
    buf.allocate(model);
    buf.upload_weights(model);
    const float escala = 1.0f / (float)batch;

    auto run_step = [&](const std::vector<std::vector<int>>& lote) {
        buf.zero_grads_device();
        for (const auto& seq : lote) {
            const int s = (int)seq.size();
            buf.allocate_activations(s);
            buf.upload_ids(seq);
            buf.forward_device(s, ctx.handle);
            buf.loss_backward_device(s, escala, ctx.handle);
        }
        buf.sgd_step_device(lr, ctx.handle);
        CUDA_CHECK(cudaDeviceSynchronize());
    };

    for (int w = 0; w < warmup; ++w) run_step(lotes[(size_t)w]);
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto t0 = std::chrono::steady_clock::now();
    for (int t = 0; t < steps; ++t) {
        run_step(lotes[(size_t)(warmup + t)]);
    }
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count() /
           (double)steps;
}

static double bench_step_2gpu_compute(
    const Model& model,
    const std::vector<std::vector<std::vector<int>>>& lotes,
    int warmup, int steps, int batch, float lr, bool& ok,
    std::string& erro) {
    ok = true;
    erro.clear();
    const int half = batch / 2;
    const float escala = 1.0f / (float)batch;
    Barrier barrier(2);
    double resultado[2] = {0.0, 0.0};
    std::mutex erro_mu;

    auto worker = [&](int g) {
        try {
            CUDA_CHECK(cudaSetDevice(g));
            CudaContext ctx(g);
            CudaModelBuffers buf;
            buf.allocate(model);
            buf.upload_weights(model);

            auto run_step = [&](const std::vector<std::vector<int>>& lote) {
                buf.zero_grads_device();
                for (int j = g * half; j < (g + 1) * half; ++j) {
                    const auto& seq = lote[(size_t)j];
                    const int s = (int)seq.size();
                    buf.allocate_activations(s);
                    buf.upload_ids(seq);
                    buf.forward_device(s, ctx.handle);
                    buf.loss_backward_device(s, escala, ctx.handle);
                }
                buf.sgd_step_device(lr, ctx.handle);
                CUDA_CHECK(cudaDeviceSynchronize());
            };

            barrier.wait();  // setup concluido
            for (int w = 0; w < warmup; ++w) run_step(lotes[(size_t)w]);
            barrier.wait();  // warmup concluido
            const auto t0 = std::chrono::steady_clock::now();
            for (int t = 0; t < steps; ++t) {
                run_step(lotes[(size_t)(warmup + t)]);
            }
            barrier.wait();  // todos os passos cronometrados concluidos
            const auto t1 = std::chrono::steady_clock::now();
            resultado[g] =
                std::chrono::duration<double, std::milli>(t1 - t0).count() /
                (double)steps;
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(erro_mu);
            ok = false;
            erro = e.what();
            barrier.wait();
        }
    };

    std::thread th0(worker, 0);
    std::thread th1(worker, 1);
    th0.join();
    th1.join();
    return std::max(resultado[0], resultado[1]);
}

}  // namespace bench_dp

int main(int argc, char** argv) {
    using namespace bench_dp;
    std::string pesos;
    std::string vocab = "dados/embeddings/bpe_16k/vocab_16k.json";
    std::string holdout = "dados/corpus_mix/mix_holdout.txt";
    int batch = 8;
    int steps = 10;
    int warmup = 2;
    int ar_iters = 20;
    int ar_warmup = 2;
    float lr = 3e-4f;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--pesos" && i + 1 < argc) pesos = argv[++i];
        else if (a == "--vocab" && i + 1 < argc) vocab = argv[++i];
        else if (a == "--holdout" && i + 1 < argc) holdout = argv[++i];
        else if (a == "--batch" && i + 1 < argc) batch = std::stoi(argv[++i]);
        else if (a == "--steps" && i + 1 < argc) steps = std::stoi(argv[++i]);
        else if (a == "--warmup" && i + 1 < argc) warmup = std::stoi(argv[++i]);
        else if (a == "--allreduce-iters" && i + 1 < argc)
            ar_iters = std::stoi(argv[++i]);
        else if (a == "--allreduce-warmup" && i + 1 < argc)
            ar_warmup = std::stoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr = std::stof(argv[++i]);
        else {
            std::cerr << "Opcao desconhecida: " << a << "\n";
            return 2;
        }
    }
    if (pesos.empty()) {
        std::cerr << "Uso: bench_dp --pesos CKPT [--vocab ...] [--holdout ...] "
                     "[--batch 8] [--steps 10] [--warmup 2]\n";
        return 2;
    }
    if (batch <= 0 || (batch % 2) != 0) {
        std::cerr << "ERRO: --batch deve ser positivo e par para 2 GPUs.\n";
        return 2;
    }
    if (steps <= 0 || warmup < 0 || ar_iters <= 0) {
        std::cerr << "ERRO: parametros de iteracao invalidos.\n";
        return 2;
    }

    int n_dev = 0;
    CUDA_CHECK(cudaGetDeviceCount(&n_dev));
    std::cout << "[bench] GPUs visiveis: " << n_dev << "\n";
    if (n_dev < 2) {
        std::cerr << "ERRO: o benchmark exige 2 GPUs visiveis.\n";
        return 1;
    }

    ModelConfig cfg;
    if (!load_config(pesos + ".json", cfg)) {
        std::cerr << "ERRO: config nao encontrado: " << pesos << ".json\n";
        return 1;
    }
    std::cout << "[bench] Config: vocab=" << cfg.vocab << " dim=" << cfg.dim
              << " layers=" << cfg.layers << " ff=" << cfg.ff
              << " max_seq=" << cfg.max_seq << " heads=" << cfg.heads << "\n";

    Model model(cfg.vocab, cfg.dim, cfg.layers, cfg.max_seq, cfg.ff,
                cfg.heads);
    if (!model.load_pesos(pesos)) {
        std::cerr << "ERRO: falha ao carregar pesos: " << pesos << "\n";
        return 1;
    }

    BPETokenizer tk;
    if (!tk.load(vocab)) {
        std::cerr << "ERRO: falha ao carregar vocab: " << vocab << "\n";
        return 1;
    }
    auto hold = load_data(holdout, tk, cfg.max_seq);
    if (hold.empty()) {
        std::cerr << "ERRO: holdout vazio: " << holdout << "\n";
        return 1;
    }

    // Mede os bytes de gradiente a partir da alocacao real do modelo.
    GradInfo grads;
    {
        CUDA_CHECK(cudaSetDevice(0));
        CudaModelBuffers probe;
        probe.allocate(model);
        grads = collect_grads(probe);
        const size_t alocado = probe.bytes_grads;
        probe.free_all();
        std::cout << "[bench] Gradientes: " << grads.total_elems << " floats = "
                  << grads.bytes_grads << " bytes ("
                  << std::fixed << std::setprecision(3)
                  << (double)grads.bytes_grads / (1024.0 * 1024.0)
                  << " MiB) por GPU; bytes_grads alocado=" << alocado << "\n";
        if (alocado != grads.bytes_grads) {
            std::cerr << "ERRO: soma dos tensores de gradiente difere de "
                         "bytes_grads.\n";
            return 1;
        }
        std::cout << "[bench] Trafego total do all-reduce (2 GPUs): P2P ~"
                  << (2.0 * grads.bytes_grads / (1024.0 * 1024.0))
                  << " MiB; host staging ~"
                  << (4.0 * grads.bytes_grads / (1024.0 * 1024.0))
                  << " MiB\n";
    }

    // Inicializa contextos das duas GPUs antes de testar peer access.
    for (int d = 0; d < 2; ++d) {
        CUDA_CHECK(cudaSetDevice(d));
        CUDA_CHECK(cudaFree(0));
    }
    const bool p2p_ok = enable_peer(0, 1) && enable_peer(1, 0);
    std::cout << "[bench] P2P cudaDeviceCanAccessPeer(0<->1): "
              << (p2p_ok ? "SIM" : "NAO (fallback host)") << "\n";

    const AllReduceTiming ar_host =
        bench_allreduce_path(false, grads.total_elems, ar_iters, ar_warmup);
    if (ar_host.ok) {
        std::cout << "[bench][allreduce HOST] verificacao=OK (max_diff="
                  << ar_host.verify_max_diff << ") avg=" << std::fixed
                  << std::setprecision(3) << ar_host.avg_ms << " ms min="
                  << ar_host.min_ms << " ms max=" << ar_host.max_ms << " ms\n";
    } else {
        std::cout << "[bench][allreduce HOST] FALHOU: " << ar_host.erro << "\n";
    }

    AllReduceTiming ar_p2p;
    if (p2p_ok) {
        ar_p2p = bench_allreduce_path(true, grads.total_elems, ar_iters,
                                      ar_warmup);
        if (ar_p2p.ok) {
            std::cout << "[bench][allreduce P2P] verificacao=OK (max_diff="
                      << ar_p2p.verify_max_diff << ") avg=" << std::fixed
                      << std::setprecision(3) << ar_p2p.avg_ms << " ms min="
                      << ar_p2p.min_ms << " ms max=" << ar_p2p.max_ms
                      << " ms\n";
        } else {
            std::cout << "[bench][allreduce P2P] FALHOU: " << ar_p2p.erro
                      << "\n";
        }
    }

    // Monta lotes de batch sequencias; usa as primeiras do holdout.
    const int total_steps = warmup + steps;
    std::vector<std::vector<std::vector<int>>> lotes((size_t)total_steps);
    size_t idx = 0;
    long tokens_lote = 0;
    for (int t = 0; t < total_steps; ++t) {
        lotes[(size_t)t].reserve((size_t)batch);
        for (int j = 0; j < batch; ++j) {
            const auto& seq = hold[idx % hold.size()];
            lotes[(size_t)t].push_back(seq);
            idx++;
            if (t >= warmup) tokens_lote += (long)seq.size();
        }
    }
    std::cout << "[bench] Lote: " << batch << " seqs, media "
              << std::setprecision(1)
              << (double)tokens_lote / (double)(steps * batch)
              << " tokens/seq (" << (double)tokens_lote / (double)steps
              << " tokens/passo); passos cronometrados=" << steps
              << " warmup=" << warmup << "\n";

    const double t1_ms = bench_step_1gpu(model, lotes, warmup, steps, batch,
                                         lr);
    std::cout << "[bench][passo 1 GPU] avg=" << std::fixed
              << std::setprecision(2) << t1_ms << " ms\n";

    bool ok2 = true;
    std::string erro2;
    const double t2_compute_ms = bench_step_2gpu_compute(
        model, lotes, warmup, steps, batch, lr, ok2, erro2);
    if (!ok2) {
        std::cerr << "ERRO: benchmark 2 GPUs falhou: " << erro2 << "\n";
        return 1;
    }
    std::cout << "[bench][passo 2 GPUs compute-only] avg=" << std::fixed
              << std::setprecision(2) << t2_compute_ms
              << " ms (speedup_compute=" << (t1_ms / t2_compute_ms)
              << "x)\n";

    auto reportar_estimativa = [&](const char* nome,
                                   const AllReduceTiming& ar) {
        if (!ar.ok) return;
        const double t2 = t2_compute_ms + ar.avg_ms;
        const double ganho = t1_ms / t2;
        std::cout << "[bench][estimativa 2 GPUs + allreduce " << nome
                  << "] passo=" << std::fixed << std::setprecision(2) << t2
                  << " ms -> ganho liquido=" << ganho << "x -> "
                  << (ganho >= 1.5 ? "APROVA (>=1.5x)"
                                   : "REJEITA (<1.5x; nao implementar)")
                  << "\n";
    };
    reportar_estimativa("HOST", ar_host);
    reportar_estimativa("P2P", ar_p2p);

    return 0;
}

#else
int main() {
    std::cerr << "bench_dp exige compilacao CUDA (nvcc).\n";
    return 1;
}
#endif
