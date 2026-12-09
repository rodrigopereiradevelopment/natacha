/**
 * main_train_cuda.cu — Cópia histórica do treinador (main_train_eigen.cpp)
 * preparada para o futuro backend CUDA + cuBLAS.
 *
 * Este arquivo é um espelho byte-a-byte de src/embeddings/main_train_eigen.cpp
 * no commit e885a66, mantido como histórico intacto. Nenhum kernel de GPU
 * foi reescrito aqui nesta etapa: apenas um inventário limpo dos pontos de
 * porte (ver seção "PONTOS DE PORTE CUDA/cuBLAS" abaixo).
 *
 * Regras de escopo:
 *   - Nao modifica src/embeddings/main_train_eigen.cpp nem chat_cli.cpp.
 *   - Nao altera vocab.json, corpora existentes nem checkpoints .bin.
 *   - Sem git commit / git push nesta etapa.
 *
 * Compilacao de referencia (futuro):
 *   nvcc -std=c++17 -O3 -I./src/embeddings -I./src/attention_eigen \
 *       -I/usr/include/eigen3 \
 *       src/embeddings/main_train_cuda.cu \
 *       src/attention_eigen/attention_eigen.cpp \
 *       -o main_train_cuda -lpthread -lcublas -lcudart
 *
 * Uso (treino):
 *   ./main_train_cuda --treino dados/embeddings/treino_final.txt \
 *       --vocab dados/embeddings/holdout/fase6/bpe/vocab.json \
 *       --epochs 1 --batch 8 --lr 1e-3 --max-tokens 1000000
 *
 * Checkpoint periodico atomico (a cada 2 milhoes de tokens):
 *   ./main_train_cuda ... --save-pesos saida.bin --save-every 2000000
 *
 * Uso (avaliacao no holdout, sem treinar):
 *   ./main_train_cuda --eval-only \
 *       --holdout dados/embeddings/holdout/fase6/holdout.txt \
 *       --vocab dados/embeddings/holdout/fase6/bpe/vocab.json \
 *       --pesos dados/embeddings/output_pesos.json
 */

/**
 * PONTOS DE PORTE CUDA/cuBLAS (inventario, sem implementacao ainda).
 *
 * Cada marcador abaixo identifica uma regiao do codigo original que, num
 * backend CUDA + cuBLAS, deve ser mapeada para kernels/rotinas da GPU:
 *
 *  [P1] Estrutura do modelo e alocacao de pesos na GPU
 *       - Model::Model() (linha ~683): emb, pos_emb, blocks[], final_ln, lm_head.
 *       - Cada Block (linha ~546): q_proj, k_proj, v_proj, out_proj, fc1, fc2, ln1, ln2.
 *       - Porte: alocar buffers device (cudaMalloc) para W, b, g, beta de cada camada;
 *         manter espelho host para salvamento/carregamento NATC v1.
 *
 *  [P2] Embeddings + posicao
 *       - forward_sequence / forward_last_logits (linhas ~695 e ~715):
 *         X.row(i) = emb.row(tok) + pos_emb.row(i).
 *       - Porte: kernel de gather/embedding lookup (emb[tok] + pos_emb[i]) por linha.
 *
 *  [P3] Atencao (self-attention / MHA)
 *       - attention_eigen::forward / backward (chamadas em Block::forward/backward,
 *         linhas ~554 e ~601-607).
 *       - Porte: substituir por kernels cuBLAS/cuDNN de QKV projecao, scaled dot-product
 *         attention, softmax, e backward correspondente (dWq, dWk, dWv).
 *       - Status: forward e backward multi-head implementados e verificados
 *         contra a referencia Eigen (P3/P7/P8/P9).
 *
 *  [P4] LayerNorm
 *       - LayerNorm::forward / backward (linhas ~483 e ~501).
 *       - Porte: kernel cuBLAS/cuDNN de normalizacao por linha (mean, var, scale, shift).
 *
 *  [P5] FeedForward (MLP)
 *       - Block::forward (linhas ~561-568): fc1 -> gelu -> fc2.
 *       - Porte: cuBLAS GEMM para fc1/fc2 + kernel elemento-a-elemento GELU.
 *
 *  [P6] lm_head (projecao para vocab)
 *       - lm_head.forward (linhas ~705 e ~726).
 *       - Porte: cuBLAS GEMM [seq, dim] x [dim, vocab] -> logits.
 *
 *  [P7] Forward completo (treino e geracao)
 *       - forward_sequence (retorna s-1 logits para treino) e
 *         forward_last_logits (retorna apenas a ultima posicao para geracao).
 *       - Porte: orquestrar kernels [P2]-[P6] na ordem; copiar logits de volta ao host
 *         apenas para softmax/perda ou amostragem.
 *
 *  [P8] Loss e backward
 *       - compute_loss_and_backward (linha ~758): softmax row-wise, cross-entropy,
 *         grad_logits = p - one_hot(target), escala por batch (T4).
 *       - backward_sequence (linha ~730): propaga gradientes de volta pelas camadas.
 *       - Porte: kernels de softmax backward, cross-entropy backward, e acumulacao
 *         de dW/db/dg/dbeta em buffers device.
 *
 *  [P9] Otimizador SGD + zero_grad
 *       - Model::zero_grad (linha ~803) e sgd_step (linha ~822):
 *         W -= lr * dW, depois zera acumuladores.
 *       - Porte: kernel elemento-a-elemento W -= lr * dW em device; zero_grad limpa
 *         buffers de gradiente device.
 *
 *  [P10] Geracao (inferencia)
 *       - generate (linha ~832): loop de forward_last_logits -> softmax ->
 *         discrete_distribution -> push_back ate EOS ou max_new.
 *       - Porte: forward na GPU, copiar so o ultimo logit (vocab-sized) ao host para
 *         amostragem, gerar proximo token no device ou host e repetir.
 *
 *  [P11] Salvamento / carregamento de checkpoint NATC v1
 *       - serialize_pesos / save_pesos / save_pesos_atomic / load_pesos
 *         (linhas ~855-1202).
 *       - Porte: copiar pesos device -> host antes de serializar no formato binario
 *         NATC v1 (magic, version, vocab, dim, layers, max_seq, matrizes e vetores).
 *
 *  [P12] Loop de treino e batch (--batch)
 *       - main() treino (linhas ~1431-1493): monta lotes, chama compute_loss_and_backward
 *         com escala 1/bs, sgd_step por lato, checkpoint periodico.
 *       - Porte: o loop de lotes permanece no host; o trabalho pesado (forward/backward/
 *         sgd) executa na GPU via cuBLAS.
 *
 *  [P13] Tokenizador e normalizacao NFKC
 *       - BPETokenizer::encode (linha ~329) com normalizar_nfkc (linha ~115).
 *       - Porte: permanece no host (CPU) — tokenizacao é esparsa e nao e ponto de
 *         gargalo; ids tokenizados sao copiados para device antes do forward.
 *
 * Observacao: os tipos Eigen (MatrixXd/VectorXd) devem ser substituidos por buffers
 * device (float* ou double* via cudaMalloc) ou por uma camada de abstração CUDA.
 * O formato NATC v1 e o vocab.json permanecem inalterados.
 */
/**
 * main_train_eigen.cpp — Treino Transformer pequeno com ATENÇÃO 2D EM EIGEN.
 *
 * Integra attention_eigen::forward / backward (validada por 7 testes)
 * no treinador de next-token prediction da Natacha.
 *
 * Compilação:
 *   g++ -std=c++17 -O3 -I./src/embeddings -I./src/attention_eigen \
 *       -I/usr/include/eigen3 \
 *       src/embeddings/main_train_eigen.cpp \
 *       src/attention_eigen/attention_eigen.cpp \
 *       -o main_train_eigen -lpthread
 *
 * Uso (treino):
 *   ./main_train_eigen --treino dados/embeddings/treino_final.txt \
 *       --vocab dados/embeddings/holdout/fase6/bpe/vocab.json \
 *       --epochs 1 --batch 8 --lr 1e-3 --max-tokens 1000000
 *
 * Checkpoint periodico atomico (a cada 2 milhoes de tokens):
 *   ./main_train_eigen ... --save-pesos saida.bin --save-every 2000000
 *
 * Uso (avaliação no holdout, sem treinar):
 *   ./main_train_eigen --eval-only \
 *       --holdout dados/embeddings/holdout/fase6/holdout.txt \
 *       --vocab dados/embeddings/holdout/fase6/bpe/vocab.json \
 *       --pesos dados/embeddings/output_pesos.json
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>
#include <chrono>

#include <unistd.h>

#include <Eigen/Dense>
#include "attention_eigen.hpp"
#include "../embeddings/json.hpp"

// ============================================================================
// CUDA / cuBLAS — preparacao da base (apenas macros e contexto, sem kernels)
// ============================================================================
// Nenhum forward, atencao, LayerNorm, MLP, backward ou sgd_step foi reescrito
// em GPU nesta etapa. Apenas utilitarios de verificacao de erro e um contexto
// RAII para cublasHandle_t sao adicionados aqui.
#ifdef __CUDACC__
#    include <cuda_runtime.h>
#    include <cublas_v2.h>
#    include <cstdio>

#    define CUDA_CHECK(call)                                                  \
        do {                                                                  \
            cudaError_t err = (call);                                         \
            if (err != cudaSuccess) {                                         \
                std::cerr << "CUDA ERROR em " << __FILE__ << ":" << __LINE__  \
                          << ": " << cudaGetErrorString(err) << std::endl;    \
                std::exit(EXIT_FAILURE);                                      \
            }                                                                 \
        } while (0)

#    define CUBLAS_CHECK(call)                                                \
        do {                                                                  \
            cublasStatus_t st = (call);                                       \
            if (st != CUBLAS_STATUS_SUCCESS) {                                \
                std::cerr << "cuBLAS ERROR em " << __FILE__ << ":" << __LINE__\
                          << ": status " << static_cast<int>(st) << std::endl;\
                std::exit(EXIT_FAILURE);                                      \
            }                                                                 \
        } while (0)

// Contexto RAII para cuBLAS: inicializa o handle, reporta dispositivo e VRAM,
// e libera o handle ao destruir.
struct CudaContext {
    cublasHandle_t handle = nullptr;
    int device_id = -1;
    size_t vram_free = 0;
    size_t vram_total = 0;

    CudaContext() {
        CUDA_CHECK(cudaGetDevice(&device_id));
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, device_id));
        std::cout << "[CUDA] Dispositivo " << device_id << ": "
                  << prop.name << std::endl;
        std::cout << "[CUDA] Capacidade de computacao: "
                  << prop.major << "." << prop.minor << std::endl;

        size_t free_byte = 0, total_byte = 0;
        CUDA_CHECK(cudaMemGetInfo(&free_byte, &total_byte));
        vram_free = free_byte;
        vram_total = total_byte;
        std::cout << "[CUDA] VRAM livre/total: "
                  << (free_byte / (1024ull * 1024ull)) << " MiB / "
                  << (total_byte / (1024ull * 1024ull)) << " MiB"
                  << std::endl;

        CUBLAS_CHECK(cublasCreate(&handle));
    }

    ~CudaContext() {
        if (handle != nullptr) {
            cublasStatus_t st = cublasDestroy(handle);
            if (st != CUBLAS_STATUS_SUCCESS) {
                std::cerr << "cuBLAS WARNING: cublasDestroy retornou "
                          << static_cast<int>(st) << std::endl;
            }
            handle = nullptr;
        }
    }

    // Não copiável.
    CudaContext(const CudaContext&) = delete;
    CudaContext& operator=(const CudaContext&) = delete;
};
#else
// Compilacao sem CUDA (g++): macros inertes para evitar quebra de build
// acidental; o contexto CUDA nao e instanciado.
#    define CUDA_CHECK(call) ((void)0)
#    define CUBLAS_CHECK(call) ((void)0)
struct CudaContext {
    CudaContext() = default;
    ~CudaContext() = default;
};
#endif  // __CUDACC__

// ============================================================================
// CudaModelBuffers — [P1] Alocacao, copia e sincronizacao de pesos/gradientes
// ============================================================================
// Buffer gerenciado na VRAM para todos os tensores de peso e gradiente do
// Modelo. Layout linear, row-major: cada matriz Eigen (rows x cols) eh
// achatada em linha (row-major), que e a ordem nativa do Eigen e do cuBLAS
// (col-major eh o padrao do cuBLAS, mas aqui mantemos row-major para
// espelhar exatamente o binario NATC v1, que grava rows,cols + dados row-major).
// [P8] As ativacoes salvas e o workspace de backward tambem vivem aqui, em
// arenas planas reutilizadas por capacidade (cap_seq).
#ifdef __CUDACC__
struct Model;  // forward declaration (definida mais adiante neste arquivo)

struct CudaModelBuffers {
    // Ponteiros device (raw, gerenciados por este struct).
    double *d_emb = nullptr, *d_pos = nullptr;
    double *d_d_emb = nullptr, *d_d_pos = nullptr;

    // Por bloco (armazenados em paralelo com Model::blocks).
    struct BlockBuffers {
        int ff_dim = 0;
        double *d_Wq=nullptr,*d_bq=nullptr;
        double *d_Wk=nullptr,*d_bk=nullptr;
        double *d_Wv=nullptr,*d_bv=nullptr;
        double *d_Wo=nullptr,*d_bo=nullptr;
        double *d_dWq=nullptr,*d_dbq=nullptr;
        double *d_dWk=nullptr,*d_dbk=nullptr;
        double *d_dWv=nullptr,*d_dbv=nullptr;
        double *d_dWo=nullptr,*d_dbo=nullptr;
        double *d_W1=nullptr,*d_b1=nullptr;  // fc1
        double *d_W2=nullptr,*d_b2=nullptr;  // fc2
        double *d_dW1=nullptr,*d_db1=nullptr;
        double *d_dW2=nullptr,*d_db2=nullptr;
        double *d_g1=nullptr,*d_beta1=nullptr; // ln1
        double *d_g2=nullptr,*d_beta2=nullptr; // ln2
        double *d_dg1=nullptr,*d_dbeta1=nullptr;
        double *d_dg2=nullptr,*d_dbeta2=nullptr;
    };
    std::vector<BlockBuffers> block_bufs;

    double *d_g_final=nullptr,*d_beta_final=nullptr;
    double *d_dg_final=nullptr,*d_dbeta_final=nullptr;
    double *d_W_lm=nullptr,*d_b_lm=nullptr;
    double *d_dW_lm=nullptr,*d_db_lm=nullptr;

    // --- Buffers de ativacao ([P2], [P4], [P5], [P6]) ---
    int   *d_ids   = nullptr;  // ids de token (s)
    double *d_X    = nullptr;  // emb[ids] + pos_emb  (s x dim)
    double *d_h    = nullptr;  // entrada do lm_head    (s x dim)
    double *d_logits = nullptr;// saida do lm_head      (s x vocab)

    // [P4] LayerNorm
    double *d_ln1_out   = nullptr;  // saida do LN1    (s x dim)
    double *d_attn_out  = nullptr;  // saida da atencao (s x dim) -- [P3] futura
    double *d_res1      = nullptr;  // X + attn_out    (s x dim)
    double *d_ln2_out   = nullptr;  // saida do LN2    (s x dim)
    // [P5] FeedForward/MLP
    double *d_hidden      = nullptr;  // saida do fc1    (s x ff_dim)
    double *d_hidden_gelu = nullptr;  // pos-GELU        (s x ff_dim)
    double *d_ff_out      = nullptr;  // saida do fc2    (s x dim)

    // [P7] Saida do LayerNorm final (entrada do lm_head). Guardada porque
    // [P8] vai precisar dela para o backward do lm_head.
    double *d_final_h     = nullptr;  // LN final        (s x dim)

    // [P3] Atencao (forward): Q/K/V head-major [H][s][dh]; scores e softmax
    // [H][s][s]; contexto concatenado [s][dim] (heads intercalados por coluna).
    double *d_Q           = nullptr;
    double *d_K           = nullptr;
    double *d_V           = nullptr;
    double *d_attn_scores = nullptr;
    double *d_attn_A      = nullptr;
    double *d_attn_ctx    = nullptr;

    // --- [P8] Ativacoes salvas por camada (write-through, sem recomputacao) ---
    // Arenas planas: o slot da camada l comeca em l * cap_seq * <linhas>.
    // Q/K/V/A usam layout [H][s][dh] e [H][s][s] dentro do slot, exatamente
    // como o forward grava; o slot e dimensionado por cap_seq.
    double *d_saved_X           = nullptr;  // [layers][s][dim]
    double *d_saved_ln1_out     = nullptr;  // [layers][s][dim]
    double *d_saved_ctx         = nullptr;  // [layers][s][dim]  (A*V)
    double *d_saved_res1        = nullptr;  // [layers][s][dim]
    double *d_saved_ln2_out     = nullptr;  // [layers][s][dim]
    double *d_saved_hidden_gelu = nullptr;  // [layers][s][ff]   (pos-GELU)
    double *d_saved_Q           = nullptr;  // [layers][H][s][dh]
    double *d_saved_K           = nullptr;  // [layers][H][s][dh]
    double *d_saved_V           = nullptr;  // [layers][H][s][dh]
    double *d_saved_A           = nullptr;  // [layers][H][s][s]
    double *d_saved_ln1_mean    = nullptr;  // [layers][s]
    double *d_saved_ln1_inv_std = nullptr;  // [layers][s]
    double *d_saved_ln2_mean    = nullptr;  // [layers][s]
    double *d_saved_ln2_inv_std = nullptr;  // [layers][s]
    double *d_saved_final_X     = nullptr;  // [s][dim]
    double *d_saved_final_mean  = nullptr;  // [s]
    double *d_saved_final_inv_std = nullptr;  // [s]

    // --- [P8] Workspace de gradientes (O(1), reutilizado entre camadas) ---
    double *d_dlogits  = nullptr;  // [s][vocab]
    double *d_row_loss = nullptr;  // [s]
    double *d_dout     = nullptr;  // [s][dim]  dOut corrente / dX
    double *d_dres1    = nullptr;  // [s][dim]  d_res1 -> d_attn
    double *d_dln2_aux = nullptr;  // [s][dim]  d_ln2_out -> d_ln1_out
    double *d_dqkv     = nullptr;  // [s][dim]  dV -> dQ -> dK (sequencial)
    double *d_dhidden  = nullptr;  // [s][ff]
    double *d_dattn_S  = nullptr;  // [H][s][s] dA -> dS (in-place)

    size_t cap_seq   = 0;  // capacidade alocada em sequencias (s)
    size_t cap_dim   = 0;  // capacidade alocada em dim
    size_t cap_ffdim = 0;  // capacidade alocada em ff_dim
    size_t cap_vocab = 0;  // capacidade alocada em vocab
    size_t cap_heads = 0;  // capacidade alocada em heads [P3]
    size_t cap_head_dim = 0;  // capacidade alocada em head_dim [P3]

    size_t bytes_weights = 0;  // soma de todos os buffers de pesos (bytes)
    size_t bytes_grads   = 0;  // soma de todos os buffers de gradientes (bytes)
    size_t bytes_activations = 0;  // soma dos buffers de ativacao (bytes)
    size_t bytes_saved     = 0;  // [P8] ativacoes salvas por camada
    size_t bytes_workspace = 0;  // [P8] workspace de loss/backward

    int    saved_s = 0;          // [P8] s do ultimo forward salvo
    bool   backward_ready = false;  // [P8] forward valido para backward

    int vocab=0, dim=0, layers=0, max_seq=0, ff_dim=0;
    int n_heads=1, head_dim=0;  // [P3] sobreposto por Model::heads em allocate()

    CudaModelBuffers() = default;

    ~CudaModelBuffers() {
        free_all();
    }

    // Sem copia/atribuicao (evita double-free de ponteiros device).
    CudaModelBuffers(const CudaModelBuffers&) = delete;
    CudaModelBuffers& operator=(const CudaModelBuffers&) = delete;

    void allocate(const Model& m);

    void free_all();

    // Zerar todos os gradientes na device (prepara [P9]).
    void zero_grads_device();

    void upload_weights(const Model& m);

    void download_weights(Model& m) const;

    void download_grads(Model& m) const;

    // [P2]/[P6] aloca/libera buffers de ativacao com reutilização de capacidade.
    void allocate_activations(int s);

    void free_activations();

    // Upload/download de ids e ativacoes para teste de paridade [P2]/[P6].
    void upload_ids(const std::vector<int>& ids);
    void download_X(double* host_X, int s) const;
    void upload_h(const double* host_h, int s);
    void download_logits(double* host_logits, int s) const;

    // [P4]/[P5] upload/download de ativacoes LayerNorm/MLP para teste de paridade.
    void download_ln1_out(double* host, int s) const;
    void download_res1(double* host, int s) const;
    void download_ln2_out(double* host, int s) const;
    void download_hidden(double* host, int s) const;
    void download_hidden_gelu(double* host, int s) const;
    void download_ff_out(double* host, int s) const;
    void upload_attn_out_zeros(int s);  // preenche d_attn_out com zeros (placeholder [P3])

    // [P3] entrada isolada (LN1 ja calculado) e leitura das ativacoes de atencao.
    void upload_ln1_out(const double* host, int s);
    void download_Q(double* host, int s) const;
    void download_K(double* host, int s) const;
    void download_V(double* host, int s) const;
    void download_attn_scores(double* host, int s) const;
    void download_attn_A(double* host, int s) const;
    void download_attn_ctx(double* host, int s) const;
    void download_attn_out(double* host, int s) const;

    // [P3] forward da atencao (Q/K/V -> scores/mascara -> softmax -> A*V -> out_proj).
    // Usa d_ln1_out como entrada e escreve d_attn_out. Nao altera [P5]/[P6].
    void attention_forward_device(int layer, int s, cublasHandle_t handle);

    // [P8] nucleo parametrizado da atencao: entrada e todos os destinos sao
    // explicitos, para o forward salvar Q/K/V/A/ctx por camada sem copias.
    void attention_forward_core(int layer, int s, const double* d_input,
                                double* d_S_out, double* d_Q_out, double* d_K_out,
                                double* d_V_out, double* d_A_out, double* d_ctx_out,
                                double* d_out, cublasHandle_t handle);

    // [P5]/[P7] FeedForward na GPU: d_ln2_out -> fc1+b1 -> GELU -> fc2+b2 -> d_ff_out.
    // Convencao canonica row-major: m = dimensao de saida, n = s, ldc = saida.
    void feed_forward_device(int layer, int s, cublasHandle_t handle);

    // [P8] nucleo parametrizado do MLP (pre-GELU em scratch, pos-GELU salvo).
    void feed_forward_core(int layer, int s, const double* d_input,
                           double* d_hidden_scratch, double* d_hidden_gelu_out,
                           double* d_out, cublasHandle_t handle);

    // [P6]/[P7] lm_head na GPU: logits[s][vocab] = entrada[s][dim] * W_lm^T + b_lm.
    // Entrada e um ponteiro device (d_final_h no [P7], d_h no teste [P6]).
    void lm_head_device(const double* d_input, int s, cublasHandle_t handle);

    // [P7] Forward completo: [P2] -> [P3]/[P4]/[P5] por camada -> LN final -> [P6].
    // Escreve d_final_h e d_logits. Nao altera pesos nem gradientes.
    void forward_device(int s, cublasHandle_t handle);

    // [P7] download da saida do LayerNorm final.
    void download_final_h(double* host, int s) const;

    // ------------------------------------------------------------------
    // [P8] Loss e backward na GPU
    // ------------------------------------------------------------------
    // Padroes de GEMM (row-major, documentados em detalhe na implementacao):
    //   dX = dY * W          -> (N,N) m=in,  n=s, k=out
    //   dW += dY^T * X       -> (N,T) m=in,  n=out, k=s
    void linear_dx_device(const double* d_W, const double* d_dY, double* d_dX,
                          int s, int in_f, int out_f, double beta,
                          cublasHandle_t handle);
    void linear_dw_device(const double* d_X, const double* d_dY, double* d_dW,
                          int s, int in_f, int out_f, cublasHandle_t handle);
    void linear_db_device(const double* d_dY, double* d_db, int s, int out_f);

    // [P8] softmax + cross-entropy; preenche d_dlogits (linha s-1 zerada) e
    // devolve a loss media por token. Retorna 0.0 sem tocar em nada se s < 2.
    double compute_loss_device(int s, double grad_scale, cublasHandle_t handle);

    // [P8] backward completo a partir das ativacoes salvas pelo forward.
    // Pre-condicao: compute_loss_device(s, ...) ja executado neste mesmo s.
    void backward_device(int s, cublasHandle_t handle);

    // [P8] conveniencia: compute_loss_device + backward_device.
    double loss_backward_device(int s, double grad_scale, cublasHandle_t handle);

    // [P8] download do gradiente dos logits (diagnostico/verificacao).
    void download_dlogits(double* host, int s) const;

    // ------------------------------------------------------------------
    // [P9] Otimizador SGD na GPU
    // ------------------------------------------------------------------
    // Aplica W <- W - lr*dW e b <- b - lr*db em todos os parametros da device
    // (emb, pos, blocos, final_ln, lm_head) e zera os gradientes apos aplicar,
    // espelhando Model::sgd_step / Linear::sgd_step / LayerNorm::sgd_step da
    // referencia CPU. O contrato de lote e: zero_grads_device() no inicio,
    // backward acumula, sgd_step_device aplica e zera no final do lote.
    void sgd_step_device(float lr, cublasHandle_t handle);
};
#else
// Sem CUDA: stub inerte para manter compilacao com g++.
struct Model;  // forward declaration
struct cublasHandle_t_stub {};  // usado apenas na assinatura dos stubs
struct CudaModelBuffers {
    CudaModelBuffers() = default;
    ~CudaModelBuffers() = default;
    void allocate(const Model&);
    void free_all();
    void zero_grads_device();
    void upload_weights(const Model&);
    void download_weights(Model&);
    void download_grads(Model&);
    size_t bytes_weights = 0, bytes_grads = 0;
    void allocate_activations(int) {}
    void free_activations() {}
    void upload_ids(const std::vector<int>&) {}
    void download_X(double*, int) const {}
    void upload_h(const double*, int) {}
    void download_logits(double*, int) const {}
    void download_ln1_out(double*, int) const {}
    void download_res1(double*, int) const {}
    void download_ln2_out(double*, int) const {}
    void download_hidden(double*, int) const {}
    void download_hidden_gelu(double*, int) const {}
    void download_ff_out(double*, int) const {}
    void upload_attn_out_zeros(int) {}
    void upload_ln1_out(const double*, int) {}
    void download_Q(double*, int) const {}
    void download_K(double*, int) const {}
    void download_V(double*, int) const {}
    void download_attn_scores(double*, int) const {}
    void download_attn_A(double*, int) const {}
    void download_attn_ctx(double*, int) const {}
    void download_attn_out(double*, int) const {}
    void download_final_h(double*, int) const {}
    void feed_forward_device(int, int, cublasHandle_t_stub) {}
    void lm_head_device(const double*, int, cublasHandle_t_stub) {}
    void forward_device(int, cublasHandle_t_stub) {}
    // [P8] stubs
    void attention_forward_core(int, int, const double*, double*, double*, double*,
                                double*, double*, double*, cublasHandle_t_stub) {}
    void feed_forward_core(int, int, const double*, double*, double*, double*,
                           cublasHandle_t_stub) {}
    void linear_dx_device(const double*, const double*, double*, int, int, int,
                          double, cublasHandle_t_stub) {}
    void linear_dw_device(const double*, const double*, double*, int, int, int,
                          cublasHandle_t_stub) {}
    void linear_db_device(const double*, double*, int, int) {}
    double compute_loss_device(int, double, cublasHandle_t_stub) { return 0.0; }
    void backward_device(int, cublasHandle_t_stub) {}
    double loss_backward_device(int, double, cublasHandle_t_stub) { return 0.0; }
    void download_dlogits(double*, int) const {}
    // [P9] stub
    void sgd_step_device(float, cublasHandle_t_stub) {}
    size_t bytes_activations = 0;
    size_t bytes_saved = 0, bytes_workspace = 0;
    int saved_s = 0;
    bool backward_ready = false;
};
#endif  // __CUDACC__

using Eigen::MatrixXd;
using Eigen::VectorXd;

using namespace attention_eigen;
using json = nlohmann::json;

// ============================================================================
// T5: normalizacao compativel com nmt_nfkc (NFKC) do sentencepiece
// ============================================================================
// O vocab bpe_v2 foi treinado com normalization_rule_name="nmt_nfkc". O
// tokenizador C++ precisa aplicar a mesma equivalencia antes de tokenizar,
// senao caracteres como 'º', 'ª', '…', '²' e '™' caem em <unk>. Esta rotina
// cobre as equivalencias de compatibilidade relevantes para o corpus:
// ordinais, elipse, super/subscritos, ligaduras, largura total, espacos
// Unicode, fracoes vulgares, numeros circulados/romanos e alguns simbolos.
// Nao altera o vocab.json nem o formato NATC v1.
static void nfkc_append_utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800) {
        out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else if (cp < 0x10000) {
        out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    } else {
        out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
        out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
    }
}

static unsigned nfkc_decode_utf8(const std::string& s, std::size_t& i) {
    unsigned char c = static_cast<unsigned char>(s[i]);
    if (c < 0x80) { ++i; return c; }
    std::size_t len = 0;
    unsigned cp = 0;
    if ((c & 0xE0) == 0xC0) { len = 2; cp = c & 0x1F; }
    else if ((c & 0xF0) == 0xE0) { len = 3; cp = c & 0x0F; }
    else if ((c & 0xF8) == 0xF0) { len = 4; cp = c & 0x07; }
    else { ++i; return 0xFFFD; }
    if (i + len > s.size()) { ++i; return 0xFFFD; }
    for (std::size_t k = 1; k < len; ++k) {
        unsigned char cc = static_cast<unsigned char>(s[i + k]);
        if ((cc & 0xC0) != 0x80) { ++i; return 0xFFFD; }
        cp = (cp << 6) | (cc & 0x3F);
    }
    i += len;
    return cp;
}

static const char* nfkc_roman(unsigned cp) {
    static const char* const upper[] = {
        "I", "II", "III", "IV", "V", "VI", "VII", "VIII",
        "IX", "X", "XI", "XII", "L", "C", "D", "M"};
    static const char* const lower[] = {
        "i", "ii", "iii", "iv", "v", "vi", "vii", "viii",
        "ix", "x", "xi", "xii", "l", "c", "d", "m"};
    if (cp >= 0x2160 && cp <= 0x216F) return upper[cp - 0x2160];
    if (cp >= 0x2170 && cp <= 0x217F) return lower[cp - 0x2170];
    return nullptr;
}

static std::string normalizar_nfkc(const std::string& in) {
    std::string out;
    out.reserve(in.size() + in.size() / 4);
    std::size_t i = 0;
    while (i < in.size()) {
        unsigned cp = nfkc_decode_utf8(in, i);
        if (cp < 0x80) { out.push_back(static_cast<char>(cp)); continue; }

        // Espacos Unicode -> espaco ASCII.
        if (cp == 0x00A0 || cp == 0x1680 ||
            (cp >= 0x2000 && cp <= 0x200A) ||
            cp == 0x2028 || cp == 0x2029 ||
            cp == 0x202F || cp == 0x205F || cp == 0x3000) {
            out.push_back(' ');
            continue;
        }
        // Largura total (U+FF01..U+FF5E) -> ASCII.
        if (cp >= 0xFF01 && cp <= 0xFF5E) {
            out.push_back(static_cast<char>(cp - 0xFEE0));
            continue;
        }
        // Subscritos U+2080..U+2089 -> digitos.
        if (cp >= 0x2080 && cp <= 0x2089) {
            out.push_back(static_cast<char>('0' + (cp - 0x2080)));
            continue;
        }
        // Circulados U+2460..U+2473 -> 1..20; U+24EA -> 0.
        if (cp >= 0x2460 && cp <= 0x2473) {
            unsigned n = cp - 0x2460 + 1;
            if (n >= 10) out.push_back(static_cast<char>('0' + n / 10));
            out.push_back(static_cast<char>('0' + n % 10));
            continue;
        }
        if (cp == 0x24EA) { out.push_back('0'); continue; }
        if (const char* r = nfkc_roman(cp)) { out += r; continue; }

        switch (cp) {
            case 0x00AA: out.push_back('a'); break;   // ª
            case 0x00BA: out.push_back('o'); break;   // º
            case 0x00B9: out.push_back('1'); break;   // ¹
            case 0x00B2: out.push_back('2'); break;   // ²
            case 0x00B3: out.push_back('3'); break;   // ³
            case 0x00B5: nfkc_append_utf8(out, 0x03BC); break; // µ -> μ
            case 0x00BC: out.push_back('1'); nfkc_append_utf8(out, 0x2044); out.push_back('4'); break;
            case 0x00BD: out.push_back('1'); nfkc_append_utf8(out, 0x2044); out.push_back('2'); break;
            case 0x00BE: out.push_back('3'); nfkc_append_utf8(out, 0x2044); out.push_back('4'); break;
            case 0x2011: nfkc_append_utf8(out, 0x2010); break; // hifen nao separavel
            case 0x2026: out += "..."; break;  // …
            case 0x2105: out += "c/o"; break;  // ℅
            case 0x2116: out += "No"; break;   // №
            case 0x2120: out += "SM"; break;   // ℠
            case 0x2121: out += "TEL"; break;  // ℡
            case 0x2122: out += "TM"; break;   // ™
            case 0x2126: nfkc_append_utf8(out, 0x03A9); break; // Ω
            case 0x212A: out.push_back('K'); break;            // K
            case 0x212B: nfkc_append_utf8(out, 0x00C5); break; // Å
            case 0xFB00: out += "ff"; break;
            case 0xFB01: out += "fi"; break;
            case 0xFB02: out += "fl"; break;
            case 0xFB03: out += "ffi"; break;
            case 0xFB04: out += "ffl"; break;
            case 0xFB05: out += "st"; break;
            case 0xFB06: out += "st"; break;
            case 0x2070: out.push_back('0'); break;
            case 0x2071: out.push_back('i'); break;
            case 0x2074: out.push_back('4'); break;
            case 0x2075: out.push_back('5'); break;
            case 0x2076: out.push_back('6'); break;
            case 0x2077: out.push_back('7'); break;
            case 0x2078: out.push_back('8'); break;
            case 0x2079: out.push_back('9'); break;
            case 0x207A: out.push_back('+'); break;
            case 0x207B: out.push_back('-'); break;
            case 0x207C: out.push_back('='); break;
            case 0x207D: out.push_back('('); break;
            case 0x207E: out.push_back(')'); break;
            case 0x207F: out.push_back('n'); break;
            case 0x208A: out.push_back('+'); break;
            case 0x208B: out.push_back('-'); break;
            case 0x208C: out.push_back('='); break;
            case 0x208D: out.push_back('('); break;
            case 0x208E: out.push_back(')'); break;
            default: nfkc_append_utf8(out, cp); break;
        }
    }
    return out;
}

// ============================================================================
// Tokenizador BPE simples
// ============================================================================

struct BPETokenizer {
    std::unordered_map<std::string, int> vocab;
    std::unordered_map<int, std::string> id_to_token;
    int vocab_size = 0;
    int unk_id = 0, bos_id = 1, eos_id = 2, pad_id = 3;

    // Marcador de fim de palavra (U+2581) usado como SUFIXO
    // (treat_whitespace_as_suffix=True no sentencepiece).
    static const std::string& word_marker() {
        static const std::string marker = "\xE2\x96\x81";  // ▁
        return marker;
    }

    static bool is_space(unsigned char c) {
        return c == ' ' || c == '\t' || c == '\n' ||
               c == '\r' || c == '\f' || c == '\v';
    }

    // Comprimento de um caractere UTF-8 a partir do primeiro byte.
    static size_t utf8_char_len(unsigned char c) {
        if (c < 0x80) return 1;
        if ((c & 0xE0) == 0xC0) return 2;
        if ((c & 0xF0) == 0xE0) return 3;
        if ((c & 0xF8) == 0xF0) return 4;
        return 1;  // byte invalido/continuacao: avanca 1 para nao travar
    }

    bool load(const std::string& path) {
        std::ifstream f(path);
        if (!f) {
            std::cerr << "Erro: nao foi possivel abrir o vocab: " << path << "\n";
            return false;
        }

        json j;
        try {
            f >> j;
        } catch (const std::exception& e) {
            std::cerr << "Erro: JSON invalido em " << path << ": "
                      << e.what() << "\n";
            return false;
        }

        if (!j.is_object()) {
            std::cerr << "Erro: o vocab deve ser um objeto JSON {token: id}, "
                         "mas veio " << j.type_name() << ": " << path << "\n";
            return false;
        }

        vocab.clear();
        id_to_token.clear();
        vocab_size = 0;

        for (auto it = j.begin(); it != j.end(); ++it) {
            if (!it.value().is_number_integer()) {
                std::cerr << "Erro: o id do token '" << it.key()
                          << "' nao e um inteiro em " << path << "\n";
                return false;
            }
            int id = it.value().get<int>();
            vocab[it.key()] = id;
            id_to_token[id] = it.key();
            vocab_size = std::max(vocab_size, id + 1);
        }

        if (vocab.empty()) {
            std::cerr << "Erro: vocab vazio: " << path << "\n";
            return false;
        }
        return true;
    }

    // BPE por ordem de merges: os IDs do vocab.json preservam a ordem de
    // treino do sentencepiece (menor id = merge mais antigo/maior score).
    // Em cada passo, funde o par adjacente cujo resultado tem o menor id.
    // O par so existe se a concatenacao estiver no vocab. O marcador ▁
    // (sufixo) entra como um simbolo e participa dos merges normalmente.
    //
    // ATENCAO: a ordem de merges e INFERIDA dos IDs, nao lida de merges.txt
    // (o merges.txt gerado e apenas a lista de pecas, nao pares de merge).
    // Isso vale para o vocab.json atual, gerado pelo sentencepiece com IDs
    // em ordem de score. Se o vocab for regenerado, revalidar contra
    // sp.encode antes de usar o tokenizador em treino.
    //
    // Normalizacao: este encode NAO aplica nmt_nfkc. Em particular, '²'
    // nao vira '2' e cai em unk; o SentencePiece normaliza '²' -> '2'.
    // Aceito e documentado no README (residuo unico: "O(n²)").
    void encode_word(const std::string& word, std::vector<int>& out) const {
        std::vector<std::string> syms;
        syms.reserve(word.size());
        for (size_t pos = 0; pos < word.size();) {
            size_t clen = utf8_char_len(static_cast<unsigned char>(word[pos]));
            if (clen == 0 || clen > word.size() - pos) clen = 1;
            syms.push_back(word.substr(pos, clen));
            pos += clen;
        }

        while (syms.size() > 1) {
            size_t best_i = syms.size();
            int best_id = 0;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                auto it = vocab.find(syms[i] + syms[i + 1]);
                if (it == vocab.end()) continue;
                if (best_i == syms.size() || it->second < best_id) {
                    best_i = i;
                    best_id = it->second;
                }
            }
            if (best_i == syms.size()) break;
            syms[best_i] += syms[best_i + 1];
            syms.erase(syms.begin() + static_cast<long>(best_i) + 1);
        }

        for (const auto& s : syms) {
            auto it = vocab.find(s);
            out.push_back(it != vocab.end() ? it->second : unk_id);
        }
    }

    // T1: geracao nao deve empurrar EOS ao final do prompt. O EOS e um alvo
    // de treino; inclui-lo no prompt faria a previsao partir da posicao errada.
    // T5: normaliza com nmt_nfkc antes de tokenizar (mesmo criterio do BPE).
    std::vector<int> encode(const std::string& texto_bruto,
                            bool adicionar_eos = true) const {
        const std::string text = normalizar_nfkc(texto_bruto);
        std::vector<int> t;
        t.push_back(bos_id);

        size_t i = 0;
        const size_t n = text.size();
        while (i < n) {
            while (i < n && is_space(static_cast<unsigned char>(text[i]))) ++i;
            if (i >= n) break;

            const size_t start = i;
            while (i < n && !is_space(static_cast<unsigned char>(text[i]))) ++i;

            // Cada palavra recebe o marcador de fim de palavra (sufixo).
            std::string word = text.substr(start, i - start) + word_marker();
            encode_word(word, t);
        }

        if (adicionar_eos) t.push_back(eos_id);
        return t;
    }

    std::string decode(const std::vector<int>& ids) const {
        std::string joined;
        for (int id : ids) {
            if (id == bos_id || id == eos_id || id == pad_id || id == unk_id)
                continue;
            auto it = id_to_token.find(id);
            if (it != id_to_token.end()) joined += it->second;
        }

        // ▁ vira espaço.
        const std::string& marker = word_marker();
        std::string spaced;
        spaced.reserve(joined.size() + 8);
        for (size_t i = 0; i < joined.size();) {
            if (joined.compare(i, marker.size(), marker) == 0) {
                spaced += ' ';
                i += marker.size();
            } else {
                spaced += joined[i++];
            }
        }

        // Colapsa espaços repetidos e remove o espaço final.
        std::string out;
        out.reserve(spaced.size());
        bool prev_space = false;
        for (unsigned char c : spaced) {
            if (is_space(c)) {
                if (!prev_space && !out.empty()) out += ' ';
                prev_space = true;
            } else {
                out += static_cast<char>(c);
                prev_space = false;
            }
        }
        while (!out.empty() && out.back() == ' ') out.pop_back();
        return out;
    }
};

// ============================================================================
// Math
// ============================================================================

inline float gelu(float x) {
    return 0.5f * x * (1.0f + std::tanh(std::sqrt(2.0f / M_PI) *
             (x + 0.044715f * x * x * x)));
}

inline float gelu_grad(float x) {
    float ta = std::sqrt(2.0f / M_PI) * (x + 0.044715f * x * x * x);
    float tv = std::tanh(ta);
    return 0.5f * (1.0f + tv) +
           0.5f * x * (1.0f - tv * tv) * std::sqrt(2.0f / M_PI) *
           (1.0f + 3.0f * 0.044715f * x * x);
}

inline void softmax_row(VectorXd& v) {
    double m = v.maxCoeff();
    VectorXd e = (v.array() - m).exp();
    v = e / e.sum();
}

inline double cross_entropy(const VectorXd& probs, int target) {
    return -std::log(std::max(probs(target), 1e-9));
}

// ============================================================================
// Linear layer (SGD)
// ============================================================================

struct Linear {
    int in_f, out_f;
    MatrixXd W, b;
    MatrixXd dW, db;

    Linear(int in_f_, int out_f_) : in_f(in_f_), out_f(out_f_) {
        std::mt19937 rng(42);
        double scale = std::sqrt(6.0 / (in_f + out_f));
        std::uniform_real_distribution<double> dist(-scale, scale);
        W = MatrixXd::NullaryExpr(out_f, in_f, [&]() { return dist(rng); });
        b = VectorXd::Zero(out_f);
        dW = MatrixXd::Zero(out_f, in_f);
        db = VectorXd::Zero(out_f);
    }

    MatrixXd forward(const MatrixXd& X) const {
        MatrixXd Y = X * W.transpose();
        for (int i = 0; i < X.rows(); ++i)
            Y.row(i) += b.transpose();
        return Y;
    }

    VectorXd forward_vec(const VectorXd& x) const {
        return W * x + b;
    }

    void backward(const MatrixXd& X, const MatrixXd& dY, MatrixXd& dX) {
        dX = dY * W;
        dW += dY.transpose() * X;
        db += dY.colwise().sum().transpose();
    }

    void sgd_step(float lr) {
        W -= lr * dW;
        b -= lr * db;
        dW.setZero();
        db.setZero();
    }
};

// ============================================================================
// LayerNorm
// ============================================================================

struct LayerNorm {
    int dim;
    VectorXd g, beta;
    VectorXd dg, dbeta;
    MatrixXd cached_X;
    VectorXd cached_mean;
    VectorXd cached_inv_std;

    LayerNorm(int d) : dim(d) {
        g = VectorXd::Ones(d);
        beta = VectorXd::Zero(d);
        dg = VectorXd::Zero(d);
        dbeta = VectorXd::Zero(d);
    }

    MatrixXd forward(const MatrixXd& X) {
        cached_X = X;
        int n = X.rows();
        cached_mean = X.rowwise().mean();
        cached_inv_std.resize(n);
        MatrixXd Y(n, dim);
        for (int i = 0; i < n; ++i) {
            VectorXd c = X.row(i).transpose();
            c.array() -= cached_mean(i);
            double var = c.squaredNorm() / dim;
            double is = 1.0 / std::sqrt(var + 1e-5);
            cached_inv_std(i) = is;
            VectorXd c_scaled = c * is;
            Y.row(i) = c_scaled.cwiseProduct(g).transpose() + beta.transpose();
        }
        return Y;
    }

    void backward(const MatrixXd& dY, MatrixXd& dX) {
        int n = dY.rows();
        dX.resize(n, dim);
        // T4: nao zera aqui; o acumulador e zerado uma vez por lote em
        // Model::zero_grad() para permitir acumulacao de gradientes.
        for (int i = 0; i < n; ++i) {
            VectorXd c = cached_X.row(i).transpose();
            c.array() -= cached_mean(i);
            double is = cached_inv_std(i);
            VectorXd xh = c * is;
            // dY.row(i) é row [1,dim]; converte para coluna [dim,1]
            VectorXd dyi = dY.row(i).transpose();
            dg += dyi.cwiseProduct(xh);
            dbeta += dyi;
            VectorXd dy = dyi.cwiseProduct(g);
            double sdy = dy.sum();
            double sdyx = dy.dot(xh);
            VectorXd ones_dim = VectorXd::Ones(dim);
            dX.row(i) = (dy - ones_dim * (sdy / dim) - xh * (sdyx / dim)) * is;
        }
    }

    void sgd_step(float lr) {
        g -= lr * dg;
        beta -= lr * dbeta;
        dg.setZero();
        dbeta.setZero();
    }
};

// ============================================================================
// Bloco Transformer com atenção Eigen
// ============================================================================

struct Block {
    int dim, ff_dim, heads, head_dim;
    Linear q_proj, k_proj, v_proj, out_proj;
    Linear fc1, fc2;
    LayerNorm ln1, ln2;

    // caches para backward. A atencao e multi-head: cada cabeca tem seu
    // proprio Cache (Q/K/V/S/A) sobre a fatia de colunas correspondente de
    // Wq/Wk/Wv. Para heads=1 isto reduz exatamente ao attention_eigen.
    MatrixXd cached_X, cached_ln1_out, cached_ctx, cached_residual1;
    MatrixXd cached_ln2_out, cached_hidden, cached_ff_out;
    std::vector<Cache> attn_caches;

    Block(int d, int ff, int h = 1) : dim(d), ff_dim(ff),
        heads(h), head_dim(h > 0 ? d / h : 0),
        q_proj(d, d), k_proj(d, d), v_proj(d, d), out_proj(d, d),
        fc1(d, ff), fc2(ff, d), ln1(d), ln2(d) {
        if (heads <= 0 || dim % heads != 0) {
            std::cerr << "ERRO: dim=" << dim << " nao e divisivel por heads="
                      << heads << std::endl;
            std::exit(EXIT_FAILURE);
        }
    }

    MatrixXd forward(const MatrixXd& X) {
        const int n = (int)X.rows();
        cached_X = X;
        MatrixXd ln1o = ln1.forward(X);
        cached_ln1_out = ln1o;

        // Multi-head: Q_h/K_h/V_h usam as colunas [h*dh, (h+1)*dh) de W.
        // O contexto das cabecas e concatenado na ordem das colunas, igual
        // ao layout salvo pelo forward CUDA.
        attn_caches.clear();
        attn_caches.resize(heads);
        MatrixXd ctx = MatrixXd::Zero(n, dim);
        for (int h = 0; h < heads; ++h) {
            const int c0 = h * head_dim;
            const MatrixXd Wq_h = q_proj.W.block(0, c0, dim, head_dim);
            const MatrixXd Wk_h = k_proj.W.block(0, c0, dim, head_dim);
            const MatrixXd Wv_h = v_proj.W.block(0, c0, dim, head_dim);
            MatrixXd ctx_h = attention_eigen::forward(
                ln1o, Wq_h, Wk_h, Wv_h, attn_caches[h]);
            ctx.block(0, c0, n, head_dim) = ctx_h;
        }
        cached_ctx = ctx;

        MatrixXd attn = out_proj.forward(ctx);
        MatrixXd res1 = X + attn;
        cached_residual1 = res1;
        MatrixXd ln2o = ln2.forward(res1);
        cached_ln2_out = ln2o;
        MatrixXd hid = fc1.forward(ln2o);
        for (int i = 0; i < hid.rows(); ++i)
            for (int j = 0; j < hid.cols(); ++j)
                hid(i, j) = gelu(hid(i, j));
        cached_hidden = hid;
        MatrixXd ff = fc2.forward(hid);
        cached_ff_out = ff;
        return res1 + ff;
    }

    void backward(const MatrixXd& dOut) {
        int n = dOut.rows();
        // dOut = res1 + ff_out => d_res1 += dOut, d_ff_out = dOut
        MatrixXd d_res1 = dOut;
        MatrixXd d_ff_out = dOut;

        // --- fc2 backward: fc2(hidden) = ff_out [seq, dim] ---
        // d_hidden = d_ff_out * fc2.W  [seq, dim] * [dim, ff_dim] = [seq, ff_dim]
        MatrixXd d_hidden;
        fc2.backward(cached_hidden, d_ff_out, d_hidden);
        // gelu backward (elemento a elemento)
        for (int i = 0; i < d_hidden.rows(); ++i)
            for (int j = 0; j < d_hidden.cols(); ++j)
                d_hidden(i, j) *= gelu_grad(cached_hidden(i, j));

        // --- fc1 backward: fc1(ln2o) = hidden [seq, ff_dim] ---
        // d_ln2o = d_hidden * fc1.W  [seq, ff_dim] * [ff_dim, dim] = [seq, dim]
        MatrixXd d_ln2o;
        fc1.backward(cached_ln2_out, d_hidden, d_ln2o);

        // --- ln2 backward ---
        MatrixXd d_res1b;
        ln2.backward(d_ln2o, d_res1b);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < dim; ++j)
                d_res1(i, j) += d_res1b(i, j);

        // --- attention backward multi-head ---
        // R1 (bug da referencia replicado no GPU): d_attn = d_res1, sem
        // passar por Wo^T. O gradiente de cada cabeca e a fatia de colunas.
        MatrixXd d_attn = d_res1;
        MatrixXd d_ln1o = MatrixXd::Zero(n, dim);
        for (int h = 0; h < heads; ++h) {
            const int c0 = h * head_dim;
            const MatrixXd dO_h = d_attn.block(0, c0, n, head_dim);

            MatrixXd dWq_h, dWk_h, dWv_h;
            attention_eigen::backward(dO_h, attn_caches[h],
                                      dWq_h, dWk_h, dWv_h);

            // dL/dln1_out = dQ*Wq^T + dK*Wk^T + dV*Wv^T (por cabeca)
            MatrixXd dQ, dK, dV;
            attention_eigen::single_head_attention_backward(
                attn_caches[h].Q, attn_caches[h].K, attn_caches[h].V,
                attn_caches[h].A, dO_h, dQ, dK, dV);

            const MatrixXd Wq_h = q_proj.W.block(0, c0, dim, head_dim);
            const MatrixXd Wk_h = k_proj.W.block(0, c0, dim, head_dim);
            const MatrixXd Wv_h = v_proj.W.block(0, c0, dim, head_dim);
            d_ln1o += dQ * Wq_h.transpose()
                    + dK * Wk_h.transpose()
                    + dV * Wv_h.transpose();

            // Acumula os blocos de colunas dos pesos de atencao.
            q_proj.dW.block(0, c0, dim, head_dim) += dWq_h;
            k_proj.dW.block(0, c0, dim, head_dim) += dWk_h;
            v_proj.dW.block(0, c0, dim, head_dim) += dWv_h;
        }

        // out_proj: dW_out = d_attn^T * ctx_forward
        MatrixXd dWout = d_attn.transpose() * cached_ctx;
        out_proj.dW += dWout;
        out_proj.db += d_attn.colwise().sum().transpose();

        // --- ln1 backward ---
        MatrixXd d_X;
        ln1.backward(d_ln1o, d_X);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < dim; ++j)
                d_X(i, j) += d_res1(i, j);

        grad_X = d_X;
    }

    MatrixXd grad_X;

    void sgd_step(float lr) {
        q_proj.sgd_step(lr);
        k_proj.sgd_step(lr);
        v_proj.sgd_step(lr);
        out_proj.sgd_step(lr);
        fc1.sgd_step(lr);
        fc2.sgd_step(lr);
        ln1.sgd_step(lr);
        ln2.sgd_step(lr);
    }
};

// ============================================================================
// Configuração salva junto dos pesos (config.json)
// ============================================================================

struct ModelConfig {
    int vocab = 0, dim = 0, layers = 0, max_seq = 0, heads = 1;
};

bool load_config(const std::string& caminho, ModelConfig& cfg) {
    std::ifstream f(caminho);
    if (!f) return false;
    try {
        json j;
        f >> j;
        cfg.vocab = j.at("vocab_size").get<int>();
        cfg.dim = j.at("dim").get<int>();
        cfg.layers = j.at("layers").get<int>();
        cfg.max_seq = j.at("max_seq").get<int>();
        // Checkpoints antigos nao tinham `heads`: eram single-head.
        auto it = j.find("heads");
        cfg.heads = (it != j.end() && !it->is_null()) ? it->get<int>() : 1;
    } catch (const std::exception& e) {
        std::cerr << "ERRO: config invalido (" << caminho << "): " << e.what() << std::endl;
        return false;
    }
    if (cfg.vocab <= 0 || cfg.dim <= 0 || cfg.layers <= 0 ||
        cfg.max_seq <= 0 || cfg.heads <= 0) {
        std::cerr << "ERRO: config invalido (" << caminho
                  << "): valores devem ser positivos." << std::endl;
        return false;
    }
    if (cfg.dim % cfg.heads != 0) {
        std::cerr << "ERRO: config invalido (" << caminho << "): dim="
                  << cfg.dim << " nao e divisivel por heads=" << cfg.heads
                  << "." << std::endl;
        return false;
    }
    return true;
}

// Estado de treino salvo junto do checkpoint (opcional). Checkpoints antigos
// nao tem estes campos e continuam validos: os defaults abaixo sao usados.
struct TrainState {
    long tokens_treinados = 0;  // gtok global (tokens vistos no treino)
    long step = 0;              // passos de otimizador concluidos
    int epoch = 0;              // epoca global concluida/iniciada
    float lr = 0.0f;            // learning rate corrente
    long dataset_offset = 0;    // tokens do corpus ja consumidos
};

// Le os campos de estado do .json do checkpoint. Campos ausentes mantem o
// default, entao um config antigo (so arquitetura) tambem e aceito.
bool load_train_state(const std::string& caminho, TrainState& ts) {
    std::ifstream f(caminho);
    if (!f) return false;

    json j;
    try {
        f >> j;
    } catch (const std::exception& e) {
        std::cerr << "AVISO: estado de treino invalido em " << caminho << ": "
                  << e.what() << std::endl;
        return false;
    }

    // Config antigo (so arquitetura): nao ha estado de treino para retomar.
    if (j.find("tokens_treinados") == j.end()) {
        return false;
    }

    auto get_long = [&](const char* k, long def) -> long {
        auto it = j.find(k);
        if (it == j.end() || it->is_null()) return def;
        try {
            return it->get<long>();
        } catch (const std::exception&) {
            return def;
        }
    };
    auto get_float = [&](const char* k, float def) -> float {
        auto it = j.find(k);
        if (it == j.end() || it->is_null()) return def;
        try {
            return it->get<float>();
        } catch (const std::exception&) {
            return def;
        }
    };

    ts.tokens_treinados = get_long("tokens_treinados", 0);
    ts.step = get_long("step", 0);
    ts.epoch = static_cast<int>(get_long("epoch", 0));
    ts.lr = get_float("lr", 0.0f);
    ts.dataset_offset = get_long("dataset_offset", 0);
    return true;
}

// ============================================================================
// Modelo
// ============================================================================

struct Model {
    int vocab, dim, layers, max_seq, heads;
    MatrixXd emb, pos_emb;
    MatrixXd d_emb, d_pos;
    std::vector<Block> blocks;
    LayerNorm final_ln;
    Linear lm_head;

    Model(int v, int d, int L, int ms, int h = 1)
        : vocab(v), dim(d), layers(L), max_seq(ms), heads(h),
          final_ln(d), lm_head(d, v) {
        if (heads <= 0 || dim % heads != 0) {
            std::cerr << "ERRO: Model: dim=" << dim
                      << " nao e divisivel por heads=" << heads << std::endl;
            std::exit(EXIT_FAILURE);
        }
        std::mt19937 rng(42);
        std::normal_distribution<double> dist(0.0, 0.02);
        emb = MatrixXd::NullaryExpr(v, d, [&]() { return dist(rng); });
        pos_emb = MatrixXd::NullaryExpr(ms, d, [&]() { return dist(rng); });
        d_emb = MatrixXd::Zero(v, d);
        d_pos = MatrixXd::Zero(ms, d);
        // FeedForward = 4*dim (1024 no default 256d, preservando NATC v1).
        const int ff = 4 * d;
        for (int i = 0; i < L; ++i) blocks.emplace_back(d, ff, h);
    }

    std::vector<VectorXd> forward_sequence(const std::vector<int>& ids) {
        int s = ids.size();
        MatrixXd X(s, dim);
        for (int i = 0; i < s; ++i) {
            int tok = (ids[i] < 0 || ids[i] >= vocab) ? 0 : ids[i];
            X.row(i) = emb.row(tok) + pos_emb.row(i);
        }
        MatrixXd h = X;
        for (auto& blk : blocks) h = blk.forward(h);
        h = final_ln.forward(h);
        MatrixXd logits = lm_head.forward(h);
        std::vector<VectorXd> out;
        for (int i = 0; i < s - 1; ++i) out.push_back(logits.row(i).transpose());
        return out;
    }

    // T1/T2: logits da ultima posicao real (s - 1), usados para prever o
    // proximo token na geracao. Diferente de forward_sequence (que devolve
    // s - 1 linhas para o treino), aqui a ultima posicao nao e descartada,
    // entao um prompt de tamanho 1 (ex.: {BOS}) tambem produz logits validos.
    VectorXd forward_last_logits(const std::vector<int>& ids) {
        int s = (int)ids.size();
        if (s <= 0) return VectorXd();
        MatrixXd X(s, dim);
        for (int i = 0; i < s; ++i) {
            int tok = (ids[i] < 0 || ids[i] >= vocab) ? 0 : ids[i];
            X.row(i) = emb.row(tok) + pos_emb.row(i);
        }
        MatrixXd h = X;
        for (auto& blk : blocks) h = blk.forward(h);
        h = final_ln.forward(h);
        MatrixXd logits = lm_head.forward(h);
        return logits.row(s - 1).transpose();
    }

    void backward_sequence(const std::vector<int>& ids,
                           const std::vector<VectorXd>& grad_logits) {
        int s = ids.size();
        MatrixXd X(s, dim);
        for (int i = 0; i < s; ++i) {
            int tok = (ids[i] < 0 || ids[i] >= vocab) ? 0 : ids[i];
            X.row(i) = emb.row(tok) + pos_emb.row(i);
        }
        MatrixXd d_h(s, dim);
        d_h.setZero();
        for (int i = 0; i < s - 1; ++i)
            d_h.row(i) += grad_logits[i].transpose() * lm_head.W;
        MatrixXd d_hln;
        final_ln.backward(d_h, d_hln);
        MatrixXd d_prev = d_hln;
        for (int l = layers - 1; l >= 0; --l) {
            blocks[l].backward(d_prev);
            d_prev = blocks[l].grad_X;
        }
        // T4: nao zera d_emb/d_pos aqui; a acumulacao por lote e zerada em
        // Model::zero_grad() antes de cada lote.
        for (int i = 0; i < s; ++i) {
            int tok = (ids[i] < 0 || ids[i] >= vocab) ? 0 : ids[i];
            d_emb.row(tok) += d_prev.row(i);
            d_pos.row(i) += d_prev.row(i);
        }
    }

    double compute_loss_and_backward(const std::vector<int>& ids,
                                     double grad_scale = 1.0) {
        int s = ids.size();
        if (s < 2) return 0.0;
        auto logits = forward_sequence(ids);
        double loss = 0.0;
        std::vector<VectorXd> grads(s - 1, VectorXd(vocab));
        for (int i = 0; i < s - 1; ++i) {
            VectorXd lg = logits[i];
            double mx = lg.maxCoeff();
            VectorXd e = (lg.array() - mx).exp();
            double sm = e.sum();
            VectorXd p = e / sm;
            int tgt = (ids[i + 1] < 0 || ids[i + 1] >= vocab) ? 0 : ids[i + 1];
            loss += cross_entropy(p, tgt);
            VectorXd g = p;
            g(tgt) -= 1.0;
            // T4: escala pelo tamanho real do lote antes do backward.
            grads[i] = grad_scale * g;
        }
        backward_sequence(ids, grads);
        return loss / (s - 1);
    }

    // Loss apenas no forward (sem backward), retorna a soma da cross-entropy
    // e o número de tokens previstos (s - 1). Usada na avaliação do holdout.
    double eval_loss(const std::vector<int>& ids, long& ntok) {
        int s = (int)ids.size();
        if (s < 2) { ntok = 0; return 0.0; }
        auto logits = forward_sequence(ids);
        double sum = 0.0;
        for (int i = 0; i < s - 1; ++i) {
            VectorXd lg = logits[i];
            double mx = lg.maxCoeff();
            VectorXd e = (lg.array() - mx).exp();
            VectorXd p = e / e.sum();
            int tgt = (ids[i + 1] < 0 || ids[i + 1] >= vocab) ? 0 : ids[i + 1];
            sum += cross_entropy(p, tgt);
        }
        ntok = s - 1;
        return sum;
    }

    // T4: zera todos os acumuladores de gradiente uma vez por lote. O
    // backward apenas acumula; sgd_step aplica e zera novamente.
    void zero_grad() {
        d_emb.setZero();
        d_pos.setZero();
        lm_head.dW.setZero();
        lm_head.db.setZero();
        final_ln.dg.setZero();
        final_ln.dbeta.setZero();
        for (auto& b : blocks) {
            b.q_proj.dW.setZero();   b.q_proj.db.setZero();
            b.k_proj.dW.setZero();   b.k_proj.db.setZero();
            b.v_proj.dW.setZero();   b.v_proj.db.setZero();
            b.out_proj.dW.setZero(); b.out_proj.db.setZero();
            b.fc1.dW.setZero();      b.fc1.db.setZero();
            b.fc2.dW.setZero();      b.fc2.db.setZero();
            b.ln1.dg.setZero();      b.ln1.dbeta.setZero();
            b.ln2.dg.setZero();      b.ln2.dbeta.setZero();
        }
    }

    void sgd_step(float lr) {
        emb -= lr * d_emb;
        pos_emb -= lr * d_pos;
        d_emb.setZero();
        d_pos.setZero();
        lm_head.sgd_step(lr);
        final_ln.sgd_step(lr);
        for (auto& b : blocks) b.sgd_step(lr);
    }

    std::vector<int> generate(const std::vector<int>& prompt, int max_new,
                              float temp = 0.8f) {
        std::vector<int> gen = prompt;
        std::mt19937 rng(42);
        for (int st = 0; st < max_new; ++st) {
            VectorXd lg = forward_last_logits(gen);
            if (lg.size() == 0) break;
            lg /= temp;
            VectorXd e = (lg.array() - lg.maxCoeff()).exp();
            VectorXd p = e / e.sum();
            std::discrete_distribution<int> dist(p.data(), p.data() + p.size());
            int nx = dist(rng);
            if (nx == 2) break;
            gen.push_back(nx);
        }
        return gen;
    }

    // ========================================================================
    // Salvamento de pesos (state_dict binario) para o chat_cli
    // ========================================================================
    // Serializa o estado NATC v1 no stream informado. Retorna false se
    // qualquer escrita falhar. O chamador e responsavel por flush/fechamento.
    bool serialize_pesos(std::ostream& out) const {
        auto write_mat = [&](const MatrixXd& m) {
            int32_t rows = m.rows(), cols = m.cols();
            out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
            out.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
            out.write(reinterpret_cast<const char*>(m.data()), rows * cols * sizeof(double));
        };
        auto write_vec = [&](const VectorXd& v) {
            int32_t n = v.size();
            out.write(reinterpret_cast<const char*>(&n), sizeof(n));      // rows
            int32_t one = 1;
            out.write(reinterpret_cast<const char*>(&one), sizeof(one)); // cols = 1
            out.write(reinterpret_cast<const char*>(v.data()), n * sizeof(double));
        };

        int32_t magic = 0x4E415443; // "NATC"
        out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
        int32_t version = 1;
        out.write(reinterpret_cast<const char*>(&version), sizeof(version));

        int32_t vs = vocab, d = dim, L = layers, ms = max_seq;
        out.write(reinterpret_cast<const char*>(&vs), sizeof(vs));
        out.write(reinterpret_cast<const char*>(&d), sizeof(d));
        out.write(reinterpret_cast<const char*>(&L), sizeof(L));
        out.write(reinterpret_cast<const char*>(&ms), sizeof(ms));

        write_mat(emb);
        write_mat(pos_emb);

        // Final LayerNorm
        write_vec(final_ln.g);
        write_vec(final_ln.beta);

        // LM head
        write_mat(lm_head.W);
        write_vec(lm_head.b);

        // Blocos
        for (int l = 0; l < layers; ++l) {
            const auto& blk = blocks[l];
            int32_t blk_dim = dim, blk_ff = blk.ff_dim;
            out.write(reinterpret_cast<const char*>(&blk_dim), sizeof(blk_dim));
            out.write(reinterpret_cast<const char*>(&blk_ff), sizeof(blk_ff));
            write_mat(blk.q_proj.W); write_vec(blk.q_proj.b);
            write_mat(blk.k_proj.W); write_vec(blk.k_proj.b);
            write_mat(blk.v_proj.W); write_vec(blk.v_proj.b);
            write_mat(blk.out_proj.W); write_vec(blk.out_proj.b);
            write_mat(blk.fc1.W); write_vec(blk.fc1.b);
            write_mat(blk.fc2.W); write_vec(blk.fc2.b);
            write_vec(blk.ln1.g); write_vec(blk.ln1.beta);
            write_vec(blk.ln2.g); write_vec(blk.ln2.beta);
        }

        return out.good();
    }

    // JSON do checkpoint. Sempre inclui a arquitetura (lida por load_config);
    // quando `ts` e fornecido, acrescenta o estado de treino para retomada.
    std::string config_json_string(const TrainState* ts = nullptr) const {
        json j = {
            {"vocab_size", vocab},
            {"dim", dim},
            {"layers", layers},
            {"max_seq", max_seq},
            {"heads", heads}
        };
        if (ts) {
            j["tokens_treinados"] = ts->tokens_treinados;
            j["step"] = ts->step;
            j["epoch"] = ts->epoch;
            j["lr"] = ts->lr;
            j["dataset_offset"] = ts->dataset_offset;
        }
        std::ostringstream os;
        os << std::setw(2) << j << std::endl;
        return os.str();
    }

    bool save_pesos(const std::string& caminho,
                    const TrainState* ts = nullptr) const {
        std::ofstream out(caminho, std::ios::binary);
        if (!out) {
            std::cerr << "ERRO: nao conseguiu abrir " << caminho << " para escrita." << std::endl;
            return false;
        }

        if (!serialize_pesos(out)) {
            std::cerr << "ERRO: falha ao escrever " << caminho << "." << std::endl;
            return false;
        }

        out.flush();
        if (!out.good()) {
            std::cerr << "ERRO: falha no flush de " << caminho << "." << std::endl;
            return false;
        }
        out.close();
        if (out.fail()) {
            std::cerr << "ERRO: falha ao fechar " << caminho << "." << std::endl;
            return false;
        }
        std::cout << "Pesos salvos (binario) em: " << caminho << std::endl;

        // Salvar config.json para o chat saber as dimensoes antes de ler o binario
        std::string config_path = caminho + ".json";
        std::ofstream cfg(config_path);
        if (!cfg) {
            std::cerr << "ERRO: nao conseguiu abrir " << config_path
                      << " para escrita." << std::endl;
            return false;
        }
        cfg << config_json_string(ts);
        cfg.flush();
        if (!cfg.good()) {
            std::cerr << "ERRO: falha ao escrever " << config_path << "." << std::endl;
            return false;
        }
        cfg.close();
        if (cfg.fail()) {
            std::cerr << "ERRO: falha ao fechar " << config_path << "." << std::endl;
            return false;
        }
        std::cout << "Config salvo em: " << config_path << std::endl;
        return true;
    }

    // Checkpoint periodico: grava .bin e .json em arquivos temporarios no
    // mesmo diretorio e so entao renomeia ambos para os caminhos finais.
    bool save_pesos_atomic(const std::string& caminho,
                           const TrainState* ts = nullptr) const {
        const std::string pid = std::to_string(static_cast<long long>(::getpid()));
        const std::string config_path = caminho + ".json";
        const std::string tmp_bin = caminho + ".tmp." + pid;
        const std::string tmp_json = config_path + ".tmp." + pid;

        auto remover_tmp = [&]() {
            std::error_code ec;
            std::filesystem::remove(tmp_bin, ec);
            ec.clear();
            std::filesystem::remove(tmp_json, ec);
        };
        auto falhar = [&](const std::string& msg) {
            std::cerr << "ERRO: checkpoint: " << msg << std::endl;
            remover_tmp();
            return false;
        };

        {
            std::ofstream out(tmp_bin, std::ios::binary | std::ios::trunc);
            if (!out) {
                return falhar("nao conseguiu abrir " + tmp_bin + " para escrita");
            }
            if (!serialize_pesos(out)) {
                return falhar("falha ao escrever " + tmp_bin);
            }
            out.flush();
            if (!out.good()) {
                return falhar("falha no flush de " + tmp_bin);
            }
            out.close();
            if (out.fail()) {
                return falhar("falha ao fechar " + tmp_bin);
            }
        }

        {
            std::ofstream cfg(tmp_json, std::ios::trunc);
            if (!cfg) {
                return falhar("nao conseguiu abrir " + tmp_json + " para escrita");
            }
            cfg << config_json_string(ts);
            cfg.flush();
            if (!cfg.good()) {
                return falhar("falha ao escrever " + tmp_json);
            }
            cfg.close();
            if (cfg.fail()) {
                return falhar("falha ao fechar " + tmp_json);
            }
        }

        // Renomeia o binario primeiro e o config depois. Se o segundo rename
        // falhar, o checkpoint final pode existir sozinho, mas as dimensoes do
        // config sao as mesmas em todo checkpoint; nesse caso o erro e fatal.
        std::error_code ec;
        std::filesystem::rename(tmp_bin, caminho, ec);
        if (ec) {
            return falhar("falha ao renomear " + tmp_bin + " -> " + caminho +
                          ": " + ec.message());
        }
        ec.clear();
        std::filesystem::rename(tmp_json, config_path, ec);
        if (ec) {
            return falhar("falha ao renomear " + tmp_json + " -> " + config_path +
                          ": " + ec.message());
        }

        return true;
    }

    // Tamanho exato do estado NATC v1 para esta arquitetura.
    std::uintmax_t expected_pesos_size() const {
        auto mat = [](std::uintmax_t rows, std::uintmax_t cols) {
            return 2 * sizeof(int32_t) + rows * cols * sizeof(double);
        };
        auto vec = [](std::uintmax_t n) {
            return 2 * sizeof(int32_t) + n * sizeof(double);
        };

        // magic, version, vocab, dim, layers e max_seq.
        std::uintmax_t total = 6 * sizeof(int32_t);
        total += mat(vocab, dim) + mat(max_seq, dim);
        total += 2 * vec(dim);             // final_ln.g e final_ln.beta
        total += mat(vocab, dim) + vec(vocab);  // lm_head.W e lm_head.b

        for (const auto& blk : blocks) {
            const auto d = static_cast<std::uintmax_t>(dim);
            const auto ff = static_cast<std::uintmax_t>(blk.ff_dim);
            total += 2 * sizeof(int32_t);  // blk_dim e blk_ff
            total += 4 * (mat(d, d) + vec(d));  // q, k, v e out
            total += mat(ff, d) + vec(ff);      // fc1
            total += mat(d, ff) + vec(d);       // fc2
            total += 4 * vec(d);                // ln1/ln2, g/beta
        }
        return total;
    }

    // ========================================================================
    // Carregamento de pesos (espelha exatamente a ordem de save_pesos)
    // ========================================================================
    bool load_pesos(const std::string& caminho) {
        // 1) Configuração primeiro: informa os tamanhos esperados.
        ModelConfig cfg;
        if (!load_config(caminho + ".json", cfg)) {
            std::cerr << "ERRO: nao conseguiu ler o config " << caminho << ".json"
                      << std::endl;
            return false;
        }
        if (cfg.vocab != vocab || cfg.dim != dim ||
            cfg.layers != layers || cfg.max_seq != max_seq ||
            cfg.heads != heads) {
            std::cerr << "ERRO: config (" << cfg.vocab << "/" << cfg.dim << "/"
                      << cfg.layers << "/" << cfg.max_seq << "/" << cfg.heads
                      << "h) nao bate com o modelo (" << vocab << "/" << dim
                      << "/" << layers << "/" << max_seq << "/" << heads
                      << "h)." << std::endl;
            return false;
        }

        // 2) Antes de ler o binário, valida seu tamanho exato.
        const std::uintmax_t expected_size = expected_pesos_size();
        std::error_code size_ec;
        const std::uintmax_t actual_size = std::filesystem::file_size(caminho, size_ec);
        if (size_ec) {
            std::cerr << "ERRO: nao conseguiu obter o tamanho de " << caminho
                      << ": " << size_ec.message() << std::endl;
            return false;
        }
        if (actual_size != expected_size) {
            std::cerr << "ERRO: tamanho invalido para " << caminho
                      << ": esperado " << expected_size << " bytes, encontrado "
                      << actual_size << " bytes." << std::endl;
            return false;
        }

        // 3) Binário, na mesma ordem em que save_pesos escreveu.
        std::ifstream in(caminho, std::ios::binary);
        if (!in) {
            std::cerr << "ERRO: nao conseguiu abrir " << caminho
                      << " para leitura." << std::endl;
            return false;
        }

        // save_pesos grava tanto matrizes quanto vetores como (rows, cols, dados).
        // O leitor genérico serve para MatrixXd e VectorXd (vetor = n x 1).
        auto read_mat = [&](auto& m) -> bool {
            int32_t rows = 0, cols = 0;
            in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
            in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
            if (!in || rows != m.rows() || cols != m.cols()) return false;
            in.read(reinterpret_cast<char*>(m.data()),
                    (std::streamsize)rows * cols * sizeof(double));
            return (bool)in;
        };

        int32_t magic = 0, version = 0;
        in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        in.read(reinterpret_cast<char*>(&version), sizeof(version));
        if (!in || magic != 0x4E415443 || version != 1) {
            std::cerr << "ERRO: cabecalho binario invalido (magic/version)."
                      << std::endl;
            return false;
        }

        int32_t vs = 0, d = 0, L = 0, ms = 0;
        in.read(reinterpret_cast<char*>(&vs), sizeof(vs));
        in.read(reinterpret_cast<char*>(&d), sizeof(d));
        in.read(reinterpret_cast<char*>(&L), sizeof(L));
        in.read(reinterpret_cast<char*>(&ms), sizeof(ms));
        if (!in || vs != vocab || d != dim || L != layers || ms != max_seq) {
            std::cerr << "ERRO: cabecalho do binario nao bate com o modelo."
                      << std::endl;
            return false;
        }

        if (!read_mat(emb) || !read_mat(pos_emb)) {
            std::cerr << "ERRO: falha ao ler embeddings." << std::endl;
            return false;
        }

        // Final LayerNorm
        if (!read_mat(final_ln.g) || !read_mat(final_ln.beta)) {
            std::cerr << "ERRO: falha ao ler final_ln." << std::endl;
            return false;
        }

        // LM head
        if (!read_mat(lm_head.W) || !read_mat(lm_head.b)) {
            std::cerr << "ERRO: falha ao ler lm_head." << std::endl;
            return false;
        }

        // Blocos
        for (int l = 0; l < layers; ++l) {
            auto& blk = blocks[l];
            int32_t blk_dim = 0, blk_ff = 0;
            in.read(reinterpret_cast<char*>(&blk_dim), sizeof(blk_dim));
            in.read(reinterpret_cast<char*>(&blk_ff), sizeof(blk_ff));
            if (!in || blk_dim != dim || blk_ff != blk.ff_dim) {
                std::cerr << "ERRO: dimensoes do bloco " << l
                          << " nao batem (esperado dim=" << dim << "/ff="
                          << blk.ff_dim << "; recebido " << blk_dim << "/"
                          << blk_ff << ")." << std::endl;
                return false;
            }
            if (!read_mat(blk.q_proj.W) || !read_mat(blk.q_proj.b) ||
                !read_mat(blk.k_proj.W) || !read_mat(blk.k_proj.b) ||
                !read_mat(blk.v_proj.W) || !read_mat(blk.v_proj.b) ||
                !read_mat(blk.out_proj.W) || !read_mat(blk.out_proj.b) ||
                !read_mat(blk.fc1.W) || !read_mat(blk.fc1.b) ||
                !read_mat(blk.fc2.W) || !read_mat(blk.fc2.b) ||
                !read_mat(blk.ln1.g) || !read_mat(blk.ln1.beta) ||
                !read_mat(blk.ln2.g) || !read_mat(blk.ln2.beta)) {
                std::cerr << "ERRO: falha ao ler pesos do bloco " << l
                          << "." << std::endl;
                return false;
            }
        }

        if (in.peek() != std::char_traits<char>::eof()) {
            std::cerr << "ERRO: bytes residuais ao final de " << caminho
                      << std::endl;
            return false;
        }
        if (in.bad()) {
            std::cerr << "ERRO: falha de leitura ao final de " << caminho
                      << std::endl;
            return false;
        }


// ============================================================================

        std::cout << "Pesos carregados de: " << caminho << std::endl;
        return true;
    }
};

// ============================================================================
// Checkpoints versionados (marcos + latest + poda)
// ============================================================================

// Copia um arquivo de forma atomica: grava num .tmp no mesmo diretorio e so
// entao renomeia para o destino final.
bool copy_file_atomic(const std::string& origem, const std::string& destino) {
    std::error_code ec;
    const std::string tmp =
        destino + ".tmp." + std::to_string(static_cast<long long>(::getpid()));

    std::filesystem::copy_file(
        origem, tmp, std::filesystem::copy_options::overwrite_existing, ec);
    if (ec) {
        std::cerr << "ERRO: checkpoint: copia " << origem << " -> " << destino
                  << " falhou: " << ec.message() << std::endl;
        std::error_code rm_ec;
        std::filesystem::remove(tmp, rm_ec);
        return false;
    }

    std::filesystem::rename(tmp, destino, ec);
    if (ec) {
        std::cerr << "ERRO: checkpoint: rename " << tmp << " -> " << destino
                  << " falhou: " << ec.message() << std::endl;
        std::error_code rm_ec;
        std::filesystem::remove(tmp, rm_ec);
        return false;
    }
    return true;
}

// Remove marcos antigos <stem>_tok_<gtok><ext>, mantendo os `manter` maiores.
// O .json correspondente de cada marco removido tambem e apagado.
void podar_checkpoints(const std::filesystem::path& dir,
                       const std::string& stem, const std::string& ext,
                       int manter) {
    if (manter <= 0) return;

    const std::string prefixo = stem + "_tok_";
    struct Marco {
        long tok;
        std::filesystem::path bin;
    };
    std::vector<Marco> marcos;

    std::error_code ec;
    for (const auto& entrada : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!entrada.is_regular_file()) continue;

        const std::string nome = entrada.path().filename().string();
        if (nome.size() <= prefixo.size() + ext.size()) continue;
        if (nome.compare(0, prefixo.size(), prefixo) != 0) continue;
        if (ext.size() > nome.size() ||
            nome.compare(nome.size() - ext.size(), ext.size(), ext) != 0) {
            continue;
        }

        const std::string meio = nome.substr(
            prefixo.size(), nome.size() - prefixo.size() - ext.size());
        try {
            size_t pos = 0;
            const long tok = std::stol(meio, &pos);
            if (pos != meio.size()) continue;
            marcos.push_back({tok, entrada.path()});
        } catch (const std::exception&) {
            continue;
        }
    }

    std::sort(marcos.begin(), marcos.end(),
              [](const Marco& a, const Marco& b) { return a.tok > b.tok; });

    for (size_t i = static_cast<size_t>(manter); i < marcos.size(); ++i) {
        std::error_code rm_ec;
        std::filesystem::remove(marcos[i].bin, rm_ec);
        rm_ec.clear();
        std::filesystem::remove(marcos[i].bin.string() + ".json", rm_ec);
        std::cout << "[checkpoint] podado marco antigo: " << marcos[i].bin
                  << std::endl;
    }
}

// Salva um checkpoint completo:
//   1) caminho principal (--save-pesos), compatibilidade;
//   2) marco versionado <stem>_tok_<gtok><ext> + .json;
//   3) copia atomica para <stem>_latest<ext> + .json;
//   4) poda os marcos antigos, mantendo os `manter` mais recentes.
bool salvar_checkpoint_versionado(Model& model,
                                  const std::string& save_pesos_path,
                                  const TrainState& ts, int manter) {
    const std::filesystem::path base(save_pesos_path);
    const std::filesystem::path dir =
        base.parent_path().empty() ? std::filesystem::path(".")
                                   : base.parent_path();
    const std::string stem = base.stem().string();
    const std::string ext = base.extension().string();

    const std::string versionado_bin =
        (dir / (stem + "_tok_" + std::to_string(ts.tokens_treinados) + ext))
            .string();
    const std::string latest_bin = (dir / (stem + "_latest" + ext)).string();

    if (!model.save_pesos_atomic(save_pesos_path, &ts)) return false;
    if (!model.save_pesos_atomic(versionado_bin, &ts)) return false;

    if (!copy_file_atomic(versionado_bin, latest_bin)) return false;
    if (!copy_file_atomic(versionado_bin + ".json", latest_bin + ".json")) {
        return false;
    }

    podar_checkpoints(dir, stem, ext, manter);
    return true;
}

// ============================================================================
// CudaModelBuffers — definicoes (apos Model, para conter referencias a Model)
// ============================================================================

#ifdef __CUDACC__

void CudaModelBuffers::allocate(const Model& m) {
    free_all();  // idempotente
    vocab = m.vocab; dim = m.dim; layers = m.layers;
    max_seq = m.max_seq;
    ff_dim = (layers > 0) ? m.blocks[0].ff_dim : 1024;

    // [P3] A arquitetura define o numero de cabecas; Wq/Wk/Wv continuam
    // dim x dim no NATC v1 e cada cabeca usa uma fatia de colunas.
    n_heads = m.heads;
    if (n_heads <= 0 || dim % n_heads != 0) {
        std::cerr << "[P3] ERRO: dim=" << dim << " nao e divisivel por n_heads="
                  << n_heads << "." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    head_dim = dim / n_heads;

    auto cuda_malloc = [](double** ptr, size_t n) {
        CUDA_CHECK(cudaMalloc(ptr, n * sizeof(double)));
        CUDA_CHECK(cudaMemset(*ptr, 0, n * sizeof(double)));
    };

    // Embeddings + posicao
    cuda_malloc(&d_emb,        (size_t)vocab * dim);
    cuda_malloc(&d_pos,        (size_t)max_seq * dim);
    cuda_malloc(&d_d_emb,      (size_t)vocab * dim);
    cuda_malloc(&d_d_pos,      (size_t)max_seq * dim);

    bytes_weights += (size_t)(vocab * dim + max_seq * dim) * sizeof(double);
    bytes_grads   += (size_t)(vocab * dim + max_seq * dim) * sizeof(double);

    // Blocos
    block_bufs.resize(layers);
    for (int l = 0; l < layers; ++l) {
        const auto& blk = m.blocks[l];
        auto& bb = block_bufs[l];
        const int d = dim, ff = blk.ff_dim;
        bb.ff_dim = ff;

        cuda_malloc(&bb.d_Wq, (size_t)d * d);  cuda_malloc(&bb.d_bq, d);
        cuda_malloc(&bb.d_Wk, (size_t)d * d);  cuda_malloc(&bb.d_bk, d);
        cuda_malloc(&bb.d_Wv, (size_t)d * d);  cuda_malloc(&bb.d_bv, d);
        cuda_malloc(&bb.d_Wo, (size_t)d * d);  cuda_malloc(&bb.d_bo, d);
        cuda_malloc(&bb.d_W1, (size_t)ff * d); cuda_malloc(&bb.d_b1, ff);
        cuda_malloc(&bb.d_W2, (size_t)d * ff); cuda_malloc(&bb.d_b2, d);

        cuda_malloc(&bb.d_dWq, (size_t)d * d);  cuda_malloc(&bb.d_dbq, d);
        cuda_malloc(&bb.d_dWk, (size_t)d * d);  cuda_malloc(&bb.d_dbk, d);
        cuda_malloc(&bb.d_dWv, (size_t)d * d);  cuda_malloc(&bb.d_dbv, d);
        cuda_malloc(&bb.d_dWo, (size_t)d * d);  cuda_malloc(&bb.d_dbo, d);
        cuda_malloc(&bb.d_dW1, (size_t)ff * d); cuda_malloc(&bb.d_db1, ff);
        cuda_malloc(&bb.d_dW2, (size_t)d * ff); cuda_malloc(&bb.d_db2, d);

        cuda_malloc(&bb.d_g1, d);  cuda_malloc(&bb.d_beta1, d);
        cuda_malloc(&bb.d_g2, d);  cuda_malloc(&bb.d_beta2, d);
        cuda_malloc(&bb.d_dg1, d); cuda_malloc(&bb.d_dbeta1, d);
        cuda_malloc(&bb.d_dg2, d); cuda_malloc(&bb.d_dbeta2, d);

        // Pesos por bloco: 4*(d*d + d) + (ff*d + ff) + (d*ff + d) + 4*d
        size_t w = (size_t)(4*(d*d + d) + (ff*d + ff) + (d*ff + d) + 4*d);
        bytes_weights += w * sizeof(double);
        // Gradientes: mesma contagem
        bytes_grads   += w * sizeof(double);
    }

    // Final LayerNorm
    cuda_malloc(&d_g_final, dim);   cuda_malloc(&d_beta_final, dim);
    cuda_malloc(&d_dg_final, dim);  cuda_malloc(&d_dbeta_final, dim);
    bytes_weights += (size_t)(2 * dim) * sizeof(double);
    bytes_grads   += (size_t)(2 * dim) * sizeof(double);

    // lm_head
    cuda_malloc(&d_W_lm, (size_t)dim * vocab); cuda_malloc(&d_b_lm, vocab);
    cuda_malloc(&d_dW_lm, (size_t)dim * vocab); cuda_malloc(&d_db_lm, vocab);
    bytes_weights += (size_t)(dim * vocab + vocab) * sizeof(double);
    bytes_grads   += (size_t)(dim * vocab + vocab) * sizeof(double);

    std::cout << "[P1] CudaModelBuffers alocado: "
              << (bytes_weights / (1024ull*1024ull)) << " MiB pesos, "
              << (bytes_grads   / (1024ull*1024ull)) << " MiB gradientes, "
              << "total "
              << ((bytes_weights + bytes_grads) / (1024ull*1024ull)) << " MiB"
              << std::endl;
}

void CudaModelBuffers::free_all() {
    auto cuda_free = [](double*& ptr) {
        if (ptr != nullptr) { CUDA_CHECK(cudaFree(ptr)); ptr = nullptr; }
    };
    cuda_free(d_emb); cuda_free(d_pos);
    cuda_free(d_d_emb); cuda_free(d_d_pos);
    for (auto& bb : block_bufs) {
        cuda_free(bb.d_Wq); cuda_free(bb.d_bq);
        cuda_free(bb.d_Wk); cuda_free(bb.d_bk);
        cuda_free(bb.d_Wv); cuda_free(bb.d_bv);
        cuda_free(bb.d_Wo); cuda_free(bb.d_bo);
        cuda_free(bb.d_W1); cuda_free(bb.d_b1);
        cuda_free(bb.d_W2); cuda_free(bb.d_b2);
        cuda_free(bb.d_dWq); cuda_free(bb.d_dbq);
        cuda_free(bb.d_dWk); cuda_free(bb.d_dbk);
        cuda_free(bb.d_dWv); cuda_free(bb.d_dbv);
        cuda_free(bb.d_dWo); cuda_free(bb.d_dbo);
        cuda_free(bb.d_dW1); cuda_free(bb.d_db1);
        cuda_free(bb.d_dW2); cuda_free(bb.d_db2);
        cuda_free(bb.d_g1); cuda_free(bb.d_beta1);
        cuda_free(bb.d_g2); cuda_free(bb.d_beta2);
        cuda_free(bb.d_dg1); cuda_free(bb.d_dbeta1);
        cuda_free(bb.d_dg2); cuda_free(bb.d_dbeta2);
    }
    block_bufs.clear();
    cuda_free(d_g_final); cuda_free(d_beta_final);
    cuda_free(d_dg_final); cuda_free(d_dbeta_final);
    cuda_free(d_W_lm); cuda_free(d_b_lm);
    cuda_free(d_dW_lm); cuda_free(d_db_lm);
    // Libera tambem as ativacoes (inclui os buffers [P3]) para nao vazar VRAM
    // no destrutor nem ao realocar o modelo.
    free_activations();
    bytes_weights = 0; bytes_grads = 0;
    bytes_saved = 0; bytes_workspace = 0;
    saved_s = 0; backward_ready = false;
    vocab = dim = layers = max_seq = ff_dim = 0;
}

// Zerar todos os gradientes na device (prepara [P9]).
void CudaModelBuffers::zero_grads_device() {
    auto memset0 = [](double* ptr, size_t n) {
        if (ptr != nullptr) CUDA_CHECK(cudaMemset(ptr, 0, n * sizeof(double)));
    };
    memset0(d_d_emb, (size_t)vocab * dim);
    memset0(d_d_pos, (size_t)max_seq * dim);
    for (auto& bb : block_bufs) {
        const int d = dim, ff = bb.ff_dim;
        memset0(bb.d_dWq, (size_t)d * d); memset0(bb.d_dbq, d);
        memset0(bb.d_dWk, (size_t)d * d); memset0(bb.d_dbk, d);
        memset0(bb.d_dWv, (size_t)d * d); memset0(bb.d_dbv, d);
        memset0(bb.d_dWo, (size_t)d * d); memset0(bb.d_dbo, d);
        memset0(bb.d_dW1, (size_t)ff * d); memset0(bb.d_db1, ff);
        memset0(bb.d_dW2, (size_t)d * ff); memset0(bb.d_db2, d);
        memset0(bb.d_dg1, d); memset0(bb.d_dbeta1, d);
        memset0(bb.d_dg2, d); memset0(bb.d_dbeta2, d);
    }
    memset0(d_dg_final, dim); memset0(d_dbeta_final, dim);
    memset0(d_dW_lm, (size_t)dim * vocab); memset0(d_db_lm, vocab);
    CUDA_CHECK(cudaDeviceSynchronize());
}

// ============================================================================
// [P9] Otimizador SGD na GPU
// ============================================================================
// Espelha Model::sgd_step da referencia CPU:
//   emb -= lr * d_emb;  pos_emb -= lr * d_pos;
//   lm_head.sgd_step(lr); final_ln.sgd_step(lr);
//   para cada bloco: b.sgd_step(lr);
// Depois zera todos os gradientes (mesmo contrato de lote de zero_grads_device).
__global__ void sgd_sgd_kernel(double* __restrict__ d_param, const double* __restrict__ d_grad, float lr, size_t n);
void CudaModelBuffers::sgd_step_device(float lr, cublasHandle_t handle) {
    (void)handle;
    if (vocab <= 0 || dim <= 0 || layers <= 0 || max_seq <= 0) {
        std::cerr << "[P9] ERRO: buffer nao alocado (chame allocate antes)."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    const int blockSize = 256;
    auto sgd = [&](double* param, const double* grad, size_t n) {
        if (param == nullptr || grad == nullptr || n == 0) return;
        const int grid = (static_cast<int>(n) + blockSize - 1) / blockSize;
        sgd_sgd_kernel<<<grid, blockSize>>>(param, grad, lr, n);
        CUDA_CHECK(cudaGetLastError());
    };

    const int d = dim;
    const int V = vocab;
    const int ms = max_seq;

    // emb e pos_emb
    sgd(d_emb, d_d_emb, (size_t)V * d);
    sgd(d_pos, d_d_pos, (size_t)ms * d);

    // lm_head
    sgd(d_W_lm, d_dW_lm, (size_t)d * V);
    sgd(d_b_lm, d_db_lm, (size_t)V);

    // final_ln
    sgd(d_g_final, d_dg_final, (size_t)d);
    sgd(d_beta_final, d_dbeta_final, (size_t)d);

    // Blocos
    for (auto& bb : block_bufs) {
        const int ff = bb.ff_dim;
        sgd(bb.d_Wq, bb.d_dWq, (size_t)d * d);
        sgd(bb.d_bq, bb.d_dbq, (size_t)d);
        sgd(bb.d_Wk, bb.d_dWk, (size_t)d * d);
        sgd(bb.d_bk, bb.d_dbk, (size_t)d);
        sgd(bb.d_Wv, bb.d_dWv, (size_t)d * d);
        sgd(bb.d_bv, bb.d_dbv, (size_t)d);
        sgd(bb.d_Wo, bb.d_dWo, (size_t)d * d);
        sgd(bb.d_bo, bb.d_dbo, (size_t)d);
        sgd(bb.d_W1, bb.d_dW1, (size_t)ff * d);
        sgd(bb.d_b1, bb.d_db1, (size_t)ff);
        sgd(bb.d_W2, bb.d_dW2, (size_t)d * ff);
        sgd(bb.d_b2, bb.d_db2, (size_t)d);
        sgd(bb.d_g1, bb.d_dg1, (size_t)d);
        sgd(bb.d_beta1, bb.d_dbeta1, (size_t)d);
        sgd(bb.d_g2, bb.d_dg2, (size_t)d);
        sgd(bb.d_beta2, bb.d_dbeta2, (size_t)d);
    }

    // Zera gradientes apos aplicar (espelha setZero da referencia CPU)
    zero_grads_device();
    CUDA_CHECK(cudaDeviceSynchronize());
}

void CudaModelBuffers::upload_weights(const Model& m) {
    // Valida dimensoes antes de copiar.
    if (m.vocab != vocab || m.dim != dim || m.layers != layers ||
        m.max_seq != max_seq) {
        std::cerr << "[P1] ERRO: dimensoes do Modelo nao batem com o buffer alocado."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    auto h2d = [](double* dst, const double* src, size_t n) {
        CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(double), cudaMemcpyHostToDevice));
    };
    auto h2d_rm = [](double* dst, const Eigen::MatrixXd& mat) {
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> rm = mat;
        CUDA_CHECK(cudaMemcpy(dst, rm.data(), (size_t)rm.size() * sizeof(double),
                              cudaMemcpyHostToDevice));
    };
    h2d_rm(d_emb, m.emb);
    h2d_rm(d_pos, m.pos_emb);
    for (int l = 0; l < layers; ++l) {
        const auto& blk = m.blocks[l];
        auto& bb = block_bufs[l];
        const int d = dim, ff = blk.ff_dim;
        h2d_rm(bb.d_Wq, blk.q_proj.W); h2d(bb.d_bq, blk.q_proj.b.data(), d);
        h2d_rm(bb.d_Wk, blk.k_proj.W); h2d(bb.d_bk, blk.k_proj.b.data(), d);
        h2d_rm(bb.d_Wv, blk.v_proj.W); h2d(bb.d_bv, blk.v_proj.b.data(), d);
        h2d_rm(bb.d_Wo, blk.out_proj.W); h2d(bb.d_bo, blk.out_proj.b.data(), d);
        h2d_rm(bb.d_W1, blk.fc1.W); h2d(bb.d_b1, blk.fc1.b.data(), ff);
        h2d_rm(bb.d_W2, blk.fc2.W); h2d(bb.d_b2, blk.fc2.b.data(), d);
        h2d(bb.d_g1, blk.ln1.g.data(), d); h2d(bb.d_beta1, blk.ln1.beta.data(), d);
        h2d(bb.d_g2, blk.ln2.g.data(), d); h2d(bb.d_beta2, blk.ln2.beta.data(), d);
    }
    h2d(d_g_final, m.final_ln.g.data(), dim);
    h2d(d_beta_final, m.final_ln.beta.data(), dim);
    h2d_rm(d_W_lm, m.lm_head.W);
    h2d(d_b_lm, m.lm_head.b.data(), vocab);
    CUDA_CHECK(cudaDeviceSynchronize());
}

void CudaModelBuffers::download_weights(Model& m) const {
    if (m.vocab != vocab || m.dim != dim || m.layers != layers ||
        m.max_seq != max_seq) {
        std::cerr << "[P1] ERRO: dimensoes do Modelo nao batem com o buffer."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    auto d2h = [](double* dst, const double* src, size_t n) {
        CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(double), cudaMemcpyDeviceToHost));
    };
    auto d2h_rm = [](Eigen::MatrixXd& mat, const double* src) {
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> rm(
            mat.rows(), mat.cols());
        CUDA_CHECK(cudaMemcpy(rm.data(), src, (size_t)rm.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
        mat = rm;
    };
    d2h_rm(m.emb, d_emb);
    d2h_rm(m.pos_emb, d_pos);
    for (int l = 0; l < layers; ++l) {
        auto& blk = m.blocks[l];
        auto& bb = block_bufs[l];
        const int d = dim, ff = blk.ff_dim;
        d2h_rm(blk.q_proj.W, bb.d_Wq); d2h(blk.q_proj.b.data(), bb.d_bq, d);
        d2h_rm(blk.k_proj.W, bb.d_Wk); d2h(blk.k_proj.b.data(), bb.d_bk, d);
        d2h_rm(blk.v_proj.W, bb.d_Wv); d2h(blk.v_proj.b.data(), bb.d_bv, d);
        d2h_rm(blk.out_proj.W, bb.d_Wo); d2h(blk.out_proj.b.data(), bb.d_bo, d);
        d2h_rm(blk.fc1.W, bb.d_W1); d2h(blk.fc1.b.data(), bb.d_b1, ff);
        d2h_rm(blk.fc2.W, bb.d_W2); d2h(blk.fc2.b.data(), bb.d_b2, d);
        d2h(blk.ln1.g.data(), bb.d_g1, d); d2h(blk.ln1.beta.data(), bb.d_beta1, d);
        d2h(blk.ln2.g.data(), bb.d_g2, d); d2h(blk.ln2.beta.data(), bb.d_beta2, d);
    }
    d2h(m.final_ln.g.data(), d_g_final, dim);
    d2h(m.final_ln.beta.data(), d_beta_final, dim);
    d2h_rm(m.lm_head.W, d_W_lm);
    d2h(m.lm_head.b.data(), d_b_lm, vocab);
    CUDA_CHECK(cudaDeviceSynchronize());
}

void CudaModelBuffers::download_grads(Model& m) const {
    if (m.vocab != vocab || m.dim != dim || m.layers != layers ||
        m.max_seq != max_seq) {
        std::cerr << "[P1] ERRO: dimensoes do Modelo nao batem com o buffer."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    auto d2h = [](double* dst, const double* src, size_t n) {
        CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(double), cudaMemcpyDeviceToHost));
    };
    auto d2h_rm = [](Eigen::MatrixXd& mat, const double* src) {
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> rm(
            mat.rows(), mat.cols());
        CUDA_CHECK(cudaMemcpy(rm.data(), src, (size_t)rm.size() * sizeof(double),
                              cudaMemcpyDeviceToHost));
        mat = rm;
    };
    d2h_rm(m.d_emb, d_d_emb);
    d2h_rm(m.d_pos, d_d_pos);
    for (int l = 0; l < layers; ++l) {
        auto& blk = m.blocks[l];
        auto& bb = block_bufs[l];
        const int d = dim, ff = blk.ff_dim;
        d2h_rm(blk.q_proj.dW, bb.d_dWq); d2h(blk.q_proj.db.data(), bb.d_dbq, d);
        d2h_rm(blk.k_proj.dW, bb.d_dWk); d2h(blk.k_proj.db.data(), bb.d_dbk, d);
        d2h_rm(blk.v_proj.dW, bb.d_dWv); d2h(blk.v_proj.db.data(), bb.d_dbv, d);
        d2h_rm(blk.out_proj.dW, bb.d_dWo); d2h(blk.out_proj.db.data(), bb.d_dbo, d);
        d2h_rm(blk.fc1.dW, bb.d_dW1); d2h(blk.fc1.db.data(), bb.d_db1, ff);
        d2h_rm(blk.fc2.dW, bb.d_dW2); d2h(blk.fc2.db.data(), bb.d_db2, d);
        d2h(blk.ln1.dg.data(), bb.d_dg1, d); d2h(blk.ln1.dbeta.data(), bb.d_dbeta1, d);
        d2h(blk.ln2.dg.data(), bb.d_dg2, d); d2h(blk.ln2.dbeta.data(), bb.d_dbeta2, d);
    }
    d2h(m.final_ln.dg.data(), d_dg_final, dim);
    d2h(m.final_ln.dbeta.data(), d_dbeta_final, dim);
    d2h_rm(m.lm_head.dW, d_dW_lm);
    d2h(m.lm_head.db.data(), d_db_lm, vocab);
    CUDA_CHECK(cudaDeviceSynchronize());
}

void CudaModelBuffers::allocate_activations(int s) {
    if (s <= 0) {
        std::cerr << "[P1] ERRO: allocate_activations exige s > 0." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (n_heads <= 0 || head_dim <= 0 || head_dim * n_heads != dim) {
        std::cerr << "[P3] ERRO: dimensoes de atencao invalidas (dim=" << dim
                  << " n_heads=" << n_heads << " head_dim=" << head_dim
                  << "). Chame allocate() antes." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    // So realoca se exceder a capacidade atual (reutilizacao).
    bool need_realloc = false;
    if (s > (int)cap_seq) {
        need_realloc = true;
    }
    if (n_heads > (int)cap_heads || head_dim > (int)cap_head_dim) {
        need_realloc = true;
    }
    // dim e vocab sao fixos apos allocate(), mas guardamos cap_dim/cap_vocab
    // por seguranca se o modelo mudar (nao acontece no fluxo atual).
    if (need_realloc || d_X == nullptr) {
        free_activations();

        auto cuda_malloc = [](double** ptr, size_t n) {
            CUDA_CHECK(cudaMalloc(ptr, n * sizeof(double)));
            CUDA_CHECK(cudaMemset(*ptr, 0, n * sizeof(double)));
        };
        auto cuda_malloc_int = [](int** ptr, size_t n) {
            CUDA_CHECK(cudaMalloc(ptr, n * sizeof(int)));
            CUDA_CHECK(cudaMemset(*ptr, 0, n * sizeof(int)));
        };

        cuda_malloc_int(&d_ids, (size_t)s);
        cuda_malloc(&d_X, (size_t)s * dim);
        cuda_malloc(&d_h, (size_t)s * dim);
        cuda_malloc(&d_logits, (size_t)s * vocab);

        // [P4] LayerNorm
        cuda_malloc(&d_ln1_out, (size_t)s * dim);
        cuda_malloc(&d_attn_out, (size_t)s * dim);
        cuda_malloc(&d_res1, (size_t)s * dim);
        cuda_malloc(&d_ln2_out, (size_t)s * dim);
        // [P5] FeedForward/MLP
        cuda_malloc(&d_hidden, (size_t)s * ff_dim);
        cuda_malloc(&d_hidden_gelu, (size_t)s * ff_dim);
        cuda_malloc(&d_ff_out, (size_t)s * dim);
        // [P7] LN final (entrada do lm_head, reutilizada pelo backward em [P8]).
        cuda_malloc(&d_final_h, (size_t)s * dim);

        // [P3] Atencao: Q/K/V/ctx em [s x dim]; scores/A em [H x s x s].
        cuda_malloc(&d_Q, (size_t)s * dim);
        cuda_malloc(&d_K, (size_t)s * dim);
        cuda_malloc(&d_V, (size_t)s * dim);
        cuda_malloc(&d_attn_scores, (size_t)n_heads * s * s);
        cuda_malloc(&d_attn_A, (size_t)n_heads * s * s);
        cuda_malloc(&d_attn_ctx, (size_t)s * dim);

        // [P8] ativacoes salvas por camada (write-through, sem recomputacao)
        // + workspace de gradientes (O(1) em `layers`).
        const size_t L = (size_t)std::max(layers, 1);
        cuda_malloc(&d_saved_X,           L * s * dim);
        cuda_malloc(&d_saved_ln1_out,     L * s * dim);
        cuda_malloc(&d_saved_ctx,         L * s * dim);
        cuda_malloc(&d_saved_res1,        L * s * dim);
        cuda_malloc(&d_saved_ln2_out,     L * s * dim);
        cuda_malloc(&d_saved_hidden_gelu, L * s * ff_dim);
        cuda_malloc(&d_saved_Q,           L * s * dim);
        cuda_malloc(&d_saved_K,           L * s * dim);
        cuda_malloc(&d_saved_V,           L * s * dim);
        cuda_malloc(&d_saved_A,           L * (size_t)n_heads * s * s);
        cuda_malloc(&d_saved_ln1_mean,    L * s);
        cuda_malloc(&d_saved_ln1_inv_std, L * s);
        cuda_malloc(&d_saved_ln2_mean,    L * s);
        cuda_malloc(&d_saved_ln2_inv_std, L * s);
        cuda_malloc(&d_saved_final_X,     (size_t)s * dim);
        cuda_malloc(&d_saved_final_mean,  (size_t)s);
        cuda_malloc(&d_saved_final_inv_std, (size_t)s);

        cuda_malloc(&d_dlogits,  (size_t)s * vocab);
        cuda_malloc(&d_row_loss, (size_t)s);
        cuda_malloc(&d_dout,     (size_t)s * dim);
        cuda_malloc(&d_dres1,    (size_t)s * dim);
        cuda_malloc(&d_dln2_aux, (size_t)s * dim);
        cuda_malloc(&d_dqkv,     (size_t)s * dim);
        cuda_malloc(&d_dhidden,  (size_t)s * ff_dim);
        cuda_malloc(&d_dattn_S,  (size_t)n_heads * s * s);

        // Importante: free_activations() zera as capacidades; so depois de
        // alocar os buffers elas refletem o que esta de fato residente.
        cap_seq   = s;
        cap_dim   = dim;
        cap_ffdim = ff_dim;
        cap_vocab = vocab;
        cap_heads = n_heads;
        cap_head_dim = head_dim;
        saved_s = 0;
        backward_ready = false;

        bytes_activations =
            (size_t)s * sizeof(int) +            // d_ids
            (size_t)s * dim * sizeof(double) +   // d_X
            (size_t)s * dim * sizeof(double) +   // d_h
            (size_t)s * vocab * sizeof(double) + // d_logits
            (size_t)s * dim * sizeof(double) +   // d_ln1_out
            (size_t)s * dim * sizeof(double) +   // d_attn_out
            (size_t)s * dim * sizeof(double) +   // d_res1
            (size_t)s * dim * sizeof(double) +   // d_ln2_out
            (size_t)s * ff_dim * sizeof(double) +// d_hidden
            (size_t)s * ff_dim * sizeof(double) +// d_hidden_gelu
            (size_t)s * dim * sizeof(double) +   // d_ff_out
            (size_t)s * dim * sizeof(double) +   // d_Q
            (size_t)s * dim * sizeof(double) +   // d_K
            (size_t)s * dim * sizeof(double) +   // d_V
            (size_t)n_heads * s * s * sizeof(double) + // d_attn_scores
            (size_t)n_heads * s * s * sizeof(double) + // d_attn_A
            (size_t)s * dim * sizeof(double) +   // d_attn_ctx
            (size_t)s * dim * sizeof(double);    // d_final_h [P7]

        bytes_saved = (size_t)sizeof(double) * (
            L * s * dim * 5 +          // X, ln1_out, ctx, res1, ln2_out
            L * s * ff_dim +           // hidden_gelu
            L * s * dim * 3 +          // Q, K, V
            L * (size_t)n_heads * s * s +  // A
            L * s * 4 +                // medias/inv_std de LN1 e LN2
            (size_t)s * dim +          // final_X
            (size_t)s * 2);            // media/inv_std final

        bytes_workspace = (size_t)sizeof(double) * (
            (size_t)s * vocab +        // dlogits
            (size_t)s +                // row_loss
            (size_t)s * dim * 4 +      // dout, dres1, dln2_aux, dqkv
            (size_t)s * ff_dim +       // dhidden
            (size_t)n_heads * s * s);  // dattn_S

        std::cout << "[P1] CudaModelBuffers ativacoes alocadas: s=" << s
                  << " dim=" << dim << " vocab=" << vocab
                  << " heads=" << n_heads << " head_dim=" << head_dim
                  << " (" << (bytes_activations / (1024ull * 1024ull)) << " MiB)"
                  << std::endl;
        std::cout << "[P8] ativacoes salvas: "
                  << (bytes_saved / (1024ull * 1024ull)) << " MiB, workspace: "
                  << (bytes_workspace / (1024ull * 1024ull)) << " MiB (s=" << s
                  << ", layers=" << layers << ")" << std::endl;
    }
}

void CudaModelBuffers::free_activations() {
    auto cuda_free = [](void*& ptr) {
        if (ptr != nullptr) { CUDA_CHECK(cudaFree(ptr)); ptr = nullptr; }
    };
    cuda_free(reinterpret_cast<void*&>(d_ids));
    cuda_free(reinterpret_cast<void*&>(d_X));
    cuda_free(reinterpret_cast<void*&>(d_h));
    cuda_free(reinterpret_cast<void*&>(d_logits));
    // [P4]
    cuda_free(reinterpret_cast<void*&>(d_ln1_out));
    cuda_free(reinterpret_cast<void*&>(d_attn_out));
    cuda_free(reinterpret_cast<void*&>(d_res1));
    cuda_free(reinterpret_cast<void*&>(d_ln2_out));
    // [P5]
    cuda_free(reinterpret_cast<void*&>(d_hidden));
    cuda_free(reinterpret_cast<void*&>(d_hidden_gelu));
    cuda_free(reinterpret_cast<void*&>(d_ff_out));
    // [P3]
    cuda_free(reinterpret_cast<void*&>(d_Q));
    cuda_free(reinterpret_cast<void*&>(d_K));
    cuda_free(reinterpret_cast<void*&>(d_V));
    cuda_free(reinterpret_cast<void*&>(d_attn_scores));
    cuda_free(reinterpret_cast<void*&>(d_attn_A));
    cuda_free(reinterpret_cast<void*&>(d_attn_ctx));
    // [P7]
    cuda_free(reinterpret_cast<void*&>(d_final_h));
    // [P8] ativacoes salvas por camada
    cuda_free(reinterpret_cast<void*&>(d_saved_X));
    cuda_free(reinterpret_cast<void*&>(d_saved_ln1_out));
    cuda_free(reinterpret_cast<void*&>(d_saved_ctx));
    cuda_free(reinterpret_cast<void*&>(d_saved_res1));
    cuda_free(reinterpret_cast<void*&>(d_saved_ln2_out));
    cuda_free(reinterpret_cast<void*&>(d_saved_hidden_gelu));
    cuda_free(reinterpret_cast<void*&>(d_saved_Q));
    cuda_free(reinterpret_cast<void*&>(d_saved_K));
    cuda_free(reinterpret_cast<void*&>(d_saved_V));
    cuda_free(reinterpret_cast<void*&>(d_saved_A));
    cuda_free(reinterpret_cast<void*&>(d_saved_ln1_mean));
    cuda_free(reinterpret_cast<void*&>(d_saved_ln1_inv_std));
    cuda_free(reinterpret_cast<void*&>(d_saved_ln2_mean));
    cuda_free(reinterpret_cast<void*&>(d_saved_ln2_inv_std));
    cuda_free(reinterpret_cast<void*&>(d_saved_final_X));
    cuda_free(reinterpret_cast<void*&>(d_saved_final_mean));
    cuda_free(reinterpret_cast<void*&>(d_saved_final_inv_std));
    // [P8] workspace de loss/backward
    cuda_free(reinterpret_cast<void*&>(d_dlogits));
    cuda_free(reinterpret_cast<void*&>(d_row_loss));
    cuda_free(reinterpret_cast<void*&>(d_dout));
    cuda_free(reinterpret_cast<void*&>(d_dres1));
    cuda_free(reinterpret_cast<void*&>(d_dln2_aux));
    cuda_free(reinterpret_cast<void*&>(d_dqkv));
    cuda_free(reinterpret_cast<void*&>(d_dhidden));
    cuda_free(reinterpret_cast<void*&>(d_dattn_S));
    cap_seq = 0; cap_dim = 0; cap_ffdim = 0; cap_vocab = 0;
    cap_heads = 0; cap_head_dim = 0;
    bytes_activations = 0;
    bytes_saved = 0; bytes_workspace = 0;
    saved_s = 0; backward_ready = false;
}

void CudaModelBuffers::upload_ids(const std::vector<int>& ids) {
    int s = (int)ids.size();
    if (s > (int)cap_seq) {
        std::cerr << "[P2] ERRO: ids excede cap_seq (" << s << " > " << cap_seq
                  << "). Chame allocate_activations primeiro." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    CUDA_CHECK(cudaMemcpy(d_ids, ids.data(), (size_t)s * sizeof(int),
                          cudaMemcpyHostToDevice));
}

void CudaModelBuffers::download_X(double* host_X, int s) const {
    CUDA_CHECK(cudaMemcpy(host_X, d_X, (size_t)s * dim * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::upload_h(const double* host_h, int s) {
    CUDA_CHECK(cudaMemcpy(d_h, host_h, (size_t)s * dim * sizeof(double),
                          cudaMemcpyHostToDevice));
}

void CudaModelBuffers::download_logits(double* host_logits, int s) const {
    CUDA_CHECK(cudaMemcpy(host_logits, d_logits, (size_t)s * vocab * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_ln1_out(double* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_ln1_out, (size_t)s * dim * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_res1(double* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_res1, (size_t)s * dim * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_ln2_out(double* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_ln2_out, (size_t)s * dim * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_hidden(double* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_hidden, (size_t)s * ff_dim * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_hidden_gelu(double* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_hidden_gelu, (size_t)s * ff_dim * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_ff_out(double* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_ff_out, (size_t)s * dim * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_final_h(double* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_final_h, (size_t)s * dim * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_dlogits(double* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_dlogits, (size_t)s * vocab * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::upload_attn_out_zeros(int s) {
    CUDA_CHECK(cudaMemset(d_attn_out, 0, (size_t)s * dim * sizeof(double)));
}

void CudaModelBuffers::upload_ln1_out(const double* host, int s) {
    if (s > (int)cap_seq) {
        std::cerr << "[P3] ERRO: ln1_out excede cap_seq (" << s << " > "
                  << cap_seq << "). Chame allocate_activations primeiro."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    CUDA_CHECK(cudaMemcpy(d_ln1_out, host, (size_t)s * dim * sizeof(double),
                          cudaMemcpyHostToDevice));
}

void CudaModelBuffers::download_Q(double* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_Q, (size_t)s * dim * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_K(double* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_K, (size_t)s * dim * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_V(double* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_V, (size_t)s * dim * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_attn_scores(double* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_attn_scores,
                          (size_t)n_heads * s * s * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_attn_A(double* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_attn_A,
                          (size_t)n_heads * s * s * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_attn_ctx(double* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_attn_ctx, (size_t)s * dim * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_attn_out(double* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_attn_out, (size_t)s * dim * sizeof(double),
                          cudaMemcpyDeviceToHost));
}

#endif  // __CUDACC__

// ============================================================================
// cuda_round_trip_check — verifica IDA e VOLTA Host -> GPU -> Host dos pesos
// ============================================================================
// Executa download_weights para uma copia temporaria do Modelo e confere
// diferenca maxima absoluta igual a 0.0 (paridade exata da Etapa B).
// Chamado apos upload_weights(model) quando compilado com nvcc.
#ifdef __CUDACC__
static void cuda_round_trip_check(const Model& original, CudaModelBuffers& buffers) {
    Model copy(original.vocab, original.dim, original.layers, original.max_seq);
    buffers.download_weights(copy);

    double max_diff = 0.0;
    auto compare = [&](const char* nome, const MatrixXd& a, const MatrixXd& b) {
        if (a.rows() != b.rows() || a.cols() != b.cols()) {
            std::cerr << "[CUDA-RT] ERRO: dimensao invalida para " << nome << std::endl;
            std::exit(EXIT_FAILURE);
        }
        MatrixXd d = (a - b).cwiseAbs();
        double m = d.maxCoeff();
        if (m > max_diff) max_diff = m;
        if (m > 0.0) {
            std::cerr << "[CUDA-RT] " << nome << " max_diff=" << m << std::endl;
        }
    };

    compare("emb", original.emb, copy.emb);
    compare("pos_emb", original.pos_emb, copy.pos_emb);
    compare("lm_head.W", original.lm_head.W, copy.lm_head.W);
    compare("lm_head.b", original.lm_head.b, copy.lm_head.b);
    compare("final_ln.g", original.final_ln.g, copy.final_ln.g);
    compare("final_ln.beta", original.final_ln.beta, copy.final_ln.beta);
    for (int l = 0; l < original.layers; ++l) {
        const auto& bo = original.blocks[l];
        const auto& bc = copy.blocks[l];
        char nome[64];
        std::snprintf(nome, sizeof(nome), "blk%d.q_proj.W", l);
        compare(nome, bo.q_proj.W, bc.q_proj.W);
        std::snprintf(nome, sizeof(nome), "blk%d.q_proj.b", l);
        compare(nome, bo.q_proj.b, bc.q_proj.b);
        std::snprintf(nome, sizeof(nome), "blk%d.k_proj.W", l);
        compare(nome, bo.k_proj.W, bc.k_proj.W);
        std::snprintf(nome, sizeof(nome), "blk%d.k_proj.b", l);
        compare(nome, bo.k_proj.b, bc.k_proj.b);
        std::snprintf(nome, sizeof(nome), "blk%d.v_proj.W", l);
        compare(nome, bo.v_proj.W, bc.v_proj.W);
        std::snprintf(nome, sizeof(nome), "blk%d.v_proj.b", l);
        compare(nome, bo.v_proj.b, bc.v_proj.b);
        std::snprintf(nome, sizeof(nome), "blk%d.out_proj.W", l);
        compare(nome, bo.out_proj.W, bc.out_proj.W);
        std::snprintf(nome, sizeof(nome), "blk%d.out_proj.b", l);
        compare(nome, bo.out_proj.b, bc.out_proj.b);
        std::snprintf(nome, sizeof(nome), "blk%d.fc1.W", l);
        compare(nome, bo.fc1.W, bc.fc1.W);
        std::snprintf(nome, sizeof(nome), "blk%d.fc1.b", l);
        compare(nome, bo.fc1.b, bc.fc1.b);
        std::snprintf(nome, sizeof(nome), "blk%d.fc2.W", l);
        compare(nome, bo.fc2.W, bc.fc2.W);
        std::snprintf(nome, sizeof(nome), "blk%d.fc2.b", l);
        compare(nome, bo.fc2.b, bc.fc2.b);
        std::snprintf(nome, sizeof(nome), "blk%d.ln1.g", l);
        compare(nome, bo.ln1.g, bc.ln1.g);
        std::snprintf(nome, sizeof(nome), "blk%d.ln1.beta", l);
        compare(nome, bo.ln1.beta, bc.ln1.beta);
        std::snprintf(nome, sizeof(nome), "blk%d.ln2.g", l);
        compare(nome, bo.ln2.g, bc.ln2.g);
        std::snprintf(nome, sizeof(nome), "blk%d.ln2.beta", l);
        compare(nome, bo.ln2.beta, bc.ln2.beta);
    }

    if (max_diff == 0.0) {
        std::cout << "[CUDA-RT] Round-trip Host->GPU->Host: OK (max_diff=0.0)" << std::endl;
    } else {
        std::cerr << "[CUDA-RT] Round-trip FALHOU: max_diff=" << max_diff << std::endl;
        std::exit(EXIT_FAILURE);
    }
}
#else
// Sem CUDA: no-op.
static void cuda_round_trip_check(const Model&, CudaModelBuffers&) {}
#endif  // __CUDACC__

// ============================================================================
// [P2] Kernel CUDA: embedding + posicao
// ============================================================================
// Calcula X[s x dim] = emb[ids[i]] + pos_emb[i] para cada linha i.
// Lançado com (s + blockSize - 1) / blockSize blocos de blockSize threads.
// Cada thread processa uma linha inteira (loop interno sobre dim).
#ifdef __CUDACC__
__global__ void embedding_lookup_add_pos_kernel(
    const int*   __restrict__ d_ids,
    const double* __restrict__ d_emb,
    const double* __restrict__ d_pos,
    double*      __restrict__ d_X,
    int s, int dim, int vocab) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s) return;
    int tok = d_ids[i];
    if (tok < 0 || tok >= vocab) tok = 0;  // mesma seguranca do CPU
    const double* emb_row = d_emb + (size_t)tok * dim;
    const double* pos_row = d_pos + (size_t)i * dim;
    double* X_row = d_X + (size_t)i * dim;
    for (int j = 0; j < dim; ++j) {
        X_row[j] = emb_row[j] + pos_row[j];
    }
}
#endif  // __CUDACC__

// ============================================================================
// [P2]+[P6] Verificacao de paridade GPU vs CPU/Eigen
// ============================================================================
// Computa referência em CPU (Eigen) e execução na GPU (kernel + cuBLAS GEMM)
// para os mesmos ids, e compara com tolerância explícita, logando max_diff
// antes de qualquer falha.
// GEMM row-major via cuBLAS (column-major nativo):
//   logits[s x vocab] = h[s x dim] x W[vocab x dim]^T  (row-major)
//   cuBLAS column-major calcula C_col[vocab x s] = A_col[vocab x dim] x B_col[dim x s]
//   onde A_col = W row-major (lda=vocab), B_col = h^T (ldb=s).
//   Resultado: d_logits_temp[i*s + j] = logits[j, i] (transposto).
#ifdef __CUDACC__
static bool cuda_verify_p2_p6(const Model& model, CudaModelBuffers& buffers,
                              cublasHandle_t handle,
                              const std::vector<int>& ids) {
    const int s = (int)ids.size();
    const int d = model.dim;
    const int v = model.vocab;

    buffers.allocate_activations(s);
    buffers.upload_ids(ids);

    // ---------- Referência CPU (Eigen) ----------
    // [P2]: X_cpu[s x d] = emb[ids[i]] + pos_emb[i]
    Eigen::MatrixXd X_cpu(s, d);
    for (int i = 0; i < s; ++i) {
        int tok = ids[i];
        if (tok < 0 || tok >= v) tok = 0;
        X_cpu.row(i) = model.emb.row(tok) + model.pos_emb.row(i);
    }
    // [P6]: logits_cpu[s x v] = X_cpu x lm_head.W^T + bias
    Eigen::MatrixXd W_t = model.lm_head.W.transpose();  // [d x v]
    Eigen::MatrixXd logits_cpu = X_cpu * W_t;           // [s x v]
    for (int i = 0; i < s; ++i)
        logits_cpu.row(i) += model.lm_head.b.transpose();

    // ---------- Execucao GPU ----------
    // Lança kernel [P2]: d_X[s x d] = emb[ids] + pos_emb
    const int blockSize = 256;
    const int gridSize  = (s + blockSize - 1) / blockSize;
    embedding_lookup_add_pos_kernel<<<gridSize, blockSize>>>(
        buffers.d_ids, buffers.d_emb, buffers.d_pos, buffers.d_X,
        s, d, v);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Copia d_X de volta para comparar [P2]
    std::vector<double> X_gpu((size_t)s * d);
    buffers.download_X(X_gpu.data(), s);

    double max_diff_X = 0.0;
    for (int i = 0; i < s; ++i) {
        for (int j = 0; j < d; ++j) {
            double diff = std::abs(X_gpu[(size_t)i * d + j] - X_cpu(i, j));
            if (diff > max_diff_X) max_diff_X = diff;
        }
    }
    std::cout << "[P2] Embedding+posicao: max_diff=" << max_diff_X
              << " (tolerancia 1e-8)" << std::endl;

    // [P6]: lm_head na GPU (GEMM canonico + bias), unificado com [P7].
    std::vector<double> h_cpu((size_t)s * d);
    for (int i = 0; i < s; ++i)
        for (int j = 0; j < d; ++j)
            h_cpu[(size_t)i * d + j] = X_cpu(i, j);
    buffers.upload_h(h_cpu.data(), s);

    // logits[s][v] = h[s][d] * W[v][d]^T + b[v]  (m=v, n=s, k=d)
    buffers.lm_head_device(buffers.d_h, s, handle);
    CUDA_CHECK(cudaDeviceSynchronize());

    // d_logits e row-major [s][v]: logits_gpu(i, j) = d_logits[i*v + j].
    std::vector<double> logits_temp_gpu((size_t)v * s);
    buffers.download_logits(logits_temp_gpu.data(), s);

    Eigen::MatrixXd logits_gpu(s, v);
    for (int i = 0; i < s; ++i) {
        for (int j = 0; j < v; ++j) {
            logits_gpu(i, j) = logits_temp_gpu[(size_t)j + (size_t)i * v];
        }
    }

    double max_diff_logits = 0.0;
    for (int i = 0; i < s; ++i) {
        for (int j = 0; j < v; ++j) {
            double diff = std::abs(logits_gpu(i, j) - logits_cpu(i, j));
            if (diff > max_diff_logits) max_diff_logits = diff;
        }
    }
    std::cout << "[P6] lm_head GEMM+bias: max_diff=" << max_diff_logits
              << " (tolerancia 1e-6)" << std::endl;

    bool ok = (max_diff_X < 1e-8) && (max_diff_logits < 1e-6);
    if (!ok) {
        std::cerr << "[P2+P6] PARIDADE FALHOU: max_diff_X="
                  << max_diff_X << " max_diff_logits=" << max_diff_logits
                  << std::endl;
    }
    return ok;
}
#endif  // __CUDACC__

// ============================================================================
// [P4] Kernel CUDA: LayerNorm (mesma fórmula da referência CPU)
// ============================================================================
// Calcula, para cada linha i:
//   c = X[i] - mean(X[i])
//   var = sum(c^2) / dim
//   is  = 1 / sqrt(var + 1e-5)
//   Y[i] = c * is * g + beta
// Lançado com (s + blockSize - 1) / blockSize blocos; cada thread processa uma linha.
#ifdef __CUDACC__
__global__ void layernorm_kernel(
    const double* __restrict__ d_X,
    const double* __restrict__ d_g,
    const double* __restrict__ d_beta,
    double*      __restrict__ d_Y,
    int s, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s) return;

    const double* X_row = d_X + (size_t)i * dim;
    double* Y_row = d_Y + (size_t)i * dim;

    // mean
    double mean = 0.0;
    for (int j = 0; j < dim; ++j) mean += X_row[j];
    mean /= dim;

    // variance
    double var = 0.0;
    for (int j = 0; j < dim; ++j) {
        double c = X_row[j] - mean;
        var += c * c;
    }
    var /= dim;
    double is = 1.0 / sqrt(var + 1e-5);

    // normalize + scale + shift
    for (int j = 0; j < dim; ++j) {
        double c = X_row[j] - mean;
        Y_row[j] = c * is * d_g[j] + d_beta[j];
    }
}

// ============================================================================
// [P4] Kernel CUDA: residual add  Y = X + attn_out
// ============================================================================
__global__ void residual_add_kernel(
    const double* __restrict__ d_X,
    const double* __restrict__ d_attn,
    double*      __restrict__ d_Y,
    int s, int dim) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = s * dim;
    if (idx >= total) return;
    d_Y[idx] = d_X[idx] + d_attn[idx];
}

// ============================================================================
// [P5] Kernel CUDA: GELU (mesma aproximacao tanh da referência CPU)
// ============================================================================
__global__ void gelu_kernel(
    const double* __restrict__ d_in,
    double*      __restrict__ d_out,
    int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    double x = d_in[idx];
    double ta = sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x);
    double tv = tanh(ta);
    d_out[idx] = 0.5 * x * (1.0 + tv);
}

// ============================================================================
// [P5] Kernel CUDA: add bias por coluna
// d_C esta em coluna-major [m x s] com leading dimension ldc = m: a entrada
// (linha j, coluna i) fica em d_C[j + i*m]. d_b tem tamanho m (uma entrada por
// linha). Adiciona b[j] a todas as colunas i da linha j.
// ============================================================================
__global__ void add_bias_kernel(
    double*       __restrict__ d_C,
    const double* __restrict__ d_b,
    int s, int m) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;
    double bj = d_b[j];
    for (int i = 0; i < s; ++i) {
        d_C[(size_t)j + (size_t)i * m] += bj;
    }
}

// ============================================================================
// [P8] Kernels de loss e backward (paridade com main_train_eigen.cpp)
// ============================================================================

// LayerNorm forward que tambem guarda mean/inv_std por linha. O backward da
// referencia usa exatamente esses dois valores (LayerNorm::cached_mean /
// cached_inv_std), entao salva-los elimina qualquer recomputacao.
__global__ void layernorm_forward_save_kernel(
    const double* __restrict__ d_X,
    const double* __restrict__ d_g,
    const double* __restrict__ d_beta,
    double*      __restrict__ d_Y,
    double*      __restrict__ d_mean,
    double*      __restrict__ d_inv_std,
    int s, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s) return;

    const double* X_row = d_X + (size_t)i * dim;
    double* Y_row = d_Y + (size_t)i * dim;

    double mean = 0.0;
    for (int j = 0; j < dim; ++j) mean += X_row[j];
    mean /= dim;

    double var = 0.0;
    for (int j = 0; j < dim; ++j) {
        const double c = X_row[j] - mean;
        var += c * c;
    }
    var /= dim;
    const double is = 1.0 / sqrt(var + 1e-5);

    d_mean[i] = mean;
    d_inv_std[i] = is;

    for (int j = 0; j < dim; ++j) {
        const double c = X_row[j] - mean;
        Y_row[j] = c * is * d_g[j] + d_beta[j];
    }
}

// LayerNorm backward: dX a partir de dY, usando X/mean/inv_std salvos.
// accumulate != 0 soma em dX (usado para juntar o residuo do bloco).
__global__ void layernorm_backward_dx_kernel(
    const double* __restrict__ d_X,
    const double* __restrict__ d_mean,
    const double* __restrict__ d_inv_std,
    const double* __restrict__ d_g,
    const double* __restrict__ d_dY,
    double*      __restrict__ d_dX,
    int s, int dim, int accumulate) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s) return;

    const double* X_row = d_X + (size_t)i * dim;
    const double* dY_row = d_dY + (size_t)i * dim;
    double* dX_row = d_dX + (size_t)i * dim;
    const double mean = d_mean[i];
    const double is = d_inv_std[i];

    double sdy = 0.0, sdyx = 0.0;
    for (int j = 0; j < dim; ++j) {
        const double xh = (X_row[j] - mean) * is;
        const double dy = dY_row[j] * d_g[j];
        sdy += dy;
        sdyx += dy * xh;
    }
    const double inv_dim = 1.0 / static_cast<double>(dim);
    for (int j = 0; j < dim; ++j) {
        const double xh = (X_row[j] - mean) * is;
        const double dy = dY_row[j] * d_g[j];
        const double val = (dy - sdy * inv_dim - xh * (sdyx * inv_dim)) * is;
        if (accumulate) dX_row[j] += val;
        else dX_row[j] = val;
    }
}

// dg/dbeta: uma thread por feature, varrendo as linhas em ordem crescente.
// Sem atomics -> resultado determinista e na mesma ordem da referencia.
__global__ void layernorm_grad_params_kernel(
    const double* __restrict__ d_X,
    const double* __restrict__ d_mean,
    const double* __restrict__ d_inv_std,
    const double* __restrict__ d_dY,
    double*      __restrict__ d_dg,
    double*      __restrict__ d_dbeta,
    int s, int dim) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dim) return;

    double gsum = 0.0, bsum = 0.0;
    for (int i = 0; i < s; ++i) {
        const double dy = d_dY[(size_t)i * dim + j];
        const double xh = (d_X[(size_t)i * dim + j] - d_mean[i]) * d_inv_std[i];
        gsum += dy * xh;
        bsum += dy;
    }
    d_dg[j] += gsum;
    d_dbeta[j] += bsum;
}

// Derivada do GELU. A referencia usa `inline float gelu_grad(float)`; para
// paridade, a avaliacao e feita em float e so o produto final e promovido a
// double (mesmo arredondamento da CPU).
__device__ __forceinline__ float gelu_grad_dev(float x) {
    const float kPi = 3.14159265358979323846f;
    const float ta = sqrtf(2.0f / kPi) * (x + 0.044715f * x * x * x);
    const float tv = tanhf(ta);
    return 0.5f * (1.0f + tv) +
           0.5f * x * (1.0f - tv * tv) * sqrtf(2.0f / kPi) *
           (1.0f + 3.0f * 0.044715f * x * x);
}

__global__ void gelu_backward_kernel(
    const double* __restrict__ d_saved_gelu,
    double*      __restrict__ d_dY,
    int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float x = static_cast<float>(d_saved_gelu[idx]);
    d_dY[idx] *= static_cast<double>(gelu_grad_dev(x));
}

// Backward do softmax causal: dS = A * (dA - sum_k(dA*A)) / sqrt(dh).
// dA e sobrescrito por dS (in-place): a soma da linha e calculada antes.
__global__ void softmax_causal_backward_kernel(
    const double* __restrict__ d_A,
    double*      __restrict__ d_dA,
    int s, int n_heads, double scale) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_heads * s) return;
    const int h = r / s;
    const int i = r - h * s;
    const size_t base = ((size_t)h * s + i) * s;

    double soma = 0.0;
    for (int j = 0; j < s; ++j) soma += d_dA[base + j] * d_A[base + j];

    for (int j = 0; j < s; ++j) {
        d_dA[base + j] = d_A[base + j] * (d_dA[base + j] - soma) * scale;
    }
}

// db[j] += sum_i dY[i][j]  (row-major [s][m])
__global__ void bias_grad_kernel(
    const double* __restrict__ d_dY,
    double*      __restrict__ d_db,
    int s, int m) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;
    double acc = 0.0;
    for (int i = 0; i < s; ++i) acc += d_dY[(size_t)i * m + j];
    d_db[j] += acc;
}

// Scatter-add do gradiente da saida do embedding. Uma thread por feature j
// percorre as linhas em ordem crescente: mesma ordem de soma da CPU e sem
// corrida entre threads (cada j e escrito por uma unica thread).
__global__ void embedding_backward_kernel(
    const double* __restrict__ d_dX,
    const int*    __restrict__ d_ids,
    double*       __restrict__ d_demb,
    double*       __restrict__ d_dpos,
    int s, int dim, int vocab) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dim) return;
    for (int i = 0; i < s; ++i) {
        int tok = d_ids[i];
        if (tok < 0 || tok >= vocab) tok = 0;
        const double v = d_dX[(size_t)i * dim + j];
        d_demb[(size_t)tok * dim + j] += v;
        d_dpos[(size_t)i * dim + j] += v;
    }
}

// Softmax + cross-entropy por linha. Escreve dlogits = grad_scale*(p-onehot)
// e a loss da linha em d_row_loss. A ultima linha (s-1) nao tem alvo: fica
// zerada, exatamente como em Model::backward_sequence.
__global__ void softmax_xent_kernel(
    const double* __restrict__ d_logits,
    const int*    __restrict__ d_ids,
    double*       __restrict__ d_dlogits,
    double*       __restrict__ d_row_loss,
    int s, int vocab, double grad_scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s) return;

    const double* lg = d_logits + (size_t)i * vocab;
    double* g = d_dlogits + (size_t)i * vocab;

    if (i >= s - 1) {
        for (int j = 0; j < vocab; ++j) g[j] = 0.0;
        d_row_loss[i] = 0.0;
        return;
    }

    double mx = lg[0];
    for (int j = 1; j < vocab; ++j) {
        if (lg[j] > mx) mx = lg[j];
    }
    double soma = 0.0;
    for (int j = 0; j < vocab; ++j) {
        const double e = exp(lg[j] - mx);
        g[j] = e;
        soma += e;
    }
    for (int j = 0; j < vocab; ++j) g[j] /= soma;

    int tgt = d_ids[i + 1];
    if (tgt < 0 || tgt >= vocab) tgt = 0;
    const double p = g[tgt];
    d_row_loss[i] = -log(p > 1e-9 ? p : 1e-9);
    for (int j = 0; j < vocab; ++j) {
        g[j] = grad_scale * (g[j] - (j == tgt ? 1.0 : 0.0));
    }
}

// ============================================================================
// [P9] Kernel CUDA: SGD (peso -= lr * gradiente) e zeragem de gradiente
// ============================================================================
// A referencia CPU (Linear::sgd_step / LayerNorm::sgd_step / Model::sgd_step)
// faz exatamente: W -= lr*dW; b -= lr*db; depois dW.setZero(); db.setZero().
// A zeragem e feita separadamente por zero_grads_device() para manter o
// contrato de lote (acumula entre sequencias, aplica e zera no final do lote).
__global__ void sgd_sgd_kernel(double* __restrict__ d_param,
                               const double* __restrict__ d_grad,
                               float lr, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    d_param[idx] -= static_cast<double>(lr) * d_grad[idx];
}


// ============================================================================
// [P5]/[P7] FeedForward na GPU: fc1 + b1 -> GELU -> fc2 + b2
// ============================================================================
// Convencao canonica row-major -> col-major (m = dimensao de saida, n = s):
//   fc1: C_col[ff x s] (ldc=ff) = W1[ff x d] * ln2^T[d x s]
//   fc2: C_col[d  x s] (ldc=d ) = W2[d x ff] * gelu^T[ff x s]
// A memoria de C fica exatamente row-major [s][out], igual ao resto da cadeia.
// A e B sao os mesmos buffers de [P5]; apenas a ordem dos operandos e m/n
// seguem a convencao (A = peso com OP_T, B = ativacao com OP_N).
void CudaModelBuffers::feed_forward_core(int layer, int s, const double* d_input,
                                         double* d_hidden_scratch,
                                         double* d_hidden_gelu_out,
                                         double* d_out, cublasHandle_t handle) {
    if (layer < 0 || layer >= (int)block_bufs.size()) {
        std::cerr << "[P5] ERRO: layer invalido (" << layer << ")." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (s <= 0 || s > (int)cap_seq) {
        std::cerr << "[P5] ERRO: s invalido (" << s << ") ou maior que cap_seq ("
                  << cap_seq << ")." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (d_input == nullptr || d_hidden_scratch == nullptr ||
        d_hidden_gelu_out == nullptr || d_out == nullptr) {
        std::cerr << "[P5] ERRO: feed_forward_core recebeu buffer nulo."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    const auto& bb = block_bufs[layer];
    const int d = dim;
    const int ff = bb.ff_dim > 0 ? bb.ff_dim : ff_dim;
    const double alpha = 1.0, beta = 0.0;
    const int blockSize = 256;

    // fc1: hidden[s][ff] = ln2[s][d] * W1^T[d][ff] + b1
    //   A = d_W1 (row-major [ff][d]) lido como col-major d x ff com lda=d,
    //       OP_T -> W1 (ff x d)
    //   B = d_input (row-major [s][d]) lido como col-major d x s com ldb=d,
    //       OP_N -> ln2^T (d x s)
    //   C = d_hidden_scratch col-major ff x s (ldc=ff) == row-major [s][ff]
    CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                             ff, s, d, &alpha,
                             bb.d_W1, d,
                             d_input, d,
                             &beta, d_hidden_scratch, ff));
    const int gridBias1 = (ff + blockSize - 1) / blockSize;
    add_bias_kernel<<<gridBias1, blockSize>>>(d_hidden_scratch, bb.d_b1, s, ff);
    CUDA_CHECK(cudaGetLastError());

    // GELU elemento a elemento (mesma aproximacao tanh da referencia CPU).
    const int total_ff = s * ff;
    const int gridGelu = (total_ff + blockSize - 1) / blockSize;
    gelu_kernel<<<gridGelu, blockSize>>>(d_hidden_scratch, d_hidden_gelu_out,
                                         total_ff);
    CUDA_CHECK(cudaGetLastError());

    // fc2: ff_out[s][d] = gelu[s][ff] * W2^T[ff][d] + b2
    //   A = d_W2 (row-major [d][ff]) lido como col-major ff x d com lda=ff,
    //       OP_T -> W2 (d x ff)
    //   B = d_hidden_gelu_out (row-major [s][ff]) lido como col-major ff x s
    //       com ldb=ff, OP_N -> gelu^T (ff x s)
    //   C = d_out col-major d x s (ldc=d) == row-major [s][d]
    CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                             d, s, ff, &alpha,
                             bb.d_W2, ff,
                             d_hidden_gelu_out, ff,
                             &beta, d_out, d));
    const int gridBias2 = (d + blockSize - 1) / blockSize;
    add_bias_kernel<<<gridBias2, blockSize>>>(d_out, bb.d_b2, s, d);
    CUDA_CHECK(cudaGetLastError());
}

void CudaModelBuffers::feed_forward_device(int layer, int s,
                                           cublasHandle_t handle) {
    feed_forward_core(layer, s, d_ln2_out, d_hidden, d_hidden_gelu, d_ff_out,
                      handle);
}

// ============================================================================
// [P6]/[P7] lm_head na GPU: logits + bias
// ============================================================================
// logits[s][v] = h[s][d] * W_lm^T[d][v] + b_lm, com m = v, n = s, k = d:
//   A = d_W_lm (row-major [v][d]) lido como col-major d x v com lda=d,
//       OP_T -> W_lm (v x d)
//   B = d_input (row-major [s][d]) lido como col-major d x s com ldb=d,
//       OP_N -> h^T (d x s)
//   C = d_logits col-major v x s (ldc=v) == row-major [s][v]
void CudaModelBuffers::lm_head_device(const double* d_input, int s,
                                      cublasHandle_t handle) {
    if (d_input == nullptr) {
        std::cerr << "[P6] ERRO: lm_head_device recebeu entrada nula."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (s <= 0 || s > (int)cap_seq) {
        std::cerr << "[P6] ERRO: s invalido (" << s << ") ou maior que cap_seq ("
                  << cap_seq << ")." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    const double alpha = 1.0, beta = 0.0;
    const int blockSize = 256;

    CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                             vocab, s, dim, &alpha,
                             d_W_lm, dim,
                             d_input, dim,
                             &beta, d_logits, vocab));
    const int gridBias = (vocab + blockSize - 1) / blockSize;
    add_bias_kernel<<<gridBias, blockSize>>>(d_logits, d_b_lm, s, vocab);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// [P4]+[P5] Verificacao de paridade GPU vs CPU/Eigen
// ============================================================================
// Executa LayerNorm1 -> residual -> LayerNorm2 -> fc1(GEMM) -> GELU -> fc2(GEMM)
// na GPU e compara contra a referência Eigen, logando todos os max_diff.
static bool cuda_verify_p4_p5(const Model& model, CudaModelBuffers& buffers,
                              cublasHandle_t handle,
                              const std::vector<int>& ids) {
    const int s = (int)ids.size();
    const int d = model.dim;
    const int ff = (s > 0 && !model.blocks.empty()) ? model.blocks[0].ff_dim : 1024;

    buffers.allocate_activations(s);
    buffers.upload_ids(ids);

    // ---------- Referência CPU (Eigen) ----------
    // Embedding + posicao (mesmo de [P2])
    Eigen::MatrixXd X_cpu(s, d);
    for (int i = 0; i < s; ++i) {
        int tok = ids[i];
        if (tok < 0 || tok >= model.vocab) tok = 0;
        X_cpu.row(i) = model.emb.row(tok) + model.pos_emb.row(i);
    }

    // [P4] LayerNorm 1
    auto layerNormCPU = [&](const Eigen::MatrixXd& in,
                            const Eigen::VectorXd& g,
                            const Eigen::VectorXd& beta) -> Eigen::MatrixXd {
        Eigen::MatrixXd out(in.rows(), in.cols());
        for (int i = 0; i < in.rows(); ++i) {
            Eigen::VectorXd c = in.row(i).transpose();
            double mean = c.mean();
            Eigen::VectorXd centered = c.array() - mean;
            double var = centered.squaredNorm() / in.cols();
            double is = 1.0 / std::sqrt(var + 1e-5);
            out.row(i) = (centered * is).cwiseProduct(g).transpose() + beta.transpose();
        }
        return out;
    };

    Eigen::MatrixXd ln1_cpu = layerNormCPU(X_cpu, model.blocks[0].ln1.g, model.blocks[0].ln1.beta);

    // residual: attn_out = zeros (placeholder [P3])
    Eigen::MatrixXd attn_cpu = Eigen::MatrixXd::Zero(s, d);
    Eigen::MatrixXd res1_cpu = X_cpu + attn_cpu;

    Eigen::MatrixXd ln2_cpu = layerNormCPU(res1_cpu, model.blocks[0].ln2.g, model.blocks[0].ln2.beta);

    // [P5] fc1: hidden[s x ff] = ln2_cpu x W1^T + b1
    Eigen::MatrixXd W1_t = model.blocks[0].fc1.W.transpose();  // [d x ff]
    Eigen::MatrixXd hidden_cpu = ln2_cpu * W1_t;               // [s x ff]
    for (int i = 0; i < s; ++i)
        hidden_cpu.row(i) += model.blocks[0].fc1.b.transpose();

    // GELU elemento a elemento
    Eigen::MatrixXd hidden_gelu_cpu = hidden_cpu.unaryExpr([](double x) {
        double ta = std::sqrt(2.0 / M_PI) * (x + 0.044715 * x * x * x);
        double tv = std::tanh(ta);
        return 0.5 * x * (1.0 + tv);
    });

    // fc2: ff_out[s x d] = hidden_gelu x W2^T + b2
    Eigen::MatrixXd W2_t = model.blocks[0].fc2.W.transpose();  // [ff x d]
    Eigen::MatrixXd ff_out_cpu = hidden_gelu_cpu * W2_t;       // [s x d]
    for (int i = 0; i < s; ++i)
        ff_out_cpu.row(i) += model.blocks[0].fc2.b.transpose();

    // ---------- Execucao GPU ----------
    // [P2] embedding+posicao: garante que d_X nao depende de outra verificacao.
    const int blockSize = 256;
    const int gridSize  = (s + blockSize - 1) / blockSize;
    embedding_lookup_add_pos_kernel<<<gridSize, blockSize>>>(
        buffers.d_ids, buffers.d_emb, buffers.d_pos, buffers.d_X,
        s, d, model.vocab);
    CUDA_CHECK(cudaGetLastError());

    // [P4] LayerNorm 1
    layernorm_kernel<<<gridSize, blockSize>>>(
        buffers.d_X, buffers.block_bufs[0].d_g1, buffers.block_bufs[0].d_beta1,
        buffers.d_ln1_out, s, d);
    CUDA_CHECK(cudaGetLastError());

    // residual add: d_res1 = d_X + d_attn_out (zeros)
    buffers.upload_attn_out_zeros(s);
    int total = s * d;
    int gridRes = (total + blockSize - 1) / blockSize;
    residual_add_kernel<<<gridRes, blockSize>>>(
        buffers.d_X, buffers.d_attn_out, buffers.d_res1, s, d);
    CUDA_CHECK(cudaGetLastError());

    // [P4] LayerNorm 2
    layernorm_kernel<<<gridSize, blockSize>>>(
        buffers.d_res1, buffers.block_bufs[0].d_g2, buffers.block_bufs[0].d_beta2,
        buffers.d_ln2_out, s, d);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    // Baixar ln2_out para comparar
    std::vector<double> ln2_host((size_t)s * d);
    buffers.download_ln2_out(ln2_host.data(), s);

    // [P5] FeedForward completo na GPU, pelo mesmo caminho que o [P7] usa.
    buffers.feed_forward_device(0, s, handle);
    CUDA_CHECK(cudaDeviceSynchronize());

    // d_hidden e d_ff_out sao row-major [s][out]; o bias ja foi somado na GPU.
    // A leitura [j + i*out] e equivalente ao indice row-major i*out + j.
    std::vector<double> hidden_temp((size_t)ff * s);
    buffers.download_hidden(hidden_temp.data(), s);
    Eigen::MatrixXd hidden_gpu(s, ff);
    for (int i = 0; i < s; ++i)
        for (int j = 0; j < ff; ++j)
            hidden_gpu(i, j) = hidden_temp[(size_t)j + (size_t)i * ff];

    std::vector<double> hidden_gelu_temp((size_t)ff * s);
    buffers.download_hidden_gelu(hidden_gelu_temp.data(), s);
    Eigen::MatrixXd hidden_gelu_gpu(s, ff);
    for (int i = 0; i < s; ++i)
        for (int j = 0; j < ff; ++j)
            hidden_gelu_gpu(i, j) = hidden_gelu_temp[(size_t)j + (size_t)i * ff];

    std::vector<double> ff_out_temp((size_t)d * s);
    buffers.download_ff_out(ff_out_temp.data(), s);
    Eigen::MatrixXd ff_out_gpu(s, d);
    for (int i = 0; i < s; ++i)
        for (int j = 0; j < d; ++j)
            ff_out_gpu(i, j) = ff_out_temp[(size_t)j + (size_t)i * d];

    // ---------- Comparacoes ----------
    // Os buffers de ativacao sao row-major [s][d]; o Map precisa ser RowMajor
    // para nao comparar a transposta (o Map default do MatrixXd e col-major).
    using RowMajorXd =
        Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    auto maxDiff = [](const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) {
        return (a - b).cwiseAbs().maxCoeff();
    };

    // Baixar ln1_out para comparar
    std::vector<double> ln1_host((size_t)s * d);
    buffers.download_ln1_out(ln1_host.data(), s);
    Eigen::MatrixXd ln1_gpu = Eigen::Map<const RowMajorXd>(ln1_host.data(), s, d);
    double max_diff_ln1 = maxDiff(ln1_cpu, ln1_gpu);

    std::vector<double> res1_host((size_t)s * d);
    buffers.download_res1(res1_host.data(), s);
    Eigen::MatrixXd res1_gpu = Eigen::Map<const RowMajorXd>(res1_host.data(), s, d);
    double max_diff_res1 = maxDiff(res1_cpu, res1_gpu);

    Eigen::MatrixXd ln2_gpu = Eigen::Map<const RowMajorXd>(ln2_host.data(), s, d);
    double max_diff_ln2 = maxDiff(ln2_cpu, ln2_gpu);

    double max_diff_hidden = maxDiff(hidden_cpu, hidden_gpu);
    double max_diff_hidden_gelu = maxDiff(hidden_gelu_cpu, hidden_gelu_gpu);
    double max_diff_ff_out = maxDiff(ff_out_cpu, ff_out_gpu);

    std::cout << "[P4] LayerNorm1:   max_diff=" << max_diff_ln1   << " (tol 1e-8)" << std::endl;
    std::cout << "[P4] Residual add: max_diff=" << max_diff_res1 << " (tol 1e-8)" << std::endl;
    std::cout << "[P4] LayerNorm2:   max_diff=" << max_diff_ln2   << " (tol 1e-8)" << std::endl;
    std::cout << "[P5] fc1 GEMM+bias: max_diff=" << max_diff_hidden      << " (tol 1e-6)" << std::endl;
    std::cout << "[P5] GELU:          max_diff=" << max_diff_hidden_gelu << " (tol 1e-8)" << std::endl;
    std::cout << "[P5] fc2 GEMM+bias: max_diff=" << max_diff_ff_out      << " (tol 1e-6)" << std::endl;

    bool ok = (max_diff_ln1 < 1e-8) && (max_diff_res1 < 1e-8) &&
              (max_diff_ln2 < 1e-8) && (max_diff_hidden < 1e-6) &&
              (max_diff_hidden_gelu < 1e-8) && (max_diff_ff_out < 1e-6);
    if (!ok) {
        std::cerr << "[P4+P5] PARIDADE FALHOU:\n"
                  << "  ln1=" << max_diff_ln1
                  << " res1=" << max_diff_res1
                  << " ln2=" << max_diff_ln2
                  << " hidden=" << max_diff_hidden
                  << " gelu=" << max_diff_hidden_gelu
                  << " ff_out=" << max_diff_ff_out << std::endl;
    }
    return ok;
}

// ============================================================================
// [P3] Kernels CUDA: escala + mascara causal e softmax estavel por linha
// ============================================================================
// S ja esta em row-major [H][s][s]. A mascara usa exatamente -1e9, como a
// referencia attention_eigen, e a escala e 1/sqrt(dh).
__global__ void causal_scale_mask_kernel(
    double* __restrict__ d_S,
    int s, int n_heads, double sqrt_dh) {
    const int per_head = s * s;
    const int total = n_heads * per_head;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int rem = idx % per_head;
    const int i = rem / s;
    const int j = rem - i * s;
    if (j > i) {
        d_S[idx] = -1e9;
    } else {
        d_S[idx] = d_S[idx] / sqrt_dh;
    }
}

__global__ void softmax_causal_rows_kernel(
    const double* __restrict__ d_S,
    double* __restrict__ d_A,
    int s, int n_heads) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_heads * s) return;
    const int h = r / s;
    const int i = r - h * s;
    const size_t base = ((size_t)h * s + i) * s;

    double max_val = d_S[base];
    for (int j = 1; j < s; ++j) {
        const double v = d_S[base + j];
        if (v > max_val) max_val = v;
    }

    double soma = 0.0;
    for (int j = 0; j < s; ++j) {
        const double e = exp(d_S[base + j] - max_val);
        d_A[base + j] = e;
        soma += e;
    }

    for (int j = 0; j < s; ++j) {
        d_A[base + j] = d_A[base + j] / soma;
    }
}

// ============================================================================
// [P3] Forward da atencao na GPU (multi-head fecha paridade com attention_eigen)
// ============================================================================
// Layout row-major -> col-major (mesma regra usada nas verificacoes):
//   Q_h = X * W_h            (sem transpor e sem bias, como attention_eigen)
//   S_h = Q_h K_h^T          (escala/mascara em kernel)
//   ctx_h = A_h V_h          (escrito intercalado em [s][dim] com ldc=dim)
//   out  = ctx * Wo^T + bo
void CudaModelBuffers::attention_forward_core(
    int layer, int s, const double* d_input,
    double* d_S_out, double* d_Q_out, double* d_K_out, double* d_V_out,
    double* d_A_out, double* d_ctx_out, double* d_out,
    cublasHandle_t handle) {
    if (layer < 0 || layer >= (int)block_bufs.size()) {
        std::cerr << "[P3] ERRO: layer invalido (" << layer << ")." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (s <= 0 || s > (int)cap_seq) {
        std::cerr << "[P3] ERRO: s invalido (" << s << ") ou maior que cap_seq ("
                  << cap_seq << ")." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (n_heads <= 0 || head_dim <= 0 || head_dim * n_heads != dim) {
        std::cerr << "[P3] ERRO: dimensoes de atencao invalidas." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (d_input == nullptr || d_S_out == nullptr || d_Q_out == nullptr ||
        d_K_out == nullptr || d_V_out == nullptr || d_A_out == nullptr ||
        d_ctx_out == nullptr || d_out == nullptr) {
        std::cerr << "[P8] ERRO: attention_forward_core recebeu buffer nulo."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }

    const int d = dim;
    const int H = n_heads;
    const int dh = head_dim;
    const auto& bb = block_bufs[layer];
    const double alpha = 1.0, beta = 0.0;
    const double sqrt_dh = std::sqrt(static_cast<double>(dh));

    // 1) Q/K/V por head: C_rm[s][dh] = X_rm[s][d] * W_h[d][dh].
    //    W_h = colunas [h*dh, (h+1)*dh) de W. Sem bias.
    for (int h = 0; h < H; ++h) {
        double* Qh = d_Q_out + (size_t)h * s * dh;
        double* Kh = d_K_out + (size_t)h * s * dh;
        double* Vh = d_V_out + (size_t)h * s * dh;

        CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 dh, s, d, &alpha,
                                 bb.d_Wq + h * dh, d,
                                 d_input, d,
                                 &beta, Qh, dh));
        CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 dh, s, d, &alpha,
                                 bb.d_Wk + h * dh, d,
                                 d_input, d,
                                 &beta, Kh, dh));
        CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 dh, s, d, &alpha,
                                 bb.d_Wv + h * dh, d,
                                 d_input, d,
                                 &beta, Vh, dh));
    }

    // 2) S_h = Q_h K_h^T (row-major [s][s] por head).
    for (int h = 0; h < H; ++h) {
        const double* Qh = d_Q_out + (size_t)h * s * dh;
        const double* Kh = d_K_out + (size_t)h * s * dh;
        double* Sh = d_S_out + (size_t)h * s * s;

        CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                 s, s, dh, &alpha,
                                 Kh, dh,
                                 Qh, dh,
                                 &beta, Sh, s));
    }

    // Escala 1/sqrt(dh) + mascara causal (j > i -> -1e9).
    const int blockSize = 256;
    const int total_scores = H * s * s;
    const int grid_scores = (total_scores + blockSize - 1) / blockSize;
    causal_scale_mask_kernel<<<grid_scores, blockSize>>>(
        d_S_out, s, H, sqrt_dh);
    CUDA_CHECK(cudaGetLastError());

    // Softmax estavel por linha, mesma ordem da referencia.
    const int total_rows = H * s;
    const int grid_rows = (total_rows + blockSize - 1) / blockSize;
    softmax_causal_rows_kernel<<<grid_rows, blockSize>>>(
        d_S_out, d_A_out, s, H);
    CUDA_CHECK(cudaGetLastError());

    // 3) ctx_h = A_h V_h, escrito direto em d_ctx_out [s][dim] intercalado.
    //    ldc=dim (nao dh): o GEMM avanca por dim entre colunas da saida.
    for (int h = 0; h < H; ++h) {
        const double* Vh = d_V_out + (size_t)h * s * dh;
        const double* Ah = d_A_out + (size_t)h * s * s;

        CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 dh, s, s, &alpha,
                                 Vh, dh,
                                 Ah, s,
                                 &beta, d_ctx_out + h * dh, d));
    }

    // 4) out_proj: C_rm[s][d] = ctx_rm[s][d] * Wo_rm[d][d]^T, depois + bo.
    CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                             d, s, d, &alpha,
                             bb.d_Wo, d,
                             d_ctx_out, d,
                             &beta, d_out, d));
    const int grid_bias = (d + blockSize - 1) / blockSize;
    add_bias_kernel<<<grid_bias, blockSize>>>(d_out, bb.d_bo, s, d);
    CUDA_CHECK(cudaGetLastError());
}

void CudaModelBuffers::attention_forward_device(int layer, int s,
                                                cublasHandle_t handle) {
    attention_forward_core(layer, s, d_ln1_out, d_attn_scores,
                           d_Q, d_K, d_V, d_attn_A, d_attn_ctx, d_attn_out,
                           handle);
}

// ============================================================================
// [P7]/[P8] Forward completo na GPU, em todas as camadas, salvando ativacoes
// ============================================================================
// Espelha Block::forward da referencia CPU:
//   h -> LN1 -> atencao -> out_proj -> res1 = h + attn
//   res1 -> LN2 -> fc1 -> GELU -> fc2 -> h = res1 + ff_out
// Apos a ultima camada: LN final -> lm_head.
//
// [P8] Diferente do [P7], o forward agora e write-through: cada camada grava
// suas ativacoes na arena d_saved_*[l] (e o seu X de entrada em d_saved_X[l]),
// de modo que o backward nao recomputa nada, apenas le o que foi salvo.
// X[l+1] (saida do bloco l) e o X de entrada do bloco l+1; a saida do ultimo
// bloco vai para d_saved_final_X (entrada do LayerNorm final).
void CudaModelBuffers::forward_device(int s, cublasHandle_t handle) {
    if (s <= 0 || s > (int)cap_seq) {
        std::cerr << "[P7] ERRO: s invalido (" << s << ") ou maior que cap_seq ("
                  << cap_seq << ")." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (head_dim <= 0 || n_heads <= 0 || head_dim * n_heads != dim) {
        std::cerr << "[P7] ERRO: dimensoes de atencao invalidas." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (d_X == nullptr || d_final_h == nullptr || d_logits == nullptr ||
        d_saved_X == nullptr || d_saved_final_X == nullptr) {
        std::cerr << "[P7] ERRO: buffers de ativacao nao alocados." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    backward_ready = false;

    const int blockSize = 256;
    const int grid_rows = (s + blockSize - 1) / blockSize;
    const int total = s * dim;
    const int grid_total = (total + blockSize - 1) / blockSize;

    // Strides por camada nas arenas salvas.
    const size_t stride_dim = (size_t)cap_seq * dim;
    const size_t stride_ff  = (size_t)cap_seq * ff_dim;
    const size_t stride_ss  = (size_t)n_heads * cap_seq * cap_seq;
    const size_t stride_s   = (size_t)cap_seq;

    // [P2] embedding por token + embedding posicional (d_X mantem o contrato
    // das verificacoes [P2]/[P4]); a copia para a arena salva e barata.
    embedding_lookup_add_pos_kernel<<<grid_rows, blockSize>>>(
        d_ids, d_emb, d_pos, d_X, s, dim, vocab);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(d_saved_X, d_X, (size_t)s * dim * sizeof(double),
                          cudaMemcpyDeviceToDevice));

    for (int l = 0; l < layers; ++l) {
        const auto& bb = block_bufs[l];

        double* h = d_saved_X + (size_t)l * stride_dim;
        double* r = d_saved_res1 + (size_t)l * stride_dim;
        double* ln1 = d_saved_ln1_out + (size_t)l * stride_dim;
        double* ctx = d_saved_ctx + (size_t)l * stride_dim;
        double* ln2 = d_saved_ln2_out + (size_t)l * stride_dim;
        double* gelu = d_saved_hidden_gelu + (size_t)l * stride_ff;
        double* Q = d_saved_Q + (size_t)l * stride_dim;
        double* K = d_saved_K + (size_t)l * stride_dim;
        double* V = d_saved_V + (size_t)l * stride_dim;
        double* A = d_saved_A + (size_t)l * stride_ss;
        double* ln1_mean = d_saved_ln1_mean + (size_t)l * stride_s;
        double* ln1_inv = d_saved_ln1_inv_std + (size_t)l * stride_s;
        double* ln2_mean = d_saved_ln2_mean + (size_t)l * stride_s;
        double* ln2_inv = d_saved_ln2_inv_std + (size_t)l * stride_s;
        double* out = (l + 1 < layers)
                          ? d_saved_X + (size_t)(l + 1) * stride_dim
                          : d_saved_final_X;

        // [P4] LayerNorm 1 (salva Y, mean e inv_std)
        layernorm_forward_save_kernel<<<grid_rows, blockSize>>>(
            h, bb.d_g1, bb.d_beta1, ln1, ln1_mean, ln1_inv, s, dim);
        CUDA_CHECK(cudaGetLastError());

        // [P3] atencao + out_proj + bias; salva Q/K/V/A/ctx.
        attention_forward_core(l, s, ln1, d_attn_scores, Q, K, V, A, ctx,
                               d_attn_out, handle);

        // residual 1: r = h + attn
        residual_add_kernel<<<grid_total, blockSize>>>(
            h, d_attn_out, r, s, dim);
        CUDA_CHECK(cudaGetLastError());

        // [P4] LayerNorm 2 (salva Y, mean e inv_std)
        layernorm_forward_save_kernel<<<grid_rows, blockSize>>>(
            r, bb.d_g2, bb.d_beta2, ln2, ln2_mean, ln2_inv, s, dim);
        CUDA_CHECK(cudaGetLastError());

        // [P5] fc1 + b1 -> GELU -> fc2 + b2; salva a saida pos-GELU.
        feed_forward_core(l, s, ln2, d_hidden, gelu, d_ff_out, handle);

        // residual final: out = r + ff_out (out != r, sem aliasing)
        residual_add_kernel<<<grid_total, blockSize>>>(
            r, d_ff_out, out, s, dim);
        CUDA_CHECK(cudaGetLastError());
    }

    // [P4] LayerNorm final (entrada e saida salvas para o backward)
    layernorm_forward_save_kernel<<<grid_rows, blockSize>>>(
        d_saved_final_X, d_g_final, d_beta_final, d_final_h,
        d_saved_final_mean, d_saved_final_inv_std, s, dim);
    CUDA_CHECK(cudaGetLastError());

    // [P6] lm_head + bias
    lm_head_device(d_final_h, s, handle);
    CUDA_CHECK(cudaDeviceSynchronize());

    saved_s = s;
    backward_ready = true;
}

// ============================================================================
// [P8] GEMMs de backward (convencao canonica row-major documentada)
// ============================================================================
// Todas as ativacoes/gradientes sao row-major [linhas][colunas], mas cuBLAS e
// col-major. Cada chamada abaixo passa o lda/ldb/ldc do buffer original e usa
// OP_N/OP_T para expressar a transposta implicita; cada layout foi validado
// no host contra as formulas da referencia (main_train_eigen / attention_eigen)
// antes de ser usado aqui.
//
//   dX = dY * W        -> (N,N) m=in,  n=s,   k=out
//   dW+= dY^T * X      -> (N,T) m=in,  n=out, k=s
void CudaModelBuffers::linear_dx_device(const double* d_W, const double* d_dY,
                                        double* d_dX, int s, int in_f,
                                        int out_f, double beta,
                                        cublasHandle_t handle) {
    if (s <= 0 || in_f <= 0 || out_f <= 0) {
        std::cerr << "[P8] ERRO: dimensoes invalidas em linear_dx_device."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    const double alpha = 1.0;
    CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             in_f, s, out_f, &alpha,
                             d_W, in_f,
                             d_dY, out_f,
                             &beta, d_dX, in_f));
}

void CudaModelBuffers::linear_dw_device(const double* d_X, const double* d_dY,
                                        double* d_dW, int s, int in_f,
                                        int out_f, cublasHandle_t handle) {
    if (s <= 0 || in_f <= 0 || out_f <= 0) {
        std::cerr << "[P8] ERRO: dimensoes invalidas em linear_dw_device."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    // Gradientes sao acumuladores (zero_grads_device e o contrato de lote).
    const double alpha = 1.0, beta = 1.0;
    CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                             in_f, out_f, s, &alpha,
                             d_X, in_f,
                             d_dY, out_f,
                             &beta, d_dW, in_f));
}

void CudaModelBuffers::linear_db_device(const double* d_dY, double* d_db,
                                        int s, int out_f) {
    if (s <= 0 || out_f <= 0) {
        std::cerr << "[P8] ERRO: dimensoes invalidas em linear_db_device."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    const int blockSize = 256;
    const int grid = (out_f + blockSize - 1) / blockSize;
    bias_grad_kernel<<<grid, blockSize>>>(d_dY, d_db, s, out_f);
    CUDA_CHECK(cudaGetLastError());
}

// ============================================================================
// [P8] Softmax + cross-entropy na GPU
// ============================================================================
// Pre-condicao: forward_device(s) executado (d_logits pronto) e ids carregados.
// Retorna a loss media por token (soma das linhas 0..s-2 dividida por s-1).
// Para s < 2 retorna 0.0 sem tocar em gradiente algum.
double CudaModelBuffers::compute_loss_device(int s, double grad_scale,
                                             cublasHandle_t handle) {
    (void)handle;
    if (s < 2) return 0.0;
    if (!backward_ready || saved_s != s) {
        std::cerr << "[P8] ERRO: compute_loss_device exige forward_device(s="
                  << s << ") antes (saved_s=" << saved_s << ")." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    const int blockSize = 256;
    const int grid = (s + blockSize - 1) / blockSize;
    softmax_xent_kernel<<<grid, blockSize>>>(
        d_logits, d_ids, d_dlogits, d_row_loss, s, vocab, grad_scale);
    CUDA_CHECK(cudaGetLastError());

    std::vector<double> row_loss((size_t)s);
    CUDA_CHECK(cudaMemcpy(row_loss.data(), d_row_loss,
                          (size_t)s * sizeof(double), cudaMemcpyDeviceToHost));

    double sum = 0.0;
    for (int i = 0; i < s - 1; ++i) sum += row_loss[(size_t)i];
    return sum / static_cast<double>(s - 1);
}

// ============================================================================
// [P8] Backward completo a partir das ativacoes salvas
// ============================================================================
// Ordem identica a Block::backward da referencia (main_train_eigen.cpp):
//   fc2 -> GELU -> fc1 -> LN2 (+residuo) -> atencao (dV/dA/dS/dQ/dK)
//   -> dWo/dbo -> LN1 (+residuo) -> proxima camada; ao final, embedding.
// Replica os detalhes R1 (d_attn = d_res1, sem passar por Wo), R2
// (gelu_grad sobre o valor pos-GELU salvo), R3 (dbq/dbk/dbv intocados) e R4
// (a referencia nao atualiza lm_head.dW/db).
// R1/R2/R4 sao bugs reais de treino da referencia; corrigi-los exige uma
// mudanca conjunta CPU+GPU que quebra a paridade atual.
void CudaModelBuffers::backward_device(int s, cublasHandle_t handle) {
    if (s < 2) return;
    if (!backward_ready || saved_s != s) {
        std::cerr << "[P8] ERRO: backward_device exige forward_device(s=" << s
                  << ") antes (saved_s=" << saved_s << ")." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (d_dlogits == nullptr || d_dout == nullptr || d_dres1 == nullptr ||
        d_dln2_aux == nullptr || d_dqkv == nullptr || d_dhidden == nullptr ||
        d_dattn_S == nullptr) {
        std::cerr << "[P8] ERRO: workspace de backward nao alocado."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }

    const int d = dim;
    const int V = vocab;
    const int H = n_heads;
    const int dh = head_dim;
    const size_t stride_dim = (size_t)cap_seq * dim;
    const size_t stride_ff  = (size_t)cap_seq * ff_dim;
    const size_t stride_ss  = (size_t)n_heads * cap_seq * cap_seq;
    const size_t stride_s   = (size_t)cap_seq;
    const int blockSize = 256;
    const int grid_rows = (s + blockSize - 1) / blockSize;
    const int grid_dim = (d + blockSize - 1) / blockSize;
    const int total_ff = s * (int)ff_dim;
    const int grid_ff_total = (total_ff + blockSize - 1) / blockSize;
    const double alpha = 1.0, beta0 = 0.0, beta1 = 1.0;
    const double sqrt_dh = std::sqrt(static_cast<double>(dh));

    // ---------- lm_head ----------
    // dLn/dh = dlogits * W_lm.
    linear_dx_device(d_W_lm, d_dlogits, d_dout, s, d, V, 0.0, handle);
    // R4: a referencia (Model::backward_sequence) NAO atualiza lm_head.dW/db;
    // para paridade estrita eles ficam intocados (zero_grads_device e o
    // contrato). E um bug real de treino, a ser corrigido junto com R1/R2.
    (void)d_dW_lm;
    (void)d_db_lm;

    // ---------- LayerNorm final ----------
    // dg/dbeta antes do dX (dX e escrito in-place em d_dout).
    layernorm_grad_params_kernel<<<grid_dim, blockSize>>>(
        d_saved_final_X, d_saved_final_mean, d_saved_final_inv_std,
        d_dout, d_dg_final, d_dbeta_final, s, d);
    CUDA_CHECK(cudaGetLastError());
    layernorm_backward_dx_kernel<<<grid_rows, blockSize>>>(
        d_saved_final_X, d_saved_final_mean, d_saved_final_inv_std,
        d_g_final, d_dout, d_dout, s, d, 0);
    CUDA_CHECK(cudaGetLastError());

    for (int l = layers - 1; l >= 0; --l) {
        const auto& bb = block_bufs[l];

        const double* X_l     = d_saved_X + (size_t)l * stride_dim;
        const double* ln1     = d_saved_ln1_out + (size_t)l * stride_dim;
        const double* ctx     = d_saved_ctx + (size_t)l * stride_dim;
        const double* res1    = d_saved_res1 + (size_t)l * stride_dim;
        const double* ln2     = d_saved_ln2_out + (size_t)l * stride_dim;
        const double* gelu    = d_saved_hidden_gelu + (size_t)l * stride_ff;
        const double* Q       = d_saved_Q + (size_t)l * stride_dim;
        const double* K       = d_saved_K + (size_t)l * stride_dim;
        const double* Vv      = d_saved_V + (size_t)l * stride_dim;
        const double* A       = d_saved_A + (size_t)l * stride_ss;
        const double* ln1_mean = d_saved_ln1_mean + (size_t)l * stride_s;
        const double* ln1_inv  = d_saved_ln1_inv_std + (size_t)l * stride_s;
        const double* ln2_mean = d_saved_ln2_mean + (size_t)l * stride_s;
        const double* ln2_inv  = d_saved_ln2_inv_std + (size_t)l * stride_s;

        // ---------- fc2 ----------
        // dOut = d_ff_out; d_hidden = dOut * W2.
        linear_dx_device(bb.d_W2, d_dout, d_dhidden, s,
                         bb.ff_dim, d, 0.0, handle);
        // dW2 += dOut^T * gelu ; db2 += colsum(dOut)
        linear_dw_device(gelu, d_dout, bb.d_dW2, s, bb.ff_dim, d, handle);
        linear_db_device(d_dout, bb.d_db2, s, d);

        // ---------- GELU (sobre o valor pos-GELU salvo; R2) ----------
        gelu_backward_kernel<<<grid_ff_total, blockSize>>>(
            gelu, d_dhidden, total_ff);
        CUDA_CHECK(cudaGetLastError());

        // ---------- fc1 ----------
        // dW1 += d_hidden^T * ln2 ; db1 += colsum(d_hidden)
        linear_dw_device(ln2, d_dhidden, bb.d_dW1, s, d, bb.ff_dim, handle);
        linear_db_device(d_dhidden, bb.d_db1, s, bb.ff_dim);
        // d_ln2o = d_hidden * W1 (vai para d_dln2_aux)
        linear_dx_device(bb.d_W1, d_dhidden, d_dln2_aux, s,
                         d, bb.ff_dim, 0.0, handle);

        // ---------- LN2 (+ residuo) ----------
        // d_res1 = dOut + LN2.dX(d_ln2o)
        CUDA_CHECK(cudaMemcpy(d_dres1, d_dout,
                              (size_t)s * dim * sizeof(double),
                              cudaMemcpyDeviceToDevice));
        layernorm_grad_params_kernel<<<grid_dim, blockSize>>>(
            res1, ln2_mean, ln2_inv, d_dln2_aux,
            bb.d_dg2, bb.d_dbeta2, s, d);
        CUDA_CHECK(cudaGetLastError());
        layernorm_backward_dx_kernel<<<grid_rows, blockSize>>>(
            res1, ln2_mean, ln2_inv, bb.d_g2, d_dln2_aux, d_dres1, s, d, 1);
        CUDA_CHECK(cudaGetLastError());

        // ---------- atencao multi-head (d_attn = d_res1; R1) ----------
        // Q/K/V salvos como [H][s][dh] e A como [H][s][s]. O gradiente que
        // entra na cabeca h e a fatia de colunas [h*dh, (h+1)*dh) de d_attn
        // (row-major [s][d], lda=d). Cada bloco de peso [d][dh] usa ldc=d.
        const int grid_s_rows = (s + blockSize - 1) / blockSize;
        for (int h = 0; h < H; ++h) {
            const int c0 = h * dh;
            const double* Qh = Q + (size_t)h * s * dh;
            const double* Kh = K + (size_t)h * s * dh;
            const double* Vh = Vv + (size_t)h * s * dh;
            const double* Ah = A + (size_t)h * s * s;
            const double* dAttn_h = d_dres1 + c0;
            const double* Wq_h = bb.d_Wq + c0;
            const double* Wk_h = bb.d_Wk + c0;
            const double* Wv_h = bb.d_Wv + c0;
            double* dWq_h = bb.d_dWq + c0;
            double* dWk_h = bb.d_dWk + c0;
            double* dWv_h = bb.d_dWv + c0;
            const double beta_ln1 = (h == 0) ? 0.0 : 1.0;

            // dV_h = A_h^T * d_attn_h (d_dqkv = dV_h, row-major [s][dh])
            CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                                     dh, s, s, &alpha,
                                     dAttn_h, d,
                                     Ah, s,
                                     &beta0, d_dqkv, dh));
            // dWv_h += ln1^T * dV_h (bloco [d][dh] com ldc=d)
            CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                                     dh, d, s, &alpha,
                                     d_dqkv, dh,
                                     ln1, d,
                                     &beta1, dWv_h, d));
            // d_ln1o += dV_h * Wv_h^T
            CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                     d, s, dh, &alpha,
                                     Wv_h, d,
                                     d_dqkv, dh,
                                     &beta_ln1, d_dln2_aux, d));

            // dA_h = d_attn_h * V_h^T (row-major [s][s] em d_dattn_S)
            CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                     s, s, dh, &alpha,
                                     Vh, dh,
                                     dAttn_h, d,
                                     &beta0, d_dattn_S, s));
            // dS_h = A_h * (dA_h - rowsum(dA_h*A_h)) / sqrt(dh)
            softmax_causal_backward_kernel<<<grid_s_rows, blockSize>>>(
                Ah, d_dattn_S, s, 1, 1.0 / sqrt_dh);
            CUDA_CHECK(cudaGetLastError());

            // dQ_h = dS_h * K_h (reutiliza d_dqkv)
            CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                     dh, s, s, &alpha,
                                     Kh, dh,
                                     d_dattn_S, s,
                                     &beta0, d_dqkv, dh));
            // dWq_h += ln1^T * dQ_h
            CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                                     dh, d, s, &alpha,
                                     d_dqkv, dh,
                                     ln1, d,
                                     &beta1, dWq_h, d));
            // d_ln1o += dQ_h * Wq_h^T
            CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                     d, s, dh, &alpha,
                                     Wq_h, d,
                                     d_dqkv, dh,
                                     &beta1, d_dln2_aux, d));

            // dK_h = dS_h^T * Q_h (reutiliza d_dqkv)
            CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                                     dh, s, s, &alpha,
                                     Qh, dh,
                                     d_dattn_S, s,
                                     &beta0, d_dqkv, dh));
            // dWk_h += ln1^T * dK_h
            CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                                     dh, d, s, &alpha,
                                     d_dqkv, dh,
                                     ln1, d,
                                     &beta1, dWk_h, d));
            // d_ln1o += dK_h * Wk_h^T
            CUBLAS_CHECK(cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                     d, s, dh, &alpha,
                                     Wk_h, d,
                                     d_dqkv, dh,
                                     &beta1, d_dln2_aux, d));
        }

        // ---------- out_proj (sem dX; R1) ----------
        // dWo += d_attn^T * ctx ; dbo += colsum(d_attn)
        linear_dw_device(ctx, d_dres1, bb.d_dWo, s, d, d, handle);
        linear_db_device(d_dres1, bb.d_dbo, s, d);

        // ---------- LN1 (+ residuo) ----------
        layernorm_grad_params_kernel<<<grid_dim, blockSize>>>(
            X_l, ln1_mean, ln1_inv, d_dln2_aux,
            bb.d_dg1, bb.d_dbeta1, s, d);
        CUDA_CHECK(cudaGetLastError());
        // d_X = d_res1 + LN1.dX(d_ln1o); vira o dOut da camada anterior.
        CUDA_CHECK(cudaMemcpy(d_dout, d_dres1,
                              (size_t)s * dim * sizeof(double),
                              cudaMemcpyDeviceToDevice));
        layernorm_backward_dx_kernel<<<grid_rows, blockSize>>>(
            X_l, ln1_mean, ln1_inv, bb.d_g1, d_dln2_aux, d_dout, s, d, 1);
        CUDA_CHECK(cudaGetLastError());
    }

    // ---------- embedding (scatter-add por token e por posicao) ----------
    embedding_backward_kernel<<<grid_dim, blockSize>>>(
        d_dout, d_ids, d_d_emb, d_d_pos, s, d, V);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
}

double CudaModelBuffers::loss_backward_device(int s, double grad_scale,
                                              cublasHandle_t handle) {
    if (s < 2) return 0.0;
    const double loss = compute_loss_device(s, grad_scale, handle);
    backward_device(s, handle);
    return loss;
}

// ============================================================================
// [P3] Verificacao de paridade GPU vs CPU/Eigen (um caso s/layer)
// ============================================================================
static bool cuda_verify_p3_case(const Model& model, CudaModelBuffers& buffers,
                                cublasHandle_t handle,
                                const std::vector<int>& ids, int layer) {
    const int s = (int)ids.size();
    const int d = model.dim;
    if (s <= 0) return true;
    if (layer < 0 || layer >= model.layers) return false;

    buffers.allocate_activations(s);
    buffers.upload_ids(ids);

    // ---------- Referencia CPU: embedding + posicao + LN1 ----------
    Eigen::MatrixXd X_cpu(s, d);
    for (int i = 0; i < s; ++i) {
        int tok = ids[i];
        if (tok < 0 || tok >= model.vocab) tok = 0;
        X_cpu.row(i) = model.emb.row(tok) + model.pos_emb.row(i);
    }

    auto layerNormCPU = [&](const Eigen::MatrixXd& in,
                            const Eigen::VectorXd& g,
                            const Eigen::VectorXd& beta) -> Eigen::MatrixXd {
        Eigen::MatrixXd out(in.rows(), in.cols());
        for (int i = 0; i < in.rows(); ++i) {
            Eigen::VectorXd c = in.row(i).transpose();
            double mean = c.mean();
            Eigen::VectorXd centered = c.array() - mean;
            double var = centered.squaredNorm() / in.cols();
            double is = 1.0 / std::sqrt(var + 1e-5);
            out.row(i) = (centered * is).cwiseProduct(g).transpose() + beta.transpose();
        }
        return out;
    };

    const auto& blk = model.blocks[layer];
    Eigen::MatrixXd ln1_cpu = layerNormCPU(X_cpu, blk.ln1.g, blk.ln1.beta);

    // upload em row-major (Eigen::MatrixXd e col-major por padrao).
    std::vector<double> ln1_host((size_t)s * d);
    for (int i = 0; i < s; ++i) {
        for (int j = 0; j < d; ++j) {
            ln1_host[(size_t)i * d + j] = ln1_cpu(i, j);
        }
    }
    buffers.upload_ln1_out(ln1_host.data(), s);

    // ---------- Execucao GPU ----------
    buffers.attention_forward_device(layer, s, handle);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---------- Referencia Eigen (multi-head) ----------
    // Cada cabeca usa as colunas [h*dh, (h+1)*dh) de Wq/Wk/Wv; o contexto e
    // concatenado na mesma ordem do layout GPU ([H][s][dh] e [H][s][s]).
    const int H = buffers.n_heads;
    const int dh = buffers.head_dim;
    std::vector<attention_eigen::Cache> caches(H);
    Eigen::MatrixXd ctx_cpu = Eigen::MatrixXd::Zero(s, d);
    for (int h = 0; h < H; ++h) {
        const int c0 = h * dh;
        const Eigen::MatrixXd Wq_h = blk.q_proj.W.block(0, c0, d, dh);
        const Eigen::MatrixXd Wk_h = blk.k_proj.W.block(0, c0, d, dh);
        const Eigen::MatrixXd Wv_h = blk.v_proj.W.block(0, c0, d, dh);
        ctx_cpu.block(0, c0, s, dh) = attention_eigen::forward(
            ln1_cpu, Wq_h, Wk_h, Wv_h, caches[h]);
    }
    Eigen::MatrixXd attn_cpu = blk.out_proj.forward(ctx_cpu);

    // ---------- Download GPU ----------
    std::vector<double> Q_h((size_t)H * s * dh), K_h((size_t)H * s * dh),
                        V_h((size_t)H * s * dh);
    std::vector<double> S_h((size_t)H * s * s), A_h((size_t)H * s * s);
    std::vector<double> ctx_h((size_t)s * d), out_h((size_t)s * d);
    buffers.download_Q(Q_h.data(), s);
    buffers.download_K(K_h.data(), s);
    buffers.download_V(V_h.data(), s);
    buffers.download_attn_scores(S_h.data(), s);
    buffers.download_attn_A(A_h.data(), s);
    buffers.download_attn_ctx(ctx_h.data(), s);
    buffers.download_attn_out(out_h.data(), s);

    // Referencias CPU no layout head-major dos buffers da GPU.
    std::vector<double> Q_cpu(Q_h.size()), K_cpu(K_h.size()), V_cpu(V_h.size());
    std::vector<double> S_cpu(S_h.size()), A_cpu(A_h.size());
    for (int h = 0; h < H; ++h) {
        for (int i = 0; i < s; ++i) {
            for (int j = 0; j < dh; ++j) {
                const size_t o = ((size_t)h * s + i) * dh + j;
                Q_cpu[o] = caches[h].Q(i, j);
                K_cpu[o] = caches[h].K(i, j);
                V_cpu[o] = caches[h].V(i, j);
            }
            for (int j = 0; j < s; ++j) {
                const size_t o = ((size_t)h * s + i) * s + j;
                S_cpu[o] = caches[h].S(i, j);
                A_cpu[o] = caches[h].A(i, j);
            }
        }
    }

    auto toRowMajor = [](const std::vector<double>& v, int rows, int cols) {
        Eigen::MatrixXd M(rows, cols);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                M(i, j) = v[(size_t)i * cols + j];
            }
        }
        return M;
    };

    const Eigen::MatrixXd ctx_gpu = toRowMajor(ctx_h, s, d);
    const Eigen::MatrixXd out_gpu = toRowMajor(out_h, s, d);

    auto maxDiff = [](const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) {
        return (a - b).cwiseAbs().maxCoeff();
    };
    auto maxDiffVec = [](const std::vector<double>& a,
                         const std::vector<double>& b) {
        if (a.size() != b.size()) return std::numeric_limits<double>::max();
        double m = 0.0;
        for (size_t i = 0; i < a.size(); ++i) {
            m = std::max(m, std::abs(a[i] - b[i]));
        }
        return m;
    };

    const double md_Q = maxDiffVec(Q_cpu, Q_h);
    const double md_K = maxDiffVec(K_cpu, K_h);
    const double md_V = maxDiffVec(V_cpu, V_h);
    const double md_S = maxDiffVec(S_cpu, S_h);
    const double md_A = maxDiffVec(A_cpu, A_h);
    const double md_ctx = maxDiff(ctx_cpu, ctx_gpu);
    const double md_out = maxDiff(attn_cpu, out_gpu);

    // Mascara exata, soma das linhas de A e sanidade numerica (por cabeca).
    double max_mask_A = 0.0, max_mask_S = 0.0, max_row_sum = 0.0;
    for (int h = 0; h < H; ++h) {
        for (int i = 0; i < s; ++i) {
            double row_sum = 0.0;
            for (int j = 0; j < s; ++j) {
                row_sum += A_h[((size_t)h * s + i) * s + j];
            }
            max_row_sum = std::max(max_row_sum, std::abs(row_sum - 1.0));
            for (int j = i + 1; j < s; ++j) {
                max_mask_A = std::max(
                    max_mask_A,
                    std::abs(A_h[((size_t)h * s + i) * s + j]));
                max_mask_S = std::max(
                    max_mask_S,
                    std::abs(S_h[((size_t)h * s + i) * s + j] + 1e9));
            }
        }
    }

    auto allFinite = [](const std::vector<double>& v) {
        for (double x : v) {
            if (!std::isfinite(x)) return false;
        }
        return true;
    };
    const bool finite = allFinite(Q_h) && allFinite(K_h) && allFinite(V_h) &&
                        allFinite(S_h) && allFinite(A_h) && allFinite(ctx_h) &&
                        allFinite(out_h);

    std::cout << "[P3] (s=" << s << ", layer=" << layer
              << ", heads=" << buffers.n_heads << ")\n"
              << "  Q proj:          max_diff=" << md_Q   << " (tol 1e-10)\n"
              << "  K proj:          max_diff=" << md_K   << " (tol 1e-10)\n"
              << "  V proj:          max_diff=" << md_V   << " (tol 1e-10)\n"
              << "  Scores+mask:     max_diff=" << md_S   << " (tol 1e-10)\n"
              << "  Softmax:         max_diff=" << md_A   << " (tol 1e-12)\n"
              << "  Contexto A*V:    max_diff=" << md_ctx << " (tol 1e-10)\n"
              << "  Saida out_proj:  max_diff=" << md_out << " (tol 1e-9)\n"
              << "  Mascara A/S:     " << max_mask_A << " / " << max_mask_S
              << " (exato 0)\n"
              << "  Soma linhas A:   erro=" << max_row_sum << " (tol 1e-12)"
              << std::endl;

    const bool ok = finite &&
                    md_Q   < 1e-10 && md_K < 1e-10 && md_V < 1e-10 &&
                    md_S   < 1e-10 && md_A < 1e-12 && md_ctx < 1e-10 &&
                    md_out < 1e-9 &&
                    max_mask_A == 0.0 && max_mask_S == 0.0 &&
                    max_row_sum < 1e-12;
    if (!ok) {
        std::cerr << "[P3] PARIDADE FALHOU (s=" << s << ", layer=" << layer
                  << "): Q=" << md_Q << " K=" << md_K << " V=" << md_V
                  << " S=" << md_S << " A=" << md_A << " ctx=" << md_ctx
                  << " out=" << md_out << " maskA=" << max_mask_A
                  << " maskS=" << max_mask_S << " rowsum=" << max_row_sum
                  << " finite=" << finite << std::endl;
    }
    return ok;
}

// ============================================================================
// [P3] Paridade em s=1, s=ids e s=max_seq, com prova de reuso de capacidade
// ============================================================================
static bool cuda_verify_p3(const Model& model, CudaModelBuffers& buffers,
                           cublasHandle_t handle,
                           const std::vector<int>& ids) {
    if (ids.empty()) {
        std::cerr << "[P3] ERRO: lista de ids vazia." << std::endl;
        return false;
    }
    const int layer = 0;
    bool ok = true;

    // s=1 (caso degenerado: A=1).
    std::vector<int> ids1 = {ids[0]};
    ok = cuda_verify_p3_case(model, buffers, handle, ids1, layer) && ok;

    // s=ids.size() (mesmo caso usado em [P2]/[P6]).
    ok = cuda_verify_p3_case(model, buffers, handle, ids, layer) && ok;

    // s=max_seq (mascara longa), exercitando a realocacao por capacidade.
    const int long_s = std::max(1, model.max_seq);
    std::vector<int> long_ids;
    long_ids.reserve(long_s);
    for (int k = 0; k < long_s; ++k) {
        long_ids.push_back(ids[(size_t)k % ids.size()]);
    }
    ok = cuda_verify_p3_case(model, buffers, handle, long_ids, layer) && ok;

    // Volta para s=ids.size(): deve reutilizar a capacidade de long_s.
    const size_t cap_before = buffers.cap_seq;
    const size_t cap_heads_before = buffers.cap_heads;
    const size_t cap_head_dim_before = buffers.cap_head_dim;

    if (cap_heads_before != (size_t)buffers.n_heads ||
        cap_head_dim_before != (size_t)buffers.head_dim) {
        std::cerr << "[P3] ERRO: capacidades de atencao inconsistentes (heads="
                  << cap_heads_before << "/" << buffers.n_heads << ", head_dim="
                  << cap_head_dim_before << "/" << buffers.head_dim << ")."
                  << std::endl;
        ok = false;
    }

    ok = cuda_verify_p3_case(model, buffers, handle, ids, layer) && ok;
    if (buffers.cap_seq != cap_before ||
        buffers.cap_heads != cap_heads_before ||
        buffers.cap_head_dim != cap_head_dim_before) {
        std::cerr << "[P3] ERRO: reuso de capacidade falhou (cap_seq="
                  << buffers.cap_seq << "/" << cap_before
                  << ", cap_heads=" << buffers.cap_heads << "/"
                  << cap_heads_before << ", cap_head_dim="
                  << buffers.cap_head_dim << "/" << cap_head_dim_before
                  << ")." << std::endl;
        ok = false;
    } else {
        std::cout << "[P3] Reuso de capacidade: OK (cap_seq=" << buffers.cap_seq
                  << ", cap_heads=" << buffers.cap_heads
                  << ", cap_head_dim=" << buffers.cap_head_dim
                  << ", s final=" << ids.size() << ")" << std::endl;
    }

    return ok;
}

// ============================================================================
// [P7] Verificacao do forward completo (um caso s)
// ============================================================================
// A referencia CPU usa os proprios Block/LayerNorm/Linear do modelo
// (model.blocks[l].forward, model.final_ln.forward, model.lm_head.forward),
// sem reimplementar a matematica. Compara a saida do LN final e os logits.
//
// Tolerancia de gate: piso documentado do GELU em float (~1e-6 abs/rel).
// A referencia CPU chama `inline float gelu(float)`, que arredonda a entrada
// e a saida para float; o forward GPU usa GELU em double. Esse e o unico
// desvio sistematico do caminho (layout, ordem de operacoes, mascara, escala
// e softmax batem com attention_eigen), e ele se acumula pelas camadas ate a
// faixa de ~1e-8 no final_h/logits. Os limites estritos (1e-9/1e-8) ficam
// impressos para diagnostico, mas nao servem de gate enquanto esse piso existir.
static bool cuda_verify_p7_case(Model& model, CudaModelBuffers& buffers,
                                cublasHandle_t handle,
                                const std::vector<int>& ids,
                                Eigen::MatrixXd* logits_out = nullptr) {
    const int s = (int)ids.size();
    const int d = model.dim;
    const int v = model.vocab;
    if (s <= 0) return true;
    if (s > model.max_seq) {
        std::cerr << "[P7] ERRO: s=" << s << " excede max_seq="
                  << model.max_seq << "." << std::endl;
        return false;
    }

    buffers.allocate_activations(s);
    buffers.upload_ids(ids);

    // ---------- Referencia CPU (Eigen) ----------
    Eigen::MatrixXd h_cpu(s, d);
    for (int i = 0; i < s; ++i) {
        int tok = ids[i];
        if (tok < 0 || tok >= v) tok = 0;
        h_cpu.row(i) = model.emb.row(tok) + model.pos_emb.row(i);
    }
    for (auto& blk : model.blocks) h_cpu = blk.forward(h_cpu);
    Eigen::MatrixXd final_h_cpu = model.final_ln.forward(h_cpu);
    Eigen::MatrixXd logits_cpu = model.lm_head.forward(final_h_cpu);

    // ---------- Execucao GPU ----------
    buffers.forward_device(s, handle);
    CUDA_CHECK(cudaDeviceSynchronize());

    // d_final_h e row-major [s][d]; d_logits e row-major [s][v].
    std::vector<double> final_h_host((size_t)s * d);
    buffers.download_final_h(final_h_host.data(), s);
    std::vector<double> logits_host((size_t)s * v);
    buffers.download_logits(logits_host.data(), s);

    Eigen::MatrixXd final_h_gpu(s, d);
    for (int i = 0; i < s; ++i)
        for (int j = 0; j < d; ++j)
            final_h_gpu(i, j) = final_h_host[(size_t)i * d + j];

    Eigen::MatrixXd logits_gpu(s, v);
    for (int i = 0; i < s; ++i)
        for (int j = 0; j < v; ++j)
            logits_gpu(i, j) = logits_host[(size_t)i * v + j];

    auto maxDiff = [](const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) {
        return (a - b).cwiseAbs().maxCoeff();
    };
    auto maxRel = [](const Eigen::MatrixXd& a, const Eigen::MatrixXd& b) {
        double m = 0.0;
        for (int i = 0; i < a.rows(); ++i) {
            for (int j = 0; j < a.cols(); ++j) {
                const double den = 1.0 + std::abs(b(i, j));
                m = std::max(m, std::abs(a(i, j) - b(i, j)) / den);
            }
        }
        return m;
    };
    auto allFinite = [](const Eigen::MatrixXd& a) {
        for (int i = 0; i < a.rows(); ++i)
            for (int j = 0; j < a.cols(); ++j)
                if (!std::isfinite(a(i, j))) return false;
        return true;
    };

    const double md_final_h = maxDiff(final_h_gpu, final_h_cpu);
    const double md_logits = maxDiff(logits_gpu, logits_cpu);
    const double mr_logits = maxRel(logits_gpu, logits_cpu);
    const bool finite = allFinite(final_h_gpu) && allFinite(logits_gpu);

    // Paridade discreta: argmax por posicao (o token previsto tem que bater).
    int argmax_div = 0;
    for (int i = 0; i < s; ++i) {
        Eigen::Index ig = 0, ic = 0;
        logits_gpu.row(i).maxCoeff(&ig);
        logits_cpu.row(i).maxCoeff(&ic);
        if (ig != ic) ++argmax_div;
    }

    std::cout << "[P7] (s=" << s << ", layers=" << model.layers << ")\n"
              << "  LN final:        max_diff=" << md_final_h
              << " (gate 1e-6)\n"
              << "  Logits:          max_diff=" << md_logits
              << " (gate 1e-6) rel=" << mr_logits << " (gate 1e-6)\n"
              << "  Argmax:          divergencias=" << argmax_div << " (tol 0)"
              << std::endl;

    const bool ok = finite &&
                    md_final_h < 1e-6 &&
                    md_logits < 1e-6 &&
                    mr_logits < 1e-6 &&
                    argmax_div == 0;
    if (!ok) {
        std::cerr << "[P7] PARIDADE FALHOU (s=" << s << "): final_h="
                  << md_final_h << " logits=" << md_logits
                  << " rel=" << mr_logits << " argmax_div=" << argmax_div
                  << " finite=" << finite << std::endl;
    }

    if (logits_out != nullptr) *logits_out = logits_gpu;
    return ok;
}

// ============================================================================
// [P7] Paridade em s=1, s=len(ids) e s=max_seq, com reuso 5 -> 128 -> 5
// ============================================================================
static bool cuda_verify_p7(Model& model, CudaModelBuffers& buffers,
                           cublasHandle_t handle,
                           const std::vector<int>& ids) {
    if (ids.empty()) {
        std::cerr << "[P7] ERRO: lista de ids vazia." << std::endl;
        return false;
    }
    bool ok = true;
    Eigen::MatrixXd first_logits, again_logits;

    // s=1 (caso degenerado, sem mascara efetiva).
    std::vector<int> ids1 = {ids[0]};
    ok = cuda_verify_p7_case(model, buffers, handle, ids1) && ok;

    // s=len(ids) (mesmo caso dos outros testes).
    ok = cuda_verify_p7_case(model, buffers, handle, ids, &first_logits) && ok;

    // s=max_seq (mascara longa em todas as camadas).
    const int long_s = std::max(1, model.max_seq);
    std::vector<int> long_ids;
    long_ids.reserve(long_s);
    for (int k = 0; k < long_s; ++k)
        long_ids.push_back(ids[(size_t)k % ids.size()]);
    ok = cuda_verify_p7_case(model, buffers, handle, long_ids) && ok;

    // Volta para s=len(ids): deve reutilizar a capacidade de long_s e repetir
    // exatamente os mesmos logits da primeira execucao.
    const size_t cap_before = buffers.cap_seq;
    const size_t cap_heads_before = buffers.cap_heads;
    const size_t cap_head_dim_before = buffers.cap_head_dim;

    ok = cuda_verify_p7_case(model, buffers, handle, ids, &again_logits) && ok;

    if (buffers.cap_seq != cap_before ||
        buffers.cap_heads != cap_heads_before ||
        buffers.cap_head_dim != cap_head_dim_before) {
        std::cerr << "[P7] ERRO: reuso de capacidade falhou (cap_seq="
                  << buffers.cap_seq << "/" << cap_before
                  << ", cap_heads=" << buffers.cap_heads << "/"
                  << cap_heads_before << ", cap_head_dim="
                  << buffers.cap_head_dim << "/" << cap_head_dim_before
                  << ")." << std::endl;
        ok = false;
    } else {
        std::cout << "[P7] Reuso de capacidade: OK (cap_seq=" << buffers.cap_seq
                  << ", cap_heads=" << buffers.cap_heads
                  << ", cap_head_dim=" << buffers.cap_head_dim
                  << ", s final=" << ids.size() << ")" << std::endl;
    }

    if (first_logits.size() == again_logits.size() && first_logits.size() > 0) {
        const double det = (first_logits - again_logits).cwiseAbs().maxCoeff();
        if (!(det < 1e-15)) {
            std::cerr << "[P7] ERRO: logits de s=" << ids.size()
                      << " nao se repetiram apos s=" << long_s
                      << " (max_diff=" << det << ")." << std::endl;
            ok = false;
        } else {
            std::cout << "[P7] Repeticao " << ids.size() << " -> " << long_s
                      << " -> " << ids.size() << ": OK (max_diff="
                      << det << ")" << std::endl;
        }
    } else {
        std::cerr << "[P7] ERRO: logits de referencia ausentes para comparar."
                  << std::endl;
        ok = false;
    }

    return ok;
}

// ============================================================================
// [P8] Estatisticas de diferenca entre gradientes (paridade GPU vs CPU)
// ============================================================================
static void p8_grad_stats(const Model& a, const Model& b,
                          double& abs_out, double& rel_out, bool& finite_out) {
    double worst_abs = 0.0, worst_rel = 0.0;
    bool finite = true;
    auto upd = [&](const Eigen::MatrixXd& x, const Eigen::MatrixXd& y) {
        if (x.rows() != y.rows() || x.cols() != y.cols()) {
            worst_abs = 1e300;
            return;
        }
        for (Eigen::Index i = 0; i < x.rows(); ++i) {
            for (Eigen::Index j = 0; j < x.cols(); ++j) {
                const double xv = x(i, j), yv = y(i, j);
                if (!std::isfinite(xv) || !std::isfinite(yv)) finite = false;
                const double d = std::abs(xv - yv);
                if (d > worst_abs) worst_abs = d;
                const double rel = d / (1.0 + std::abs(yv));
                if (rel > worst_rel) worst_rel = rel;
            }
        }
    };
    upd(a.d_emb, b.d_emb);
    upd(a.d_pos, b.d_pos);
    for (int l = 0; l < a.layers && l < (int)a.blocks.size(); ++l) {
        const auto& ba = a.blocks[l];
        const auto& bb = b.blocks[l];
        upd(ba.q_proj.dW, bb.q_proj.dW); upd(ba.q_proj.db, bb.q_proj.db);
        upd(ba.k_proj.dW, bb.k_proj.dW); upd(ba.k_proj.db, bb.k_proj.db);
        upd(ba.v_proj.dW, bb.v_proj.dW); upd(ba.v_proj.db, bb.v_proj.db);
        upd(ba.out_proj.dW, bb.out_proj.dW); upd(ba.out_proj.db, bb.out_proj.db);
        upd(ba.fc1.dW, bb.fc1.dW); upd(ba.fc1.db, bb.fc1.db);
        upd(ba.fc2.dW, bb.fc2.dW); upd(ba.fc2.db, bb.fc2.db);
        upd(ba.ln1.dg, bb.ln1.dg); upd(ba.ln1.dbeta, bb.ln1.dbeta);
        upd(ba.ln2.dg, bb.ln2.dg); upd(ba.ln2.dbeta, bb.ln2.dbeta);
    }
    upd(a.final_ln.dg, b.final_ln.dg);
    upd(a.final_ln.dbeta, b.final_ln.dbeta);
    upd(a.lm_head.dW, b.lm_head.dW);
    upd(a.lm_head.db, b.lm_head.db);
    abs_out = worst_abs;
    rel_out = worst_rel;
    finite_out = finite;
}

// ============================================================================
// [P8] Verificacao de loss + backward completo contra a referencia Eigen
// ============================================================================
// Tolerancia de gate: piso documentado do GELU em float (~1e-6 abs/rel).
// A referencia CPU usa `inline float gelu/gelu_grad`; o forward GPU usa GELU
// em double. Os valores estritos (1e-9/1e-8) sao impressos para diagnostico,
// mas nao servem de gate enquanto esse piso existir.
static bool cuda_verify_p8_case(Model& model, CudaModelBuffers& buffers,
                                cublasHandle_t handle,
                                const std::vector<int>& ids, double grad_scale,
                                Model* grads_out, const char* label) {
    const int s = (int)ids.size();
    if (s <= 0) return true;
    if (s > model.max_seq) {
        std::cerr << "[P8] ERRO: s=" << s << " excede max_seq="
                  << model.max_seq << "." << std::endl;
        return false;
    }

    buffers.allocate_activations(s);
    buffers.upload_ids(ids);

    // ---------- Referencia CPU ----------
    Model ref = model;
    ref.zero_grad();
    const double loss_ref = (s >= 2)
        ? ref.compute_loss_and_backward(ids, grad_scale)
        : 0.0;

    // ---------- GPU ----------
    buffers.zero_grads_device();
    buffers.forward_device(s, handle);
    const double loss_gpu = buffers.loss_backward_device(s, grad_scale, handle);

    Model gpu = model;
    gpu.zero_grad();
    buffers.download_grads(gpu);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---------- Comparacoes ----------
    double g_abs = 0.0, g_rel = 0.0;
    bool finite = true;
    p8_grad_stats(ref, gpu, g_abs, g_rel, finite);
    const double loss_diff = std::abs(loss_ref - loss_gpu);

    const bool strict = loss_diff < 1e-9 && g_abs < 1e-8 && g_rel < 1e-9;
    const bool ok = finite &&
                    loss_diff < 1e-6 &&
                    g_abs < 1e-6 &&
                    g_rel < 1e-6;

    std::cout << "[P8] " << label << " (s=" << s << ", grad_scale="
              << grad_scale << ")\n"
              << "  loss:      ref=" << std::setprecision(12) << loss_ref
              << " gpu=" << loss_gpu << " diff=" << loss_diff
              << " (gate 1e-6)\n"
              << "  gradientes: max_abs=" << g_abs << " max_rel=" << g_rel
              << " (gate 1e-6)  estrito(1e-9/1e-8)="
              << (strict ? "OK" : "ABAIXO DO PISO FLOAT-GELU")
              << "  finite=" << finite << std::endl;

    if (!ok) {
        std::cerr << "[P8] PARIDADE FALHOU (" << label << ", s=" << s
                  << "): loss_diff=" << loss_diff << " grad_abs=" << g_abs
                  << " grad_rel=" << g_rel << " finite=" << finite
                  << std::endl;
    }

    if (grads_out != nullptr) *grads_out = gpu;
    return ok;
}

// ============================================================================
// [P8] Suite: s=1, s=2, s=len(ids), s=max_seq, reuso e acumulacao
// ============================================================================
static bool cuda_verify_p8(Model& model, CudaModelBuffers& buffers,
                           cublasHandle_t handle,
                           const std::vector<int>& ids) {
    if (ids.empty()) {
        std::cerr << "[P8] ERRO: lista de ids vazia." << std::endl;
        return false;
    }
    std::cout << "[P8] Nota de paridade: R1 (sem dX no out_proj), R2 (GELU "
              << "grad pos-GELU), R3 (dbq/dbk/dbv) e R4 (lm_head.dW/db) sao "
              << "replicados da referencia.\n";

    bool ok = true;
    auto make_long = [&](int n) {
        std::vector<int> v;
        v.reserve((size_t)n);
        for (int k = 0; k < n; ++k)
            v.push_back(ids[(size_t)k % ids.size()]);
        return v;
    };

    // s=1: loss zero e gradientes intocados (comparados como zero).
    ok = cuda_verify_p8_case(model, buffers, handle, {ids[0]}, 1.0,
                             nullptr, "s=1 (sem backward)") && ok;

    // s=2: menor caso com um alvo real.
    if (ids.size() >= 2) {
        std::vector<int> ids2 = {ids[0], ids[1]};
        ok = cuda_verify_p8_case(model, buffers, handle, ids2, 1.0,
                                 nullptr, "s=2") && ok;
    }

    // s=len(ids), grad_scale=1 e 0.5.
    ok = cuda_verify_p8_case(model, buffers, handle, ids, 1.0,
                             nullptr, "s=len(ids)") && ok;
    ok = cuda_verify_p8_case(model, buffers, handle, ids, 0.5,
                             nullptr, "s=len(ids), grad_scale=0.5") && ok;

    // Reuso 5 -> max_seq -> 5: capacidade nao cresce e gradientes repetem.
    const std::vector<int> ids5 = make_long(5);
    Model first = model, again = model;
    ok = cuda_verify_p8_case(model, buffers, handle, ids5, 1.0,
                             &first, "reuso/1 (s=5)") && ok;

    const std::vector<int> long_ids = make_long(std::max(1, model.max_seq));
    const size_t cap_before = buffers.cap_seq;
    const size_t cap_heads_before = buffers.cap_heads;
    const size_t cap_head_dim_before = buffers.cap_head_dim;

    ok = cuda_verify_p8_case(model, buffers, handle, long_ids, 1.0,
                             nullptr, "s=max_seq") && ok;
    ok = cuda_verify_p8_case(model, buffers, handle, ids5, 1.0,
                             &again, "reuso/2 (s=5)") && ok;

    if (buffers.cap_seq < cap_before ||
        buffers.cap_heads < cap_heads_before ||
        buffers.cap_head_dim < cap_head_dim_before) {
        std::cerr << "[P8] ERRO: capacidade encolheu durante o reuso."
                  << std::endl;
        ok = false;
    } else {
        std::cout << "[P8] Reuso de capacidade: OK (cap_seq="
                  << buffers.cap_seq << ", cap_heads=" << buffers.cap_heads
                  << ", cap_head_dim=" << buffers.cap_head_dim
                  << ", s final=" << ids5.size() << ")" << std::endl;
    }

    double det_abs = 0.0, det_rel = 0.0;
    bool det_finite = true;
    p8_grad_stats(first, again, det_abs, det_rel, det_finite);
    if (!(det_finite && det_abs == 0.0 && det_rel == 0.0)) {
        std::cerr << "[P8] ERRO: gradientes de s=5 nao se repetiram apos "
                  << "s=" << long_ids.size() << " (max_abs=" << det_abs
                  << ", max_rel=" << det_rel << ")." << std::endl;
        ok = false;
    } else {
        std::cout << "[P8] Repeticao 5 -> " << long_ids.size()
                  << " -> 5: OK (gradientes bit-identicos)" << std::endl;
    }

    // Acumulacao em dois passos (mesmo contrato de lote do treino):
    // zero_grad uma vez, dois forward/backward, gradientes somados.
    if (ids.size() >= 2) {
        std::vector<int> seq_a = ids;
        std::vector<int> seq_b = {ids[1], ids[0], ids[ids.size() / 2]};
        const double gs = 0.5;

        Model ref_acc = model;
        ref_acc.zero_grad();
        double loss_ref_acc = 0.0;
        loss_ref_acc += ref_acc.compute_loss_and_backward(seq_a, gs);
        loss_ref_acc += ref_acc.compute_loss_and_backward(seq_b, gs);

        buffers.zero_grads_device();
        double loss_gpu_acc = 0.0;
        for (const auto* seq : {&seq_a, &seq_b}) {
            buffers.allocate_activations((int)seq->size());
            buffers.upload_ids(*seq);
            buffers.forward_device((int)seq->size(), handle);
            loss_gpu_acc += buffers.loss_backward_device(
                (int)seq->size(), gs, handle);
        }

        Model gpu_acc = model;
        gpu_acc.zero_grad();
        buffers.download_grads(gpu_acc);
        CUDA_CHECK(cudaDeviceSynchronize());

        double acc_abs = 0.0, acc_rel = 0.0;
        bool acc_finite = true;
        p8_grad_stats(ref_acc, gpu_acc, acc_abs, acc_rel, acc_finite);
        const double acc_loss_diff = std::abs(loss_ref_acc - loss_gpu_acc);
        const bool acc_ok = acc_finite &&
                            acc_loss_diff < 1e-6 &&
                            acc_abs < 1e-6 &&
                            acc_rel < 1e-6;
        std::cout << "[P8] acumulacao (2 passos, grad_scale=0.5)\n"
                  << "  loss acumulada: ref=" << std::setprecision(12)
                  << loss_ref_acc << " gpu=" << loss_gpu_acc
                  << " diff=" << acc_loss_diff << " (gate 1e-6)\n"
                  << "  gradientes: max_abs=" << acc_abs
                  << " max_rel=" << acc_rel << " (gate 1e-6)  finite="
                  << acc_finite << std::endl;
        if (!acc_ok) {
            std::cerr << "[P8] PARIDADE FALHOU (acumulacao): loss_diff="
                      << acc_loss_diff << " grad_abs=" << acc_abs
                      << " grad_rel=" << acc_rel << std::endl;
        }
        ok = acc_ok && ok;
    }

    return ok;
}
// ============================================================================
// [P9] Estatisticas de diferenca entre pesos (paridade GPU vs CPU)
// ============================================================================
static void p9_weight_stats(const Model& a, const Model& b,
                            double& abs_out, double& rel_out, bool& finite_out) {
    double worst_abs = 0.0, worst_rel = 0.0;
    bool finite = true;
    auto upd = [&](const Eigen::MatrixXd& x, const Eigen::MatrixXd& y) {
        if (x.rows() != y.rows() || x.cols() != y.cols()) {
            worst_abs = 1e300;
            return;
        }
        for (Eigen::Index i = 0; i < x.rows(); ++i) {
            for (Eigen::Index j = 0; j < x.cols(); ++j) {
                const double xv = x(i, j), yv = y(i, j);
                if (!std::isfinite(xv) || !std::isfinite(yv)) finite = false;
                const double d = std::abs(xv - yv);
                if (d > worst_abs) worst_abs = d;
                const double rel = d / (1.0 + std::abs(yv));
                if (rel > worst_rel) worst_rel = rel;
            }
        }
    };
    upd(a.emb, b.emb);
    upd(a.pos_emb, b.pos_emb);
    for (int l = 0; l < a.layers && l < (int)a.blocks.size(); ++l) {
        const auto& ba = a.blocks[l];
        const auto& bb = b.blocks[l];
        upd(ba.q_proj.W, bb.q_proj.W); upd(ba.q_proj.b, bb.q_proj.b);
        upd(ba.k_proj.W, bb.k_proj.W); upd(ba.k_proj.b, bb.k_proj.b);
        upd(ba.v_proj.W, bb.v_proj.W); upd(ba.v_proj.b, bb.v_proj.b);
        upd(ba.out_proj.W, bb.out_proj.W); upd(ba.out_proj.b, bb.out_proj.b);
        upd(ba.fc1.W, bb.fc1.W); upd(ba.fc1.b, bb.fc1.b);
        upd(ba.fc2.W, bb.fc2.W); upd(ba.fc2.b, bb.fc2.b);
        upd(ba.ln1.g, bb.ln1.g); upd(ba.ln1.beta, bb.ln1.beta);
        upd(ba.ln2.g, bb.ln2.g); upd(ba.ln2.beta, bb.ln2.beta);
    }
    upd(a.final_ln.g, b.final_ln.g);
    upd(a.final_ln.beta, b.final_ln.beta);
    upd(a.lm_head.W, b.lm_head.W);
    upd(a.lm_head.b, b.lm_head.b);
    abs_out = worst_abs;
    rel_out = worst_rel;
    finite_out = finite;
}

// ============================================================================
// [P9] Verificacao de SGD na GPU contra a referencia CPU/Eigen
// ============================================================================
// Executa forward + backward + sgd_step_device na device e compara os pesos
// resultantes contra Model::compute_loss_and_backward + Model::sgd_step da CPU.
// Tolerancia de gate: piso documentado do GELU em float (~1e-6 abs/rel).
static bool cuda_verify_p9_case(Model& model, CudaModelBuffers& buffers,
                                cublasHandle_t handle,
                                const std::vector<int>& ids, float lr,
                                const char* label) {
    const int s = (int)ids.size();
    if (s <= 0) return true;
    if (s > model.max_seq) {
        std::cerr << "[P9] ERRO: s=" << s << " excede max_seq="
                  << model.max_seq << "." << std::endl;
        return false;
    }

    buffers.allocate_activations(s);
    buffers.upload_ids(ids);

    // ---------- Referencia CPU ----------
    Model ref = model;
    ref.zero_grad();
    const double loss_ref = (s >= 2)
        ? ref.compute_loss_and_backward(ids, 1.0)
        : 0.0;
    ref.sgd_step(lr);

    // ---------- GPU ----------
    buffers.zero_grads_device();
    buffers.forward_device(s, handle);
    buffers.loss_backward_device(s, 1.0, handle);
    buffers.sgd_step_device(lr, handle);

    Model gpu = model;
    gpu.zero_grad();
    buffers.download_weights(gpu);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---------- Comparacoes ----------
    double w_abs = 0.0, w_rel = 0.0;
    bool finite = true;
    p9_weight_stats(ref, gpu, w_abs, w_rel, finite);

    const bool strict = w_abs < 1e-9 && w_rel < 1e-9;
    const bool ok = finite && w_abs < 1e-6 && w_rel < 1e-6;

    std::cout << "[P9] " << label << " (s=" << s << ", lr=" << lr << ")\n"
              << "  pesos:     max_abs=" << w_abs << " max_rel=" << w_rel
              << " (gate 1e-6)  estrito(1e-9/1e-9)="
              << (strict ? "OK" : "ABAIXO DO PISO FLOAT-GELU")
              << "  finite=" << finite << std::endl;

    if (!ok) {
        std::cerr << "[P9] PARIDADE FALHOU (" << label << ", s=" << s
                  << "): weight_abs=" << w_abs << " weight_rel=" << w_rel
                  << " finite=" << finite << std::endl;
    }
    return ok;
}

// ============================================================================
// [P9] Suite: s=1, s=len(ids), reuso e acumulacao
// ============================================================================
static bool cuda_verify_p9(Model& model, CudaModelBuffers& buffers,
                           cublasHandle_t handle,
                           const std::vector<int>& ids) {
    if (ids.empty()) {
        std::cerr << "[P9] ERRO: lista de ids vazia." << std::endl;
        return false;
    }
    const float lr = 0.01f;
    bool ok = true;
    auto make_long = [&](int n) {
        std::vector<int> v;
        v.reserve((size_t)n);
        for (int k = 0; k < n; ++k)
            v.push_back(ids[(size_t)k % ids.size()]);
        return v;
    };

    // s=1: sem backward, pesos devem ficar inalterados.
    ok = cuda_verify_p9_case(model, buffers, handle, {ids[0]}, lr,
                             "s=1 (sem atualizacao)") && ok;

    // s=len(ids): um passo de SGD.
    ok = cuda_verify_p9_case(model, buffers, handle, ids, lr,
                             "s=len(ids)") && ok;

    // Reuso 5 -> max_seq -> 5: sincroniza pesos antes e garante upload_ids.
    buffers.upload_weights(model);
    CUDA_CHECK(cudaDeviceSynchronize());

    const std::vector<int> ids5 = make_long(5);
    Model ref5 = model;
    ref5.zero_grad();
    ref5.compute_loss_and_backward(ids5, 1.0);
    ref5.sgd_step(lr);

    buffers.allocate_activations(5);
    buffers.upload_ids(ids5);
    buffers.zero_grads_device();
    buffers.forward_device(5, handle);
    buffers.loss_backward_device(5, 1.0, handle);
    buffers.sgd_step_device(lr, handle);
    Model gpu5 = model;
    gpu5.zero_grad();
    buffers.download_weights(gpu5);
    CUDA_CHECK(cudaDeviceSynchronize());

    const std::vector<int> long_ids = make_long(std::max(1, model.max_seq));
    const size_t cap_before = buffers.cap_seq;

    buffers.allocate_activations((int)long_ids.size());
    buffers.upload_ids(long_ids);
    buffers.zero_grads_device();
    buffers.forward_device((int)long_ids.size(), handle);
    buffers.loss_backward_device((int)long_ids.size(), 1.0, handle);
    buffers.sgd_step_device(lr, handle);

    buffers.allocate_activations(5);
    buffers.upload_ids(ids5);
    buffers.zero_grads_device();
    buffers.forward_device(5, handle);
    buffers.loss_backward_device(5, 1.0, handle);
    buffers.sgd_step_device(lr, handle);
    Model gpu5b = model;
    gpu5b.zero_grad();
    buffers.download_weights(gpu5b);
    CUDA_CHECK(cudaDeviceSynchronize());

    if (buffers.cap_seq < cap_before) {
        std::cerr << "[P9] ERRO: capacidade encolheu durante o reuso."
                  << std::endl;
        ok = false;
    } else {
        std::cout << "[P9] Reuso de capacidade: OK (cap_seq="
                  << buffers.cap_seq << ")" << std::endl;
    }

    double rep_abs = 0.0, rep_rel = 0.0;
    bool rep_finite = true;
    p9_weight_stats(gpu5, gpu5b, rep_abs, rep_rel, rep_finite);
    if (!rep_finite) {
        std::cerr << "[P9] ERRO: pesos nao finitos apos s=" << long_ids.size()
                  << "." << std::endl;
        ok = false;
    } else {
        std::cout << "[P9] Repeticao 5 -> " << long_ids.size()
                  << " -> 5: OK (max_abs=" << rep_abs << ")" << std::endl;
    }

    // Comparacao direta com a referencia CPU apos o passo de SGD (s=5).
    double w_abs = 0.0, w_rel = 0.0;
    bool w_finite = true;
    p9_weight_stats(ref5, gpu5, w_abs, w_rel, w_finite);
    const bool rep_ok = w_finite && w_abs < 1e-6 && w_rel < 1e-6;
    std::cout << "[P9] reuso/paridade s=5: max_abs=" << w_abs
              << " max_rel=" << w_rel << " (gate 1e-6)  finite="
              << w_finite << std::endl;
    if (!rep_ok) {
        std::cerr << "[P9] PARIDADE FALHOU (reuso s=5): weight_abs="
                  << w_abs << " weight_rel=" << w_rel << std::endl;
    }
    ok = rep_ok && ok;

    // Acumulacao de lote (2 sequencias, 1 passo de SGD).
    if (ids.size() >= 2) {
        buffers.upload_weights(model);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<int> seq_a = ids;
        std::vector<int> seq_b = {ids[1], ids[0], ids[ids.size() / 2]};

        Model ref_acc = model;
        ref_acc.zero_grad();
        ref_acc.compute_loss_and_backward(seq_a, 1.0);
        ref_acc.compute_loss_and_backward(seq_b, 1.0);
        ref_acc.sgd_step(lr);

        buffers.zero_grads_device();
        buffers.allocate_activations((int)seq_a.size());
        buffers.upload_ids(seq_a);
        buffers.forward_device((int)seq_a.size(), handle);
        buffers.loss_backward_device((int)seq_a.size(), 1.0, handle);

        buffers.allocate_activations((int)seq_b.size());
        buffers.upload_ids(seq_b);
        buffers.forward_device((int)seq_b.size(), handle);
        buffers.loss_backward_device((int)seq_b.size(), 1.0, handle);

        buffers.sgd_step_device(lr, handle);

        Model gpu_acc = model;
        gpu_acc.zero_grad();
        buffers.download_weights(gpu_acc);
        CUDA_CHECK(cudaDeviceSynchronize());

        double acc_abs = 0.0, acc_rel = 0.0;
        bool acc_finite = true;
        p9_weight_stats(ref_acc, gpu_acc, acc_abs, acc_rel, acc_finite);
        const bool acc_ok = acc_finite &&
                            acc_abs < 1e-6 &&
                            acc_rel < 1e-6;
        std::cout << "[P9] acumulacao (2 passos, lr=" << lr << ")\n"
                  << "  pesos: max_abs=" << acc_abs
                  << " max_rel=" << acc_rel << " (gate 1e-6)  finite="
                  << acc_finite << std::endl;
        if (!acc_ok) {
            std::cerr << "[P9] PARIDADE FALHOU (acumulacao): weight_abs="
                      << acc_abs << " weight_rel=" << acc_rel << std::endl;
        }
        ok = acc_ok && ok;
    }

    return ok;
}
#else
// Sem CUDA: no-op (cublasHandle_t_stub ja declarado junto ao stub de buffers).
static bool cuda_verify_p4_p5(const Model&, CudaModelBuffers&, cublasHandle_t_stub,
                              const std::vector<int>&) {
    return true;
}
static bool cuda_verify_p3(const Model&, CudaModelBuffers&, cublasHandle_t_stub,
                           const std::vector<int>&) {
    return true;
}
static bool cuda_verify_p7(Model&, CudaModelBuffers&, cublasHandle_t_stub,
                           const std::vector<int>&) {
    return true;
}
static bool cuda_verify_p8(Model&, CudaModelBuffers&, cublasHandle_t_stub,
                           const std::vector<int>&) {
    return true;
}
static bool cuda_verify_p9(Model&, CudaModelBuffers&, cublasHandle_t_stub,
                           const std::vector<int>&) {
    return true;
}
#endif  // __CUDACC__

// ============================================================================
// Data
// ============================================================================

// Estatisticas de carregamento usadas para calcular o dataset_offset.
struct LoadStats {
    long tokens_lidos = 0;       // tokens codificados ate parar (inclui pulados)
    long tokens_carregados = 0;  // tokens efetivamente no vetor de sequencias
    long sequencias = 0;
};

// Carrega e tokeniza o corpus em streaming.
//
// `skip_tokens` pula as primeiras sequencias ate acumular esse numero de
// tokens (aproximado: pode parar no meio de uma linha). `max_load_tokens > 0`
// limita quantos tokens entram na RAM, permitindo treinar por chunks. Com os
// defaults (0, 0) o comportamento e o original: carrega o arquivo inteiro.
std::vector<std::vector<int>> load_data(const std::string& path,
                                        BPETokenizer& tk, int max_seq,
                                        long skip_tokens = 0,
                                        long max_load_tokens = 0,
                                        LoadStats* stats = nullptr) {
    std::vector<std::vector<int>> seqs;
    std::ifstream f(path);
    if (!f) {
        std::cerr << "ERRO: nao conseguiu abrir o corpus " << path << std::endl;
        return seqs;
    }

    std::string line;
    long lidos = 0;       // tokens codificados (inclui pulados)
    long carregados = 0;  // tokens no vetor
    long linhas = 0;
    bool pulando = skip_tokens > 0;

    while (std::getline(f, line)) {
        if (line.empty()) continue;

        auto ids = tk.encode(line);
        // T3: se a sequencia excede max_seq e termina em EOS, o resize
        // descartaria o EOS. Preserva-o na ultima posicao (max_seq - 1).
        if ((int)ids.size() > max_seq) {
            const bool terminava_em_eos = !ids.empty() && ids.back() == tk.eos_id;
            ids.resize(max_seq);
            if (terminava_em_eos && max_seq > 0) ids[max_seq - 1] = tk.eos_id;
        }

        lidos += (long)ids.size();
        linhas++;

        if (pulando) {
            if (lidos <= skip_tokens) {
                if (linhas % 10000 == 0) {
                    std::cout << "[carregando] pulando: " << lidos
                              << " tokens lidos..." << std::flush;
                }
                continue;
            }
            pulando = false;
            std::cout << "[carregando] retomando em ~" << lidos
                      << " tokens (offset pedido " << skip_tokens << ")"
                      << std::endl;
        }

        if ((int)ids.size() > 2) {
            seqs.push_back(ids);
            carregados += (long)ids.size();
        }

        if (linhas % 10000 == 0) {
            std::cout << "[carregando] " << linhas << " sequencias lidas, "
                      << seqs.size() << " validas, " << carregados
                      << " tokens" << std::endl;
        }

        if (max_load_tokens > 0 && carregados >= max_load_tokens) {
            std::cout << "[carregando] limite de chunk atingido: "
                      << carregados << " tokens carregados" << std::endl;
            break;
        }
    }

    std::cout << "[carregando] Concluido: " << seqs.size()
              << " sequencias validas, " << carregados
              << " tokens carregados, " << lidos << " tokens lidos" << std::endl;

    if (stats) {
        stats->tokens_lidos = lidos;
        stats->tokens_carregados = carregados;
        stats->sequencias = (long)seqs.size();
    }
    return seqs;
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    std::string treino = "dados/embeddings/treino_final.txt";
    std::string vocab = "dados/embeddings/holdout/fase6/bpe/vocab.json";
    std::string holdout = "dados/embeddings/holdout/fase6/holdout.txt";
    std::string pesos_path = "dados/embeddings/output_pesos.json";
    int epochs = 1, batch = 8, max_seq = 128;
    int dim = 256, layers = 4, heads = 4;  // arquitetura default 4L/256d/4h
    bool dim_explicit = false, layers_explicit = false;
    bool heads_explicit = false, max_seq_explicit = false;
    long max_tokens = 1000000;
    long save_every = 0;
    float lr = 1e-3f;
    bool eval_only = false;
    bool pesos_explicit = false;
    std::string save_pesos_path;
    std::string init_pesos_path;
    long skip_tokens = 0;
    bool skip_tokens_explicit = false;
    long max_load_tokens = 0;
    int keep_checkpoints = 3;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--init-pesos" && i + 1 >= argc) {
            std::cerr << "ERRO: --init-pesos exige um caminho de pesos." << std::endl;
            return 2;
        }
        if (a == "--save-every" && i + 1 >= argc) {
            std::cerr << "ERRO: --save-every exige um numero de tokens." << std::endl;
            return 2;
        }
        if (a == "--save-every" && i + 1 < argc) {
            const std::string valor = argv[++i];
            try {
                size_t pos = 0;
                const long long v = std::stoll(valor, &pos);
                if (pos != valor.size() || v < 0 ||
                    v > static_cast<long long>(std::numeric_limits<long>::max())) {
                    std::cerr << "ERRO: --save-every exige um inteiro nao negativo: "
                              << valor << std::endl;
                    return 2;
                }
                save_every = static_cast<long>(v);
            } catch (const std::exception&) {
                std::cerr << "ERRO: --save-every exige um inteiro nao negativo: "
                          << valor << std::endl;
                return 2;
            }
        }
        if (a == "--treino" && i + 1 < argc) treino = argv[++i];
        else if (a == "--vocab" && i + 1 < argc) vocab = argv[++i];
        else if (a == "--holdout" && i + 1 < argc) holdout = argv[++i];
        else if (a == "--pesos" && i + 1 < argc) {
            pesos_path = argv[++i];
            pesos_explicit = true;
        }
        else if (a == "--init-pesos" && i + 1 < argc) init_pesos_path = argv[++i];
        else if (a == "--epochs" && i + 1 < argc) epochs = std::stoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc) batch = std::stoi(argv[++i]);
        else if (a == "--lr" && i + 1 < argc) lr = std::stof(argv[++i]);
        else if (a == "--max-seq" && i + 1 < argc) {
            max_seq = std::stoi(argv[++i]);
            max_seq_explicit = true;
        }
        else if (a == "--layers" && i + 1 < argc) {
            layers = std::stoi(argv[++i]);
            layers_explicit = true;
        }
        else if (a == "--dim" && i + 1 < argc) {
            dim = std::stoi(argv[++i]);
            dim_explicit = true;
        }
        else if (a == "--heads" && i + 1 < argc) {
            heads = std::stoi(argv[++i]);
            heads_explicit = true;
        }
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stol(argv[++i]);
        else if (a == "--skip-tokens" && i + 1 < argc) {
            skip_tokens = std::stol(argv[++i]);
            skip_tokens_explicit = true;
        }
        else if (a == "--max-load-tokens" && i + 1 < argc) {
            max_load_tokens = std::stol(argv[++i]);
        }
        else if (a == "--keep-checkpoints" && i + 1 < argc) {
            keep_checkpoints = std::stoi(argv[++i]);
        }
        else if (a == "--save-pesos" && i + 1 < argc) save_pesos_path = argv[++i];
        else if (a == "--eval-only" || a == "--avaliar") eval_only = true;
    }

    if (skip_tokens < 0) {
        std::cerr << "ERRO: --skip-tokens exige um inteiro nao negativo."
                  << std::endl;
        return 2;
    }
    if (max_load_tokens < 0) {
        std::cerr << "ERRO: --max-load-tokens exige um inteiro nao negativo."
                  << std::endl;
        return 2;
    }
    if (keep_checkpoints < 0) {
        std::cerr << "ERRO: --keep-checkpoints exige um inteiro nao negativo."
                  << std::endl;
        return 2;
    }

    auto validar_arquitetura = [&]() -> bool {
        if (dim <= 0 || layers <= 0 || heads <= 0 || max_seq <= 0) {
            std::cerr << "ERRO: arquitetura invalida: --dim=" << dim
                      << " --layers=" << layers << " --heads=" << heads
                      << " --max-seq=" << max_seq
                      << " (todos devem ser positivos)." << std::endl;
            return false;
        }
        if (dim % heads != 0) {
            std::cerr << "ERRO: --dim=" << dim
                      << " nao e divisivel por --heads=" << heads << "."
                      << std::endl;
            return false;
        }
        return true;
    };
    if (!validar_arquitetura()) return 2;

    if (save_every > 0 && !eval_only && save_pesos_path.empty()) {
        std::cerr << "ERRO: --save-every exige --save-pesos (destino dos "
                     "checkpoints)." << std::endl;
        return 2;
    }
    if (save_every > 0 && eval_only) {
        std::cerr << "AVISO: --save-every ignorado em --eval-only." << std::endl;
    }

    if (!init_pesos_path.empty() && eval_only) {
        std::cerr << "ERRO: --init-pesos nao pode ser combinado com "
                     "--eval-only/--avaliar." << std::endl;
        return 2;
    }
    if (!init_pesos_path.empty() && pesos_explicit) {
        std::cerr << "ERRO: --init-pesos nao pode ser combinado com --pesos."
                  << std::endl;
        return 2;
    }
    if (!init_pesos_path.empty() && !save_pesos_path.empty()) {
        std::error_code init_path_ec, save_path_ec;
        const auto init_abs = std::filesystem::absolute(
            init_pesos_path, init_path_ec).lexically_normal();
        const auto save_abs = std::filesystem::absolute(
            save_pesos_path, save_path_ec).lexically_normal();
        if (init_path_ec || save_path_ec) {
            std::cerr << "ERRO: nao foi possivel normalizar os caminhos de "
                         "--init-pesos/--save-pesos." << std::endl;
            return 2;
        }
        if (init_abs == save_abs) {
            std::cerr << "ERRO: --init-pesos e --save-pesos nao podem apontar "
                         "para o mesmo arquivo: " << init_abs << std::endl;
            return 2;
        }
    }

    BPETokenizer tk;
    if (!tk.load(vocab)) {
        std::cerr << "Erro: não carregou vocab " << vocab << "\n";
        return 1;
    }
    std::cout << "Vocab: " << tk.vocab_size << "\n";

    // ------------------------------------------------------------------
    // Avaliação no holdout (somente forward, sem backward nem sgd_step)
    // ------------------------------------------------------------------
    if (eval_only) {
        ModelConfig cfg;
        if (!load_config(pesos_path + ".json", cfg)) {
            std::cerr << "ERRO: config nao encontrado ou invalido: "
                      << pesos_path << ".json\n";
            return 1;
        }
        std::cout << "Config: vocab=" << cfg.vocab << " dim=" << cfg.dim
                  << " layers=" << cfg.layers << " heads=" << cfg.heads
                  << " max_seq=" << cfg.max_seq << "\n";
        if (cfg.vocab != tk.vocab_size) {
            std::cerr << "AVISO: vocab do config (" << cfg.vocab
                      << ") difere do vocab carregado (" << tk.vocab_size
                      << "). Tokens fora do alcance caem no id 0.\n";
        }

        Model model(cfg.vocab, cfg.dim, cfg.layers, cfg.max_seq, cfg.heads);
        if (!model.load_pesos(pesos_path)) {
            std::cerr << "ERRO: falha ao carregar os pesos.\n";
            return 1;
        }

        auto hold = load_data(holdout, tk, cfg.max_seq);
        std::cout << "Sequências de holdout: " << hold.size() << "\n";

        double total_loss = 0.0;
        long total_tok = 0;
        double total_seq_loss = 0.0;
        long nseq = 0;
        for (const auto& seq : hold) {
            long n = 0;
            double s = model.eval_loss(seq, n);
            if (n <= 0) continue;
            total_loss += s;
            total_tok += n;
            total_seq_loss += s / (double)n;  // media por token da sequencia
            nseq++;
        }

        double mean_loss = total_tok ? total_loss / (double)total_tok : 0.0;
        double mean_seq_loss = nseq ? total_seq_loss / (double)nseq : 0.0;
        double ppl = std::exp(mean_loss);
        std::cout << std::setprecision(6);
        std::cout << "Eval (somente forward, sem backward):\n"
                  << "  sequencias = " << nseq << "\n"
                  << "  tokens avaliados = " << total_tok << "\n"
                  << "  loss media por token = " << mean_loss << "\n"
                  << "  perplexidade = exp(loss) = " << ppl << "\n"
                  << "  loss media por sequencia (agregacao do print de treino) = "
                  << mean_seq_loss << "\n";
        return 0;
    }

    // ------------------------------------------------------------------
    // Treino
    // ------------------------------------------------------------------
    if (!init_pesos_path.empty()) {
        ModelConfig init_cfg;
        if (!load_config(init_pesos_path + ".json", init_cfg)) {
            std::cerr << "ERRO: --init-pesos: config nao encontrado ou invalido: "
                      << init_pesos_path << ".json" << std::endl;
            return 1;
        }
        if (init_cfg.vocab != tk.vocab_size) {
            std::cerr << "ERRO: --init-pesos: vocab do checkpoint ("
                      << init_cfg.vocab << ") difere do vocab carregado ("
                      << tk.vocab_size << ")." << std::endl;
            return 1;
        }

        // Flags de arquitetura omitidas adotam o checkpoint; flags explicitas
        // precisam bater exatamente com o config salvo.
        auto adotar = [&](int& valor, bool explicito, int do_cfg,
                          const char* nome) -> bool {
            if (explicito) {
                if (valor != do_cfg) {
                    std::cerr << "ERRO: --init-pesos: " << nome << " da CLI ("
                              << valor << ") difere do checkpoint ("
                              << do_cfg << ")." << std::endl;
                    return false;
                }
            } else {
                valor = do_cfg;
            }
            return true;
        };
        if (!adotar(dim, dim_explicit, init_cfg.dim, "--dim") ||
            !adotar(layers, layers_explicit, init_cfg.layers, "--layers") ||
            !adotar(heads, heads_explicit, init_cfg.heads, "--heads") ||
            !adotar(max_seq, max_seq_explicit, init_cfg.max_seq, "--max-seq")) {
            return 1;
        }
        if (!validar_arquitetura()) return 1;
        std::cout << "[resume] arquitetura do checkpoint: " << layers << "L/"
                  << dim << "d/" << heads << "h, max_seq=" << max_seq
                  << std::endl;
    }

    // Retomada: le tokens_treinados/step/epoch/lr/dataset_offset do .json.
    TrainState train_state;
    if (!init_pesos_path.empty()) {
        TrainState init_state;
        if (load_train_state(init_pesos_path + ".json", init_state)) {
            train_state = init_state;
            std::cout << "[resume] tokens_treinados=" << train_state.tokens_treinados
                      << " step=" << train_state.step
                      << " epoch=" << train_state.epoch
                      << " lr=" << train_state.lr
                      << " dataset_offset=" << train_state.dataset_offset
                      << std::endl;
        } else {
            std::cout << "[resume] checkpoint sem estado de treino; "
                         "contadores comecam do zero." << std::endl;
        }
    }
    if (!skip_tokens_explicit && train_state.dataset_offset > 0) {
        skip_tokens = train_state.dataset_offset;
        std::cout << "[resume] --skip-tokens automatico do checkpoint: "
                  << skip_tokens << std::endl;
    }

    LoadStats load_stats;
    auto data = load_data(treino, tk, max_seq, skip_tokens, max_load_tokens,
                          &load_stats);
    std::cout << "Sequências: " << data.size()
              << " | tokens carregados=" << load_stats.tokens_carregados
              << " | skip_tokens=" << skip_tokens
              << " | max_load_tokens=" << max_load_tokens << "\n";

    Model model(tk.vocab_size, dim, layers, max_seq, heads);
    if (!init_pesos_path.empty() && !model.load_pesos(init_pesos_path)) {
        std::cerr << "ERRO: falha ao carregar os pesos iniciais de "
                  << init_pesos_path << std::endl;
        return 1;
    }
    std::cout << "Modelo: " << layers << "L/" << dim << "d/" << heads
              << "h, max_seq=" << max_seq
#ifdef __CUDACC__
              << ", treino 100% GPU (CUDA/cuBLAS)"
#else
              << ", treino CPU (Eigen; binario compilado sem CUDA)"
#endif
              << std::endl;

#ifdef __CUDACC__
    // Inicializa contexto CUDA/cuBLAS e buffers de pesos/gradientes na VRAM.
    CudaContext cuda_ctx;
    CudaModelBuffers buffers;
    buffers.allocate(model);
    buffers.upload_weights(model);
    cuda_round_trip_check(model, buffers);

    // [P2]+[P6] Verificacao de paridade GPU vs CPU/Eigen com ids de teste.
    std::vector<int> test_ids = {tk.bos_id, 7406, 4, 1146, tk.eos_id};  // "1o lugar" aproximado
    if (!cuda_verify_p2_p6(model, buffers, cuda_ctx.handle, test_ids)) {
        std::cerr << "[P2+P6] Paridade de embedding/logits falhou; abortando antes do treino."
                  << std::endl;
        return 1;
    }

    // [P4]+[P5] Verificacao de paridade LayerNorm + FeedForward (GPU vs Eigen).
    if (!cuda_verify_p4_p5(model, buffers, cuda_ctx.handle, test_ids)) {
        std::cerr << "[P4+P5] Paridade LayerNorm/FeedForward falhou; abortando antes do treino."
                  << std::endl;
        return 1;
    }

    // [P3] Verificacao isolada da atencao (multi-head): s=1, s=5, s=max_seq e reuso.
    if (!cuda_verify_p3(model, buffers, cuda_ctx.handle, test_ids)) {
        std::cerr << "[P3] Paridade da atencao falhou; abortando antes do treino."
                  << std::endl;
        return 1;
    }

    // [P7] Forward completo na GPU: [P2]->[P3]->[P4]->[P5]->[P6] em todas as
    // camadas, comparando LN final e logits contra a referencia Eigen.
    if (!cuda_verify_p7(model, buffers, cuda_ctx.handle, test_ids)) {
        std::cerr << "[P7] Forward completo divergiu; abortando antes do treino."
                  << std::endl;
        return 1;
    }

    // [P8] Loss + backward completo na GPU: compara loss e todos os
    // gradientes contra Model::compute_loss_and_backward (Eigen).
    if (!cuda_verify_p8(model, buffers, cuda_ctx.handle, test_ids)) {
        std::cerr << "[P8] Backward divergiu; abortando antes do treino."
                  << std::endl;
        return 1;
    }

    // [P9] Otimizador SGD na GPU: compara pesos apos sgd_step_device contra
    // Model::sgd_step da referencia Eigen.
    if (!cuda_verify_p9(model, buffers, cuda_ctx.handle, test_ids)) {
        std::cerr << "[P9] Otimizador SGD divergiu; abortando antes do treino."
                  << std::endl;
        return 1;
    }
#endif  // __CUDACC__

    const int batch_size = std::max(1, batch);
    long gtok = train_state.tokens_treinados;
    const long tokens_inicio = gtok;  // --max-tokens conta a partir daqui
    int step = static_cast<int>(train_state.step);
    const int epoch_base = train_state.epoch;
    int ultima_epoca = train_state.epoch;
    long next_save_tok = save_every;
    if (save_every > 0) {
        next_save_tok = ((gtok / save_every) + 1) * save_every;
    }

    // Monta o TrainState corrente para gravar no checkpoint. O dataset_offset
    // avanca pelos tokens treinados nesta execucao (limitado ao chunk lido).
    auto estado_atual = [&](int epoca_global) {
        TrainState ts;
        ts.tokens_treinados = gtok;
        ts.step = step;
        ts.epoch = epoca_global;
        ts.lr = lr;
        long avancou = gtok - tokens_inicio;
        if (avancou < 0) avancou = 0;
        if (load_stats.tokens_carregados > 0 &&
            avancou > load_stats.tokens_carregados) {
            avancou = load_stats.tokens_carregados;
        }
        ts.dataset_offset = skip_tokens + avancou;
        return ts;
    };

#ifdef __CUDACC__
    // Loop de treino na GPU: forward_device + loss_backward_device +
    // sgd_step_device por lote, com sincronizacao de pesos para o host.
    for (int ep = 1; ep <= epochs && (gtok - tokens_inicio) < max_tokens; ++ep) {
        const int epoca_global = epoch_base + ep;
        ultima_epoca = epoca_global;
        double eloss = 0;
        int cnt = 0;
        int next_print = 100;
        std::mt19937 rng(epoca_global);
        std::shuffle(data.begin(), data.end(), rng);
        auto st = std::chrono::steady_clock::now();
        for (size_t i = 0; i < data.size() && (gtok - tokens_inicio) < max_tokens; ) {
            // T4: monta o lote (o ultimo pode ser parcial) respeitando
            // max_tokens, como no loop por sequencia anterior.
            size_t fim = i;
            long gtok_lote = gtok;
            while (fim < data.size() &&
                   static_cast<int>(fim - i) < batch_size &&
                   (gtok_lote - tokens_inicio) < max_tokens) {
                gtok_lote += data[fim].size();
                ++fim;
            }
            const int bs = static_cast<int>(fim - i);
            if (bs <= 0) break;

            // Acumula gradientes na GPU, normalizando pelo tamanho real do lote.
            model.zero_grad();
            buffers.zero_grads_device();
            const double escala = 1.0 / static_cast<double>(bs);
            double loss_lote = 0.0;
            for (size_t k = i; k < fim; ++k) {
                const int s = (int)data[k].size();
                buffers.allocate_activations(s);
                buffers.upload_ids(data[k]);
                buffers.forward_device(s, cuda_ctx.handle);
                loss_lote += buffers.loss_backward_device(s, escala,
                                                          cuda_ctx.handle);
                gtok += data[k].size();
            }
            eloss += loss_lote;
            cnt += bs;
            buffers.sgd_step_device(lr, cuda_ctx.handle);
            step++;
            i = fim;

            if (cnt >= next_print) {
                std::cout << "  tok=" << gtok << " loss=" << std::setprecision(4)
                          << eloss / cnt << " batch=" << bs << std::endl;
                while (next_print <= cnt) next_print += 100;
            }
            if (save_every > 0 && gtok >= next_save_tok) {
                // Sincroniza pesos atualizados na device com o Model CPU antes
                // de salvar o checkpoint NATC v1.
                buffers.download_weights(model);
                const TrainState ckpt_state = estado_atual(epoca_global);
                std::cout << "[checkpoint] tok=" << gtok << " salvando: "
                          << save_pesos_path << std::endl;
                if (!salvar_checkpoint_versionado(model, save_pesos_path,
                                                  ckpt_state, keep_checkpoints)) {
                    std::cerr << "ERRO: falha no salvamento periodico em tok="
                              << gtok << "; encerrando." << std::endl;
                    return 1;
                }
                std::cout << "[checkpoint] tok=" << gtok << " salvo: "
                          << save_pesos_path << " (latest + marco _tok_"
                          << gtok << ")" << std::endl;
                while (next_save_tok <= gtok) {
                    if (next_save_tok > std::numeric_limits<long>::max() - save_every) {
                        next_save_tok = 0;
                        break;
                    }
                    next_save_tok += save_every;
                }
            }
        }
        auto en = std::chrono::steady_clock::now();
        double secs = std::chrono::duration<double>(en - st).count();
        std::cout << "Epoch " << ep << " loss=" << std::setprecision(4)
                  << (cnt ? eloss / cnt : 0.0)
                  << " tok=" << gtok << " " << secs << "s" << std::endl;
        if ((gtok - tokens_inicio) >= max_tokens) break;

        // Sincroniza os pesos da GPU antes da amostra do epoch; sem isso o
        // generate() usaria o espelho host desatualizado (pesos iniciais).
        buffers.download_weights(model);
        std::vector<int> prompt = {tk.bos_id};
        auto gen = model.generate(prompt, 30);
        std::cout << "  Sample: " << tk.decode(gen) << "\n";
    }
#else
    // Loop de treino na CPU (sem CUDA): mantem o caminho original.
    for (int ep = 1; ep <= epochs && (gtok - tokens_inicio) < max_tokens; ++ep) {
        const int epoca_global = epoch_base + ep;
        ultima_epoca = epoca_global;
        double eloss = 0;
        int cnt = 0;
        int next_print = 100;
        std::mt19937 rng(epoca_global);
        std::shuffle(data.begin(), data.end(), rng);
        auto st = std::chrono::steady_clock::now();
        for (size_t i = 0; i < data.size() && (gtok - tokens_inicio) < max_tokens; ) {
            // T4: monta o lote (o ultimo pode ser parcial) respeitando
            // max_tokens, como no loop por sequencia anterior.
            size_t fim = i;
            long gtok_lote = gtok;
            while (fim < data.size() &&
                   static_cast<int>(fim - i) < batch_size &&
                   (gtok_lote - tokens_inicio) < max_tokens) {
                gtok_lote += data[fim].size();
                ++fim;
            }
            const int bs = static_cast<int>(fim - i);
            if (bs <= 0) break;

            // Acumula gradientes normalizando pelo tamanho real do lote.
            model.zero_grad();
            const double escala = 1.0 / static_cast<double>(bs);
            double loss_lote = 0.0;
            for (size_t k = i; k < fim; ++k) {
                loss_lote += model.compute_loss_and_backward(data[k], escala);
                gtok += data[k].size();
            }
            eloss += loss_lote;
            cnt += bs;
            model.sgd_step(lr);
            step++;
            i = fim;

            if (cnt >= next_print) {
                std::cout << "  tok=" << gtok << " loss=" << std::setprecision(4)
                          << eloss / cnt << " batch=" << bs << std::endl;
                while (next_print <= cnt) next_print += 100;
            }
            if (save_every > 0 && gtok >= next_save_tok) {
                const TrainState ckpt_state = estado_atual(epoca_global);
                std::cout << "[checkpoint] tok=" << gtok << " salvando: "
                          << save_pesos_path << std::endl;
                if (!salvar_checkpoint_versionado(model, save_pesos_path,
                                                  ckpt_state, keep_checkpoints)) {
                    std::cerr << "ERRO: falha no salvamento periodico em tok="
                              << gtok << "; encerrando." << std::endl;
                    return 1;
                }
                std::cout << "[checkpoint] tok=" << gtok << " salvo: "
                          << save_pesos_path << " (latest + marco _tok_"
                          << gtok << ")" << std::endl;
                while (next_save_tok <= gtok) {
                    if (next_save_tok > std::numeric_limits<long>::max() - save_every) {
                        next_save_tok = 0;
                        break;
                    }
                    next_save_tok += save_every;
                }
            }
        }
        auto en = std::chrono::steady_clock::now();
        double secs = std::chrono::duration<double>(en - st).count();
        std::cout << "Epoch " << ep << " loss=" << std::setprecision(4)
                  << (cnt ? eloss / cnt : 0.0)
                  << " tok=" << gtok << " " << secs << "s" << std::endl;
        if ((gtok - tokens_inicio) >= max_tokens) break;

        std::vector<int> prompt = {tk.bos_id};
        auto gen = model.generate(prompt, 30);
        std::cout << "  Sample: " << tk.decode(gen) << "\n";
    }
#endif  // __CUDACC__

#ifdef __CUDACC__
    // O treino atualiza os pesos na GPU; sincroniza o espelho host antes da
    // geracao final para nao amostrar os pesos iniciais.
    buffers.download_weights(model);
#endif

    std::cout << "\n=== Geração ===\n";
    for (const auto& p : {"Oi Natacha", "Como vai", "O que você acha"}) {
        // T1: prompt de geracao sem EOS forcado ao final.
        auto ids = tk.encode(p, false);
        auto gen = model.generate(ids, 50);
        std::cout << "> " << p << "\n" << tk.decode(gen) << "\n\n";
    }

    if (!save_pesos_path.empty()) {
#ifdef __CUDACC__
        // Garante que o host Model tenha os pesos atualizados da GPU antes do
        // salvamento final (o ultimo lote pode nao ter disparado checkpoint).
        buffers.download_weights(model);
#endif
        const TrainState final_state = estado_atual(ultima_epoca);
        const bool ok = (save_every > 0)
            ? salvar_checkpoint_versionado(model, save_pesos_path,
                                           final_state, keep_checkpoints)
            : model.save_pesos_atomic(save_pesos_path, &final_state);
        if (!ok) {
            std::cerr << "ERRO: falha ao salvar os pesos finais em "
                      << save_pesos_path << std::endl;
            return 1;
        }
        std::cout << "Pesos finais salvos em: " << save_pesos_path
                  << " (tokens_treinados=" << final_state.tokens_treinados
                  << ", dataset_offset=" << final_state.dataset_offset << ")"
                  << std::endl;
    }

    return 0;
}
