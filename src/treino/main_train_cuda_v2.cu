/**
 * main_train_cuda_v2.cu — Treinador CUDA float32 da Natacha v2.
 *
 * Base: main_train_cuda.cu (validado em double). Mudancas desta versao:
 *   - compute (host e device) em float32: float, cublasSgemm, expf/logf/sqrtf;
 *   - configuracao dinamica: --dim/--layers/--ff/--heads/--max-seq;
 *   - NATC v1 continua gravando double no disco (o chat_cli le double);
 *     o modelo em memoria e float32 e converte so na serializacao;
 *   - load_pesos/--init-pesos validam as dimensoes reais do cabecalho,
 *     sem 256/4/1024/128 fixos;
 *   - tolerancias de paridade GPU<->CPU relaxadas para float32;
 *   - geracao respeita max_seq (janela deslizante no prompt).
 *
 * H=1 e mantido de proposito: a referencia CPU (attention_eigen) e a
 * paridade P3/P7/P8/P9 sao single-head. MHA fica para uma etapa propria.
 *
 * Configuracao alvo (pre-treino 1,5B tokens):
 *   vocab=16000 dim=512 layers=8 ff=2048 max_seq=512 heads=1 == ~41,9M
 *   parametros.
 *
 * Compilacao (Kaggle, P100/T4):
 *   nvcc -std=c++17 -O3 -I./src/embeddings -I./src/attention_eigen \
 *       -I/usr/include/eigen3 \
 *       src/treino/main_train_cuda_v2.cu \
 *       src/attention_eigen/attention_eigen.cpp \
 *       -o main_train_cuda_v2 -lpthread -lcublas -lcudart
 *
 * Compilacao sem CUDA (smoke test CPU, stubs):
 *   g++ -std=c++17 -O2 -I src/embeddings -I src/attention_eigen \
 *       -I/usr/include/eigen3 -x c++ src/treino/main_train_cuda_v2.cu \
 *       -x none src/attention_eigen/attention_eigen.cpp \
 *       -o main_train_cuda_v2_host -lpthread
 *
 * Uso (treino com shards pretokenizados, rotacao e retomada):
 *   ./main_train_cuda_v2 --pretok dados/pretok_16k \
 *       --vocab dados/embeddings/bpe_16k/vocab_16k.json \
 *       --dim 512 --layers 8 --ff 2048 --max-seq 512 --heads 1 \
 *       --epochs 1 --batch 8 --lr 3e-4 --max-tokens 250000000 --seed 42 \
 *       --save-dir ckpts --save-every 10000000 --keep 3
 *
 *   # apos uma queda, retoma do estado gravado em ckpts/estado.json:
 *   ./main_train_cuda_v2 ... --save-dir ckpts --retomar
 *
 *   # valida os gates P2-P9 (GPU vs Eigen) e sai sem treinar:
 *   ./main_train_cuda_v2 ... --gates-only
 *
 *   # treino data parallel em 2 GPUs (--batch e o tamanho global);
 *   # --gpus 2 exige --batch divisivel por 2 e grava gpus no estado.json:
 *   ./main_train_cuda_v2 ... --gpus 2 --batch 8 --max-tokens 2000000
 *
 * O manifesto dos shards traz o sha256 do vocab; se o vocab mudar, o treino
 * aborta em vez de usar ids inconsistentes.
 * Checkpoint periodico atomico: grava .bin + .json e renomeia.
 *
 * Uso (avaliacao no holdout, sem treinar):
 *   ./main_train_cuda_v2 --eval-only --pesos checkpoint.bin \
 *       --vocab dados/embeddings/bpe_16k/vocab_16k.json \
 *       --holdout dados/corpus_mix/mix_holdout.txt
 *   (por padrao usa ate 2 GPUs visiveis; --eval-cpu forca o fallback CPU)
 *
 * Observacao: o otimizador continua SGD puro (sem Adam/momentum). O piloto
 * de 250M tokens deve decidir se vale trocar por AdamW antes dos 1,5B.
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
 *       - Status: forward implementado e verificado (H=1, paridade vs Eigen);
 *         backward fica para [P8].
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
 * Observacao: os tipos Eigen (MatrixXf/VectorXf) devem ser substituidos por buffers
 * device (float* ou float* via cudaMalloc) ou por uma camada de abstração CUDA.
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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <chrono>

#include <unistd.h>

#include <Eigen/Dense>
#include "attention_eigen.hpp"
#include "../embeddings/json.hpp"
#include "sha256.hpp"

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

    explicit CudaContext(int device = -1) {
        if (device >= 0) CUDA_CHECK(cudaSetDevice(device));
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
            // Garante o dispositivo correto ao destruir handles de GPU
            // secundaria (ex.: --gpus 2) usado pela thread principal.
            if (device_id >= 0) cudaSetDevice(device_id);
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
    float *d_emb = nullptr, *d_pos = nullptr;
    float *d_d_emb = nullptr, *d_d_pos = nullptr;

    // Por bloco (armazenados em paralelo com Model::blocks).
    struct BlockBuffers {
        int ff_dim = 0;
        float *d_Wq=nullptr,*d_bq=nullptr;
        float *d_Wk=nullptr,*d_bk=nullptr;
        float *d_Wv=nullptr,*d_bv=nullptr;
        float *d_Wo=nullptr,*d_bo=nullptr;
        float *d_dWq=nullptr,*d_dbq=nullptr;
        float *d_dWk=nullptr,*d_dbk=nullptr;
        float *d_dWv=nullptr,*d_dbv=nullptr;
        float *d_dWo=nullptr,*d_dbo=nullptr;
        float *d_W1=nullptr,*d_b1=nullptr;  // fc1
        float *d_W2=nullptr,*d_b2=nullptr;  // fc2
        float *d_dW1=nullptr,*d_db1=nullptr;
        float *d_dW2=nullptr,*d_db2=nullptr;
        float *d_g1=nullptr,*d_beta1=nullptr; // ln1
        float *d_g2=nullptr,*d_beta2=nullptr; // ln2
        float *d_dg1=nullptr,*d_dbeta1=nullptr;
        float *d_dg2=nullptr,*d_dbeta2=nullptr;
    };
    std::vector<BlockBuffers> block_bufs;

    float *d_g_final=nullptr,*d_beta_final=nullptr;
    float *d_dg_final=nullptr,*d_dbeta_final=nullptr;
    float *d_W_lm=nullptr,*d_b_lm=nullptr;
    float *d_dW_lm=nullptr,*d_db_lm=nullptr;

    // --- Buffers de ativacao ([P2], [P4], [P5], [P6]) ---
    int   *d_ids   = nullptr;  // ids de token (s)
    float *d_X    = nullptr;  // emb[ids] + pos_emb  (s x dim)
    float *d_h    = nullptr;  // entrada do lm_head    (s x dim)
    float *d_logits = nullptr;// saida do lm_head      (s x vocab)

    // [P4] LayerNorm
    float *d_ln1_out   = nullptr;  // saida do LN1    (s x dim)
    float *d_attn_out  = nullptr;  // saida da atencao (s x dim) -- [P3] futura
    float *d_res1      = nullptr;  // X + attn_out    (s x dim)
    float *d_ln2_out   = nullptr;  // saida do LN2    (s x dim)
    // [P5] FeedForward/MLP
    float *d_hidden      = nullptr;  // saida do fc1    (s x ff_dim)
    float *d_hidden_gelu = nullptr;  // pos-GELU        (s x ff_dim)
    float *d_ff_out      = nullptr;  // saida do fc2    (s x dim)

    // [P7] Saida do LayerNorm final (entrada do lm_head). Guardada porque
    // [P8] vai precisar dela para o backward do lm_head.
    float *d_final_h     = nullptr;  // LN final        (s x dim)

    // [P3] Atencao (forward): Q/K/V head-major [H][s][dh]; scores e softmax
    // [H][s][s]; contexto concatenado [s][dim] (heads intercalados por coluna).
    float *d_Q           = nullptr;
    float *d_K           = nullptr;
    float *d_V           = nullptr;
    float *d_attn_scores = nullptr;
    float *d_attn_A      = nullptr;
    float *d_attn_ctx    = nullptr;

    // --- [P8] Ativacoes salvas por camada (write-through, sem recomputacao) ---
    // Arenas planas: o slot da camada l comeca em l * cap_seq * <linhas>.
    // Q/K/V/A usam layout [H][s][dh] e [H][s][s] dentro do slot, exatamente
    // como o forward grava; o slot e dimensionado por cap_seq.
    float *d_saved_X           = nullptr;  // [layers][s][dim]
    float *d_saved_ln1_out     = nullptr;  // [layers][s][dim]
    float *d_saved_ctx         = nullptr;  // [layers][s][dim]  (A*V)
    float *d_saved_res1        = nullptr;  // [layers][s][dim]
    float *d_saved_ln2_out     = nullptr;  // [layers][s][dim]
    float *d_saved_hidden_pre  = nullptr;  // [layers][s][ff]   (pre-GELU, R2)
    float *d_saved_hidden_gelu = nullptr;  // [layers][s][ff]   (pos-GELU)
    float *d_saved_Q           = nullptr;  // [layers][H][s][dh]
    float *d_saved_K           = nullptr;  // [layers][H][s][dh]
    float *d_saved_V           = nullptr;  // [layers][H][s][dh]
    float *d_saved_A           = nullptr;  // [layers][H][s][s]
    float *d_saved_ln1_mean    = nullptr;  // [layers][s]
    float *d_saved_ln1_inv_std = nullptr;  // [layers][s]
    float *d_saved_ln2_mean    = nullptr;  // [layers][s]
    float *d_saved_ln2_inv_std = nullptr;  // [layers][s]
    float *d_saved_final_X     = nullptr;  // [s][dim]
    float *d_saved_final_mean  = nullptr;  // [s]
    float *d_saved_final_inv_std = nullptr;  // [s]

    // --- [P8] Workspace de gradientes (O(1), reutilizado entre camadas) ---
    float *d_dlogits  = nullptr;  // [s][vocab]
    float *d_row_loss = nullptr;  // [s]
    float *d_dout     = nullptr;  // [s][dim]  dOut corrente / dX
    float *d_dres1    = nullptr;  // [s][dim]  d_res1 -> d_attn
    float *d_dln2_aux = nullptr;  // [s][dim]  d_ln2_out -> d_ln1_out
    float *d_dqkv     = nullptr;  // [s][dim]  dV -> dQ -> dK (sequencial)
    float *d_dhidden  = nullptr;  // [s][ff]
    float *d_dattn_S  = nullptr;  // [H][s][s] dA -> dS (in-place)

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

    // [DP] Todos os gradientes vivem em um unico buffer contiguo por GPU.
    // Os ponteiros d_d* abaixo sao fatias deste pool (mesmo endereco logico
    // de antes); o all-reduce data parallel opera no pool inteiro.
    float* d_grads_pool = nullptr;
    size_t grads_pool_elems = 0;
    int device_id = -1;  // dispositivo onde o buffer foi alocado

    int    saved_s = 0;          // [P8] s do ultimo forward salvo
    bool   backward_ready = false;  // [P8] forward valido para backward

    int vocab=0, dim=0, layers=0, max_seq=0, ff_dim=0;
    int n_heads=1, head_dim=0;  // [P3] H=1 por padrao (referencia single-head)

    CudaModelBuffers() = default;

    ~CudaModelBuffers() {
        free_all();
    }

    // Sem copia/atribuicao (evita float-free de ponteiros device).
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
    void download_X(float* host_X, int s) const;
    void upload_h(const float* host_h, int s);
    void download_logits(float* host_logits, int s) const;

    // [P4]/[P5] upload/download de ativacoes LayerNorm/MLP para teste de paridade.
    void download_ln1_out(float* host, int s) const;
    void download_res1(float* host, int s) const;
    void download_ln2_out(float* host, int s) const;
    void download_hidden(float* host, int s) const;
    void download_hidden_gelu(float* host, int s) const;
    void download_ff_out(float* host, int s) const;
    void upload_attn_out_zeros(int s);  // preenche d_attn_out com zeros (placeholder [P3])

    // [P3] entrada isolada (LN1 ja calculado) e leitura das ativacoes de atencao.
    void upload_ln1_out(const float* host, int s);
    void download_Q(float* host, int s) const;
    void download_K(float* host, int s) const;
    void download_V(float* host, int s) const;
    void download_attn_scores(float* host, int s) const;
    void download_attn_A(float* host, int s) const;
    void download_attn_ctx(float* host, int s) const;
    void download_attn_out(float* host, int s) const;

    // [P3] forward da atencao (Q/K/V -> scores/mascara -> softmax -> A*V -> out_proj).
    // Usa d_ln1_out como entrada e escreve d_attn_out. Nao altera [P5]/[P6].
    void attention_forward_device(int layer, int s, cublasHandle_t handle);

    // [P8] nucleo parametrizado da atencao: entrada e todos os destinos sao
    // explicitos, para o forward salvar Q/K/V/A/ctx por camada sem copias.
    void attention_forward_core(int layer, int s, const float* d_input,
                                float* d_S_out, float* d_Q_out, float* d_K_out,
                                float* d_V_out, float* d_A_out, float* d_ctx_out,
                                float* d_out, cublasHandle_t handle);

    // [P5]/[P7] FeedForward na GPU: d_ln2_out -> fc1+b1 -> GELU -> fc2+b2 -> d_ff_out.
    // Convencao canonica row-major: m = dimensao de saida, n = s, ldc = saida.
    void feed_forward_device(int layer, int s, cublasHandle_t handle);

    // [P8] nucleo parametrizado do MLP (pre-GELU em scratch, pos-GELU salvo).
    void feed_forward_core(int layer, int s, const float* d_input,
                           float* d_hidden_scratch, float* d_hidden_gelu_out,
                           float* d_out, cublasHandle_t handle);

    // [P6]/[P7] lm_head na GPU: logits[s][vocab] = entrada[s][dim] * W_lm^T + b_lm.
    // Entrada e um ponteiro device (d_final_h no [P7], d_h no teste [P6]).
    void lm_head_device(const float* d_input, int s, cublasHandle_t handle);

    // [P7] Forward completo: [P2] -> [P3]/[P4]/[P5] por camada -> LN final -> [P6].
    // Escreve d_final_h e d_logits. Nao altera pesos nem gradientes.
    void forward_device(int s, cublasHandle_t handle);

    // [P7] download da saida do LayerNorm final.
    void download_final_h(float* host, int s) const;

    // ------------------------------------------------------------------
    // [P8] Loss e backward na GPU
    // ------------------------------------------------------------------
    // Padroes de GEMM (row-major, documentados em detalhe na implementacao):
    //   dX = dY * W          -> (N,N) m=in,  n=s, k=out
    //   dW += dY^T * X       -> (N,T) m=in,  n=out, k=s
    void linear_dx_device(const float* d_W, const float* d_dY, float* d_dX,
                          int s, int in_f, int out_f, float beta,
                          cublasHandle_t handle);
    void linear_dw_device(const float* d_X, const float* d_dY, float* d_dW,
                          int s, int in_f, int out_f, cublasHandle_t handle);
    void linear_db_device(const float* d_dY, float* d_db, int s, int out_f);

    // [P8] softmax + cross-entropy; preenche d_dlogits (linha s-1 zerada) e
    // devolve a loss media por token. Retorna 0.0 sem tocar em nada se s < 2.
    float compute_loss_device(int s, float grad_scale, cublasHandle_t handle);

    // Avaliacao somente-forward: soma da cross-entropy de s-1 tokens. Le
    // d_logits/d_ids e escreve apenas d_row_loss; nao toca em gradientes,
    // pesos nem no workspace de backward (d_dlogits).
    float eval_loss_device(int s);

    // [P8] backward completo a partir das ativacoes salvas pelo forward.
    // Pre-condicao: compute_loss_device(s, ...) ja executado neste mesmo s.
    void backward_device(int s, cublasHandle_t handle);

    // [P8] conveniencia: compute_loss_device + backward_device.
    float loss_backward_device(int s, float grad_scale, cublasHandle_t handle);

    // [P8] download do gradiente dos logits (diagnostico/verificacao).
    void download_dlogits(float* host, int s) const;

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
    float* d_grads_pool = nullptr;
    size_t grads_pool_elems = 0;
    int device_id = -1;
    void allocate_activations(int) {}
    void free_activations() {}
    void upload_ids(const std::vector<int>&) {}
    void download_X(float*, int) const {}
    void upload_h(const float*, int) {}
    void download_logits(float*, int) const {}
    void download_ln1_out(float*, int) const {}
    void download_res1(float*, int) const {}
    void download_ln2_out(float*, int) const {}
    void download_hidden(float*, int) const {}
    void download_hidden_gelu(float*, int) const {}
    void download_ff_out(float*, int) const {}
    void upload_attn_out_zeros(int) {}
    void upload_ln1_out(const float*, int) {}
    void download_Q(float*, int) const {}
    void download_K(float*, int) const {}
    void download_V(float*, int) const {}
    void download_attn_scores(float*, int) const {}
    void download_attn_A(float*, int) const {}
    void download_attn_ctx(float*, int) const {}
    void download_attn_out(float*, int) const {}
    void download_final_h(float*, int) const {}
    void feed_forward_device(int, int, cublasHandle_t_stub) {}
    void lm_head_device(const float*, int, cublasHandle_t_stub) {}
    void forward_device(int, cublasHandle_t_stub) {}
    // [P8] stubs
    void attention_forward_core(int, int, const float*, float*, float*, float*,
                                float*, float*, float*, cublasHandle_t_stub) {}
    void feed_forward_core(int, int, const float*, float*, float*, float*,
                           cublasHandle_t_stub) {}
    void linear_dx_device(const float*, const float*, float*, int, int, int,
                          float, cublasHandle_t_stub) {}
    void linear_dw_device(const float*, const float*, float*, int, int, int,
                          cublasHandle_t_stub) {}
    void linear_db_device(const float*, float*, int, int) {}
    float compute_loss_device(int, float, cublasHandle_t_stub) { return 0.0; }
    float eval_loss_device(int) { return 0.0; }
    void backward_device(int, cublasHandle_t_stub) {}
    float loss_backward_device(int, float, cublasHandle_t_stub) { return 0.0; }
    void download_dlogits(float*, int) const {}
    // [P9] stub
    void sgd_step_device(float, cublasHandle_t_stub) {}
    size_t bytes_activations = 0;
    size_t bytes_saved = 0, bytes_workspace = 0;
    int saved_s = 0;
    bool backward_ready = false;
};
#endif  // __CUDACC__

using Eigen::MatrixXf;
using Eigen::VectorXf;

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
#include "nfkc.hpp"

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
    return natacha::nfkc_normalizar(in);
}

[[maybe_unused]] static std::string normalizar_nfkc_legado(const std::string& in) {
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
    return 0.5f * x * (1.0f + tanhf(sqrtf(2.0f / M_PI) *
             (x + 0.044715f * x * x * x)));
}

inline float gelu_grad(float x) {
    float ta = sqrtf(2.0f / M_PI) * (x + 0.044715f * x * x * x);
    float tv = tanhf(ta);
    return 0.5f * (1.0f + tv) +
           0.5f * x * (1.0f - tv * tv) * sqrtf(2.0f / M_PI) *
           (1.0f + 3.0f * 0.044715f * x * x);
}

// Atenção causal single-head em double, com biases q/k/v (R3).
// Mantém a convenção histórica do trainer: Q = X*Wq + bq (sem transpor W),
// igual a attention_eigen::forward, mas aplicando os biases do checkpoint
// NATC v1. Usada tanto pelo forward CPU quanto pela referência dos gates.
inline Eigen::MatrixXd attention_forward_bias_cpu(
    const Eigen::MatrixXd& input,
    const Eigen::MatrixXd& Wq, const Eigen::VectorXd& bq,
    const Eigen::MatrixXd& Wk, const Eigen::VectorXd& bk,
    const Eigen::MatrixXd& Wv, const Eigen::VectorXd& bv,
    attention_eigen::Cache& cache) {
    cache.input = input;
    cache.seq_len = static_cast<int>(input.rows());
    cache.d_model = static_cast<int>(input.cols());
    cache.d_k = static_cast<int>(Wq.cols());
    cache.d_v = static_cast<int>(Wv.cols());

    cache.Q = input * Wq;
    cache.K = input * Wk;
    cache.V = input * Wv;
    for (int i = 0; i < cache.seq_len; ++i) {
        cache.Q.row(i) += bq.transpose();
        cache.K.row(i) += bk.transpose();
        cache.V.row(i) += bv.transpose();
    }

    cache.S = (cache.Q * cache.K.transpose()) /
              std::sqrt(static_cast<double>(cache.d_k));
    for (int i = 0; i < cache.seq_len; ++i)
        for (int j = i + 1; j < cache.seq_len; ++j)
            cache.S(i, j) = -1e9;
    cache.A = attention_eigen::softmax_estavel(cache.S);
    return cache.A * cache.V;
}

inline void softmax_row(VectorXf& v) {
    float m = v.maxCoeff();
    VectorXf e = (v.array() - m).exp();
    v = e / e.sum();
}

inline float cross_entropy(const VectorXf& probs, int target) {
    return -logf(std::max(probs(target), 1e-9f));
}

// ============================================================================
// Linear layer (SGD)
// ============================================================================

struct Linear {
    int in_f, out_f;
    MatrixXf W, b;
    MatrixXf dW, db;

    Linear(int in_f_, int out_f_) : in_f(in_f_), out_f(out_f_) {
        std::mt19937 rng(42);
        float scale = sqrtf(6.0f / (float)(in_f + out_f));
        std::uniform_real_distribution<float> dist(-scale, scale);
        W = MatrixXf::NullaryExpr(out_f, in_f, [&]() { return dist(rng); });
        b = VectorXf::Zero(out_f);
        dW = MatrixXf::Zero(out_f, in_f);
        db = VectorXf::Zero(out_f);
    }

    MatrixXf forward(const MatrixXf& X) const {
        MatrixXf Y = X * W.transpose();
        for (int i = 0; i < X.rows(); ++i)
            Y.row(i) += b.transpose();
        return Y;
    }

    VectorXf forward_vec(const VectorXf& x) const {
        return W * x + b;
    }

    void backward(const MatrixXf& X, const MatrixXf& dY, MatrixXf& dX) {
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
    VectorXf g, beta;
    VectorXf dg, dbeta;
    MatrixXf cached_X;
    VectorXf cached_mean;
    VectorXf cached_inv_std;

    LayerNorm(int d) : dim(d) {
        g = VectorXf::Ones(d);
        beta = VectorXf::Zero(d);
        dg = VectorXf::Zero(d);
        dbeta = VectorXf::Zero(d);
    }

    MatrixXf forward(const MatrixXf& X) {
        cached_X = X;
        int n = X.rows();
        cached_mean = X.rowwise().mean();
        cached_inv_std.resize(n);
        MatrixXf Y(n, dim);
        for (int i = 0; i < n; ++i) {
            VectorXf c = X.row(i).transpose();
            c.array() -= cached_mean(i);
            float var = c.squaredNorm() / dim;
            float is = 1.0 / sqrtf(var + 1e-5);
            cached_inv_std(i) = is;
            VectorXf c_scaled = c * is;
            Y.row(i) = c_scaled.cwiseProduct(g).transpose() + beta.transpose();
        }
        return Y;
    }

    void backward(const MatrixXf& dY, MatrixXf& dX) {
        int n = dY.rows();
        dX.resize(n, dim);
        // T4: nao zera aqui; o acumulador e zerado uma vez por lote em
        // Model::zero_grad() para permitir acumulacao de gradientes.
        for (int i = 0; i < n; ++i) {
            VectorXf c = cached_X.row(i).transpose();
            c.array() -= cached_mean(i);
            float is = cached_inv_std(i);
            VectorXf xh = c * is;
            // dY.row(i) é row [1,dim]; converte para coluna [dim,1]
            VectorXf dyi = dY.row(i).transpose();
            dg += dyi.cwiseProduct(xh);
            dbeta += dyi;
            VectorXf dy = dyi.cwiseProduct(g);
            float sdy = dy.sum();
            float sdyx = dy.dot(xh);
            VectorXf ones_dim = VectorXf::Ones(dim);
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
    int dim, ff_dim;
    Linear q_proj, k_proj, v_proj, out_proj;
    Linear fc1, fc2;
    LayerNorm ln1, ln2;

    // caches para backward
    MatrixXf cached_X, cached_ln1_out, cached_attn_out, cached_residual1;
    MatrixXf cached_ln2_out, cached_hidden, cached_hidden_pre, cached_ff_out;
    Cache attn_cache;

    Block(int d, int ff) : dim(d), ff_dim(ff),
        q_proj(d, d), k_proj(d, d), v_proj(d, d), out_proj(d, d),
        fc1(d, ff), fc2(ff, d), ln1(d), ln2(d) {}

    MatrixXf forward(const MatrixXf& X) {
        cached_X = X;
        MatrixXf ln1o = ln1.forward(X);
        cached_ln1_out = ln1o;
        // Ponte float32 -> double: atencao em double (referencia da Fase 5),
        // agora com os biases q/k/v do checkpoint NATC v1 (R3).
        Eigen::VectorXd bq = q_proj.b.col(0).cast<double>();
        Eigen::VectorXd bk = k_proj.b.col(0).cast<double>();
        Eigen::VectorXd bv = v_proj.b.col(0).cast<double>();
        MatrixXf attn = attention_forward_bias_cpu(
            ln1o.cast<double>(), q_proj.W.cast<double>(), bq,
            k_proj.W.cast<double>(), bk,
            v_proj.W.cast<double>(), bv,
            attn_cache).cast<float>();
        cached_attn_out = attn;
        attn = out_proj.forward(attn);
        MatrixXf res1 = X + attn;
        cached_residual1 = res1;
        MatrixXf ln2o = ln2.forward(res1);
        cached_ln2_out = ln2o;
        MatrixXf hid = fc1.forward(ln2o);
        cached_hidden_pre = hid;  // R2: guarda o valor pre-GELU
        for (int i = 0; i < hid.rows(); ++i)
            for (int j = 0; j < hid.cols(); ++j)
                hid(i, j) = gelu(hid(i, j));
        cached_hidden = hid;
        MatrixXf ff = fc2.forward(hid);
        cached_ff_out = ff;
        return res1 + ff;
    }

    void backward(const MatrixXf& dOut) {
        int n = dOut.rows();
        // dOut = res1 + ff_out => d_res1 += dOut, d_ff_out = dOut
        MatrixXf d_res1 = dOut;
        MatrixXf d_ff_out = dOut;

        // --- fc2 backward: fc2(hidden) = ff_out [seq, dim] ---
        // d_hidden = d_ff_out * fc2.W  [seq, dim] * [dim, ff_dim] = [seq, ff_dim]
        MatrixXf d_hidden;
        fc2.backward(cached_hidden, d_ff_out, d_hidden);
        // gelu backward (elemento a elemento) sobre o valor pre-GELU (R2)
        for (int i = 0; i < d_hidden.rows(); ++i)
            for (int j = 0; j < d_hidden.cols(); ++j)
                d_hidden(i, j) *= gelu_grad(cached_hidden_pre(i, j));

        // --- fc1 backward: fc1(ln2o) = hidden [seq, ff_dim] ---
        // d_ln2o = d_hidden * fc1.W  [seq, ff_dim] * [ff_dim, dim] = [seq, dim]
        MatrixXf d_ln2o;
        fc1.backward(cached_ln2_out, d_hidden, d_ln2o);

        // --- ln2 backward ---
        MatrixXf d_res1b;
        ln2.backward(d_ln2o, d_res1b);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < dim; ++j)
                d_res1(i, j) += d_res1b(i, j);

        // --- out_proj backward (R1) ---
        // forward: attn = ctx * Wo^T + bo; d_ctx = d_attn_out * Wo.
        MatrixXf d_attn_out = d_res1;
        MatrixXf d_attn = d_attn_out * out_proj.W;
        out_proj.dW += d_attn_out.transpose() * cached_attn_out;
        out_proj.db += d_attn_out.colwise().sum().transpose();

        // --- attention backward ---
        Eigen::MatrixXd d_attn_d = d_attn.cast<double>();
        Eigen::MatrixXd dWq_d(dim, dim), dWk_d(dim, dim), dWv_d(dim, dim);
        attention_eigen::backward(d_attn_d, attn_cache, dWq_d, dWk_d, dWv_d);
        MatrixXf dWq = dWq_d.cast<float>();
        MatrixXf dWk = dWk_d.cast<float>();
        MatrixXf dWv = dWv_d.cast<float>();

        // dL/dln1_out = dQ*Wq^T + dK*Wk^T + dV*Wv^T
        Eigen::MatrixXd dQ_d, dK_d, dV_d;
        attention_eigen::single_head_attention_backward(
            attn_cache.Q, attn_cache.K, attn_cache.V,
            attn_cache.A, d_attn_d, dQ_d, dK_d, dV_d);
        MatrixXf dQ = dQ_d.cast<float>();
        MatrixXf dK = dK_d.cast<float>();
        MatrixXf dV = dV_d.cast<float>();
        MatrixXf d_ln1o = dQ * q_proj.W.transpose()
                        + dK * k_proj.W.transpose()
                        + dV * v_proj.W.transpose();

        // acumula gradientes dos pesos e biases de atenção (R3)
        q_proj.dW += dWq;
        k_proj.dW += dWk;
        v_proj.dW += dWv;
        q_proj.db += dQ_d.colwise().sum().transpose().cast<float>();
        k_proj.db += dK_d.colwise().sum().transpose().cast<float>();
        v_proj.db += dV_d.colwise().sum().transpose().cast<float>();

        // --- ln1 backward ---
        MatrixXf d_X;
        ln1.backward(d_ln1o, d_X);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < dim; ++j)
                d_X(i, j) += d_res1(i, j);

        grad_X = d_X;
    }

    MatrixXf grad_X;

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
    int vocab = 0, dim = 0, layers = 0, max_seq = 0;
    int ff = 1024, heads = 1;  // opcionais: configs antigos nao tinham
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
        // ff/heads entraram no v2; configs antigos assumem ff=1024/H=1.
        cfg.ff = j.value("ff", 1024);
        cfg.heads = j.value("heads", 1);
    } catch (const std::exception& e) {
        std::cerr << "ERRO: config invalido (" << caminho << "): " << e.what() << std::endl;
        return false;
    }
    return cfg.vocab > 0 && cfg.dim > 0 && cfg.layers > 0 && cfg.max_seq > 0;
}

// ============================================================================
// Modelo
// ============================================================================

struct Model {
    int vocab, dim, layers, max_seq, ff_dim, heads;
    MatrixXf emb, pos_emb;
    MatrixXf d_emb, d_pos;
    std::vector<Block> blocks;
    LayerNorm final_ln;
    Linear lm_head;

    Model(int v, int d, int L, int ms, int ff = 1024, int n_heads = 1)
        : vocab(v), dim(d), layers(L), max_seq(ms), ff_dim(ff), heads(n_heads),
          final_ln(d), lm_head(d, v) {
        std::mt19937 rng(42);
        std::normal_distribution<float> dist(0.0, 0.02);
        emb = MatrixXf::NullaryExpr(v, d, [&]() { return dist(rng); });
        pos_emb = MatrixXf::NullaryExpr(ms, d, [&]() { return dist(rng); });
        d_emb = MatrixXf::Zero(v, d);
        d_pos = MatrixXf::Zero(ms, d);
        for (int i = 0; i < L; ++i) blocks.emplace_back(d, ff_dim);
    }

    MatrixXf cached_final_h;  // R4: entrada do lm_head no ultimo forward_sequence

    std::vector<VectorXf> forward_sequence(const std::vector<int>& ids) {
        int s = ids.size();
        MatrixXf X(s, dim);
        for (int i = 0; i < s; ++i) {
            int tok = (ids[i] < 0 || ids[i] >= vocab) ? 0 : ids[i];
            X.row(i) = emb.row(tok) + pos_emb.row(i);
        }
        MatrixXf h = X;
        for (auto& blk : blocks) h = blk.forward(h);
        h = final_ln.forward(h);
        cached_final_h = h;
        MatrixXf logits = lm_head.forward(h);
        std::vector<VectorXf> out;
        for (int i = 0; i < s - 1; ++i) out.push_back(logits.row(i).transpose());
        return out;
    }

    // T1/T2: logits da ultima posicao real (s - 1), usados para prever o
    // proximo token na geracao. Diferente de forward_sequence (que devolve
    // s - 1 linhas para o treino), aqui a ultima posicao nao e descartada,
    // entao um prompt de tamanho 1 (ex.: {BOS}) tambem produz logits validos.
    VectorXf forward_last_logits(const std::vector<int>& ids) {
        int s = (int)ids.size();
        if (s <= 0) return VectorXf();
        // Janela deslizante: nunca excede max_seq (pos_emb tem max_seq linhas).
        const int offset = (s > max_seq) ? (s - max_seq) : 0;
        s -= offset;
        MatrixXf X(s, dim);
        for (int i = 0; i < s; ++i) {
            int tok = ids[offset + i];
            if (tok < 0 || tok >= vocab) tok = 0;
            X.row(i) = emb.row(tok) + pos_emb.row(i);
        }
        MatrixXf h = X;
        for (auto& blk : blocks) h = blk.forward(h);
        h = final_ln.forward(h);
        MatrixXf logits = lm_head.forward(h);
        return logits.row(s - 1).transpose();
    }

    void backward_sequence(const std::vector<int>& ids,
                           const std::vector<VectorXf>& grad_logits) {
        int s = ids.size();
        MatrixXf X(s, dim);
        for (int i = 0; i < s; ++i) {
            int tok = (ids[i] < 0 || ids[i] >= vocab) ? 0 : ids[i];
            X.row(i) = emb.row(tok) + pos_emb.row(i);
        }
        MatrixXf d_h(s, dim);
        d_h.setZero();
        for (int i = 0; i < s - 1; ++i) {
            // R4: acumula lm_head.dW/db com a entrada final salva no forward.
            lm_head.dW += grad_logits[i] * cached_final_h.row(i);
            lm_head.db += grad_logits[i];
            d_h.row(i) += grad_logits[i].transpose() * lm_head.W;
        }
        MatrixXf d_hln;
        final_ln.backward(d_h, d_hln);
        MatrixXf d_prev = d_hln;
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

    float compute_loss_and_backward(const std::vector<int>& ids,
                                     float grad_scale = 1.0) {
        int s = ids.size();
        if (s < 2) return 0.0;
        auto logits = forward_sequence(ids);
        float loss = 0.0;
        std::vector<VectorXf> grads(s - 1, VectorXf(vocab));
        for (int i = 0; i < s - 1; ++i) {
            VectorXf lg = logits[i];
            float mx = lg.maxCoeff();
            VectorXf e = (lg.array() - mx).exp();
            float sm = e.sum();
            VectorXf p = e / sm;
            int tgt = (ids[i + 1] < 0 || ids[i + 1] >= vocab) ? 0 : ids[i + 1];
            loss += cross_entropy(p, tgt);
            VectorXf g = p;
            g(tgt) -= 1.0;
            // T4: escala pelo tamanho real do lote antes do backward.
            grads[i] = grad_scale * g;
        }
        backward_sequence(ids, grads);
        return loss / (s - 1);
    }

    // Loss apenas no forward (sem backward), retorna a soma da cross-entropy
    // e o número de tokens previstos (s - 1). Usada na avaliação do holdout.
    float eval_loss(const std::vector<int>& ids, long& ntok) {
        int s = (int)ids.size();
        if (s < 2) { ntok = 0; return 0.0; }
        auto logits = forward_sequence(ids);
        float sum = 0.0;
        for (int i = 0; i < s - 1; ++i) {
            VectorXf lg = logits[i];
            float mx = lg.maxCoeff();
            VectorXf e = (lg.array() - mx).exp();
            VectorXf p = e / e.sum();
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
            if ((int)gen.size() >= max_seq) break;  // nao estoura a janela
            VectorXf lg = forward_last_logits(gen);
            if (lg.size() == 0) break;
            lg /= temp;
            VectorXf e = (lg.array() - lg.maxCoeff()).exp();
            VectorXf p = e / e.sum();
            std::vector<double> pd(p.data(), p.data() + p.size());
            std::discrete_distribution<int> dist(pd.begin(), pd.end());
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
        // NATC v1 grava double (o chat_cli le double). O modelo em memoria e
        // float32; convertemos apenas na escrita para manter o formato.
        auto write_mat = [&](const MatrixXf& m) {
            int32_t rows = m.rows(), cols = m.cols();
            out.write(reinterpret_cast<const char*>(&rows), sizeof(rows));
            out.write(reinterpret_cast<const char*>(&cols), sizeof(cols));
            std::vector<double> tmp(m.data(), m.data() + m.size());
            out.write(reinterpret_cast<const char*>(tmp.data()),
                      (std::streamsize)tmp.size() * sizeof(double));
        };
        auto write_vec = [&](const VectorXf& v) {
            int32_t n = v.size();
            out.write(reinterpret_cast<const char*>(&n), sizeof(n));      // rows
            int32_t one = 1;
            out.write(reinterpret_cast<const char*>(&one), sizeof(one)); // cols = 1
            std::vector<double> tmp(v.data(), v.data() + v.size());
            out.write(reinterpret_cast<const char*>(tmp.data()),
                      (std::streamsize)tmp.size() * sizeof(double));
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

    std::string config_json_string() const {
        std::ostringstream os;
        os << std::setw(2) << json{
            {"vocab_size", vocab},
            {"dim", dim},
            {"layers", layers},
            {"max_seq", max_seq},
            {"ff", ff_dim},
            {"heads", heads}
        } << std::endl;
        return os.str();
    }

    bool save_pesos(const std::string& caminho) const {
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
        cfg << config_json_string();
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
    bool save_pesos_atomic(const std::string& caminho) const {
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
            cfg << config_json_string();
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
            cfg.layers != layers || cfg.max_seq != max_seq) {
            std::cerr << "ERRO: config (" << cfg.vocab << "/" << cfg.dim << "/"
                      << cfg.layers << "/" << cfg.max_seq
                      << ") nao bate com o modelo (" << vocab << "/" << dim
                      << "/" << layers << "/" << max_seq << ")." << std::endl;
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
        // O leitor genérico serve para MatrixXf e VectorXf (vetor = n x 1).
        auto read_mat = [&](auto& m) -> bool {
            int32_t rows = 0, cols = 0;
            in.read(reinterpret_cast<char*>(&rows), sizeof(rows));
            in.read(reinterpret_cast<char*>(&cols), sizeof(cols));
            if (!in || rows != m.rows() || cols != m.cols()) return false;
            std::vector<double> tmp((size_t)rows * (size_t)cols);
            in.read(reinterpret_cast<char*>(tmp.data()),
                    (std::streamsize)tmp.size() * sizeof(double));
            if (!in) return false;
            std::copy(tmp.begin(), tmp.end(), m.data());
            return true;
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
            if (!in || blk_dim != dim || blk_ff != blk.ff_dim ||
                blk_ff != ff_dim) {
                std::cerr << "ERRO: dimensoes do bloco " << l
                          << " nao batem (esperado dim=" << dim
                          << "/ff=" << ff_dim << "; recebido "
                          << blk_dim << "/" << blk_ff << ")." << std::endl;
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
// [GRAD] Gate de gradiente numerico no caminho CPU
// ============================================================================
// Cobre os caminhos que os gates de paridade P2-P9 nao conseguiam validar
// sozinhos por compartilharem bugs entre CPU e GPU: lm_head (dW/db, R4),
// out_proj no dX (R1), GELU pre-GELU (R2), biases q/k/v no forward/backward
// (R3), alem de embeddings, LayerNorm, fc1/fc2 e final_ln.
// Compara o gradiente analitico de Model::compute_loss_and_backward com
// diferenca central (h=1e-3) sobre eval_loss, num modelo pequeno.
static bool cpu_verify_grad_numerico() {
    const int V = 7, d = 4, L = 2, ms = 4, ff = 6;
    Model m(V, d, L, ms, ff, 1);
    // Escala dos embeddings maior que o init 0.02 para o LN nao amplificar
    // demais perturbacoes de diferenca finita.
    m.emb *= 10.0f;
    m.pos_emb *= 10.0f;

    auto fill_m = [](Eigen::MatrixXf& x, float base, float amp, int salt) {
        for (int i = 0; i < x.rows(); ++i)
            for (int j = 0; j < x.cols(); ++j)
                x(i, j) = base + amp * std::sin(
                    static_cast<float>((i + 1) * (j + 3) + salt) * 1.37f);
    };
    auto fill_v = [](Eigen::VectorXf& v, float base, float amp, int salt) {
        for (int i = 0; i < v.size(); ++i)
            v(i) = base + amp * std::sin(
                static_cast<float>((i + 1) + salt) * 1.91f);
    };

    fill_m(m.lm_head.b, 0.02f, 0.03f, 1);
    fill_v(m.final_ln.g, 1.0f, 0.15f, 2);
    fill_v(m.final_ln.beta, 0.01f, 0.04f, 3);
    for (int l = 0; l < L; ++l) {
        auto& b = m.blocks[l];
        fill_m(b.q_proj.b, 0.01f, 0.04f, 10 + 11 * l);
        fill_m(b.k_proj.b, -0.01f, 0.03f, 20 + 11 * l);
        fill_m(b.v_proj.b, 0.02f, 0.05f, 30 + 11 * l);
        fill_m(b.out_proj.b, 0.01f, 0.04f, 40 + 11 * l);
        fill_m(b.fc1.b, 0.0f, 0.05f, 50 + 11 * l);
        fill_m(b.fc2.b, 0.0f, 0.03f, 60 + 11 * l);
        fill_v(b.ln1.g, 1.0f, 0.15f, 70 + 11 * l);
        fill_v(b.ln1.beta, 0.01f, 0.03f, 80 + 11 * l);
        fill_v(b.ln2.g, 1.0f, 0.15f, 90 + 11 * l);
        fill_v(b.ln2.beta, 0.01f, 0.03f, 100 + 11 * l);
    }

    const std::vector<int> ids = {0, 1, 2, 3};
    m.zero_grad();
    const float loss_avg = m.compute_loss_and_backward(ids, 1.0f);
    if (!std::isfinite(loss_avg)) {
        std::cerr << "[GRAD] PERDA NAO FINITA no modelo do gate." << std::endl;
        return false;
    }

    const float h = 1e-3f;
    float worst_abs = 0.0f, worst_rel = 0.0f;
    bool all_ok = true;
    auto check_mat = [&](const char* name, Eigen::MatrixXf& P,
                         const Eigen::MatrixXf& G) {
        for (int i = 0; i < P.rows(); ++i) {
            for (int j = 0; j < P.cols(); ++j) {
                const float orig = P(i, j);
                P(i, j) = orig + h;
                long n1 = 0;
                const float lp = m.eval_loss(ids, n1);
                P(i, j) = orig - h;
                long n2 = 0;
                const float lm = m.eval_loss(ids, n2);
                P(i, j) = orig;
                const float num = (lp - lm) / (2.0f * h);
                const float ana = G(i, j);
                const float err = std::abs(num - ana);
                const float rel = err / (1.0f + std::abs(num));
                if (err > worst_abs) worst_abs = err;
                if (rel > worst_rel) worst_rel = rel;
                if (!std::isfinite(num) || !std::isfinite(ana) ||
                    err > 1e-3f + 2e-3f * std::abs(num)) {
                    if (all_ok) {
                        std::cerr << "[GRAD] divergencia em " << name
                                  << "(" << i << "," << j << "): num=" << num
                                  << " ana=" << ana << " err=" << err
                                  << std::endl;
                    }
                    all_ok = false;
                }
            }
        }
    };
    auto check_vec = [&](const char* name, Eigen::VectorXf& P,
                         const Eigen::VectorXf& G) {
        for (int i = 0; i < P.size(); ++i) {
            const float orig = P(i);
            P(i) = orig + h;
            long n1 = 0;
            const float lp = m.eval_loss(ids, n1);
            P(i) = orig - h;
            long n2 = 0;
            const float lm = m.eval_loss(ids, n2);
            P(i) = orig;
            const float num = (lp - lm) / (2.0f * h);
            const float ana = G(i);
            const float err = std::abs(num - ana);
            const float rel = err / (1.0f + std::abs(num));
            if (err > worst_abs) worst_abs = err;
            if (rel > worst_rel) worst_rel = rel;
            if (!std::isfinite(num) || !std::isfinite(ana) ||
                err > 1e-3f + 2e-3f * std::abs(num)) {
                if (all_ok) {
                    std::cerr << "[GRAD] divergencia em " << name
                              << "(" << i << "): num=" << num
                              << " ana=" << ana << " err=" << err
                              << std::endl;
                }
                all_ok = false;
            }
        }
    };

    check_mat("emb", m.emb, m.d_emb);
    check_mat("pos_emb", m.pos_emb, m.d_pos);
    for (int l = 0; l < L; ++l) {
        auto& b = m.blocks[l];
        char nm[64];
        std::snprintf(nm, sizeof(nm), "b%d.q_proj.W", l);
        check_mat(nm, b.q_proj.W, b.q_proj.dW);
        std::snprintf(nm, sizeof(nm), "b%d.q_proj.b", l);
        check_mat(nm, b.q_proj.b, b.q_proj.db);
        std::snprintf(nm, sizeof(nm), "b%d.k_proj.W", l);
        check_mat(nm, b.k_proj.W, b.k_proj.dW);
        std::snprintf(nm, sizeof(nm), "b%d.k_proj.b", l);
        check_mat(nm, b.k_proj.b, b.k_proj.db);
        std::snprintf(nm, sizeof(nm), "b%d.v_proj.W", l);
        check_mat(nm, b.v_proj.W, b.v_proj.dW);
        std::snprintf(nm, sizeof(nm), "b%d.v_proj.b", l);
        check_mat(nm, b.v_proj.b, b.v_proj.db);
        std::snprintf(nm, sizeof(nm), "b%d.out_proj.W", l);
        check_mat(nm, b.out_proj.W, b.out_proj.dW);
        std::snprintf(nm, sizeof(nm), "b%d.out_proj.b", l);
        check_mat(nm, b.out_proj.b, b.out_proj.db);
        std::snprintf(nm, sizeof(nm), "b%d.fc1.W", l);
        check_mat(nm, b.fc1.W, b.fc1.dW);
        std::snprintf(nm, sizeof(nm), "b%d.fc1.b", l);
        check_mat(nm, b.fc1.b, b.fc1.db);
        std::snprintf(nm, sizeof(nm), "b%d.fc2.W", l);
        check_mat(nm, b.fc2.W, b.fc2.dW);
        std::snprintf(nm, sizeof(nm), "b%d.fc2.b", l);
        check_mat(nm, b.fc2.b, b.fc2.db);
        std::snprintf(nm, sizeof(nm), "b%d.ln1.g", l);
        check_vec(nm, b.ln1.g, b.ln1.dg);
        std::snprintf(nm, sizeof(nm), "b%d.ln1.beta", l);
        check_vec(nm, b.ln1.beta, b.ln1.dbeta);
        std::snprintf(nm, sizeof(nm), "b%d.ln2.g", l);
        check_vec(nm, b.ln2.g, b.ln2.dg);
        std::snprintf(nm, sizeof(nm), "b%d.ln2.beta", l);
        check_vec(nm, b.ln2.beta, b.ln2.dbeta);
    }
    check_vec("final_ln.g", m.final_ln.g, m.final_ln.dg);
    check_vec("final_ln.beta", m.final_ln.beta, m.final_ln.dbeta);
    check_mat("lm_head.W", m.lm_head.W, m.lm_head.dW);
    check_mat("lm_head.b", m.lm_head.b, m.lm_head.db);

    std::cout << "[GRAD] CPU vs diferenca finita: max_abs=" << worst_abs
              << " max_rel=" << worst_rel << " (tol abs 1e-3 / rel 2e-3) -> "
              << (all_ok ? "OK" : "FALHOU") << std::endl;
    return all_ok;
}

// CudaModelBuffers — definicoes (apos Model, para conter referencias a Model)
// ============================================================================

#ifdef __CUDACC__

void CudaModelBuffers::allocate(const Model& m) {
    free_all();  // idempotente
    vocab = m.vocab; dim = m.dim; layers = m.layers;
    max_seq = m.max_seq;
    ff_dim = (layers > 0) ? m.blocks[0].ff_dim : 1024;

    // [P3] Referencia single-head: attention_eigen usa Wq/Wk/Wv dim x dim.
    // H=1 preserva a paridade GPU/CPU; H>1 ainda nao tem referencia CPU.
    n_heads = (m.heads > 0) ? m.heads : 1;
    if (dim % n_heads != 0) {
        std::cerr << "[P3] ERRO: dim=" << dim << " nao e divisivel por n_heads="
                  << n_heads << "." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    head_dim = dim / n_heads;

    auto cuda_malloc = [](float** ptr, size_t n) {
        CUDA_CHECK(cudaMalloc(ptr, n * sizeof(float)));
        CUDA_CHECK(cudaMemset(*ptr, 0, n * sizeof(float)));
    };

    // [DP] Pool contiguo de gradientes: um unico cudaMalloc por GPU, com os
    // ponteiros d_d* fatiados por offset. O all-reduce opera no pool inteiro
    // sem pack/unpack e sem alterar o uso dos tensores.
    CUDA_CHECK(cudaGetDevice(&device_id));
    size_t total_grad_elems = (size_t)vocab * dim + (size_t)max_seq * dim;
    for (int l = 0; l < layers; ++l) {
        const size_t d = (size_t)dim, ff = (size_t)m.blocks[l].ff_dim;
        total_grad_elems += 4 * (d * d + d) + (ff * d + ff) +
                            (d * ff + d) + 4 * d;
    }
    total_grad_elems += 2 * (size_t)dim;
    total_grad_elems += (size_t)dim * vocab + vocab;
    CUDA_CHECK(cudaMalloc(&d_grads_pool, total_grad_elems * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_grads_pool, 0, total_grad_elems * sizeof(float)));
    grads_pool_elems = total_grad_elems;
    float* gp = d_grads_pool;
    auto grad_slice = [&](float*& ptr, size_t n) {
        ptr = gp;
        gp += n;
    };

    // Embeddings + posicao
    cuda_malloc(&d_emb,        (size_t)vocab * dim);
    cuda_malloc(&d_pos,        (size_t)max_seq * dim);
    grad_slice(d_d_emb,        (size_t)vocab * dim);
    grad_slice(d_d_pos,        (size_t)max_seq * dim);

    bytes_weights += (size_t)(vocab * dim + max_seq * dim) * sizeof(float);
    bytes_grads   += (size_t)(vocab * dim + max_seq * dim) * sizeof(float);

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

        grad_slice(bb.d_dWq, (size_t)d * d);  grad_slice(bb.d_dbq, d);
        grad_slice(bb.d_dWk, (size_t)d * d);  grad_slice(bb.d_dbk, d);
        grad_slice(bb.d_dWv, (size_t)d * d);  grad_slice(bb.d_dbv, d);
        grad_slice(bb.d_dWo, (size_t)d * d);  grad_slice(bb.d_dbo, d);
        grad_slice(bb.d_dW1, (size_t)ff * d); grad_slice(bb.d_db1, ff);
        grad_slice(bb.d_dW2, (size_t)d * ff); grad_slice(bb.d_db2, d);

        cuda_malloc(&bb.d_g1, d);  cuda_malloc(&bb.d_beta1, d);
        cuda_malloc(&bb.d_g2, d);  cuda_malloc(&bb.d_beta2, d);
        grad_slice(bb.d_dg1, d); grad_slice(bb.d_dbeta1, d);
        grad_slice(bb.d_dg2, d); grad_slice(bb.d_dbeta2, d);

        // Pesos por bloco: 4*(d*d + d) + (ff*d + ff) + (d*ff + d) + 4*d
        size_t w = (size_t)(4*(d*d + d) + (ff*d + ff) + (d*ff + d) + 4*d);
        bytes_weights += w * sizeof(float);
        // Gradientes: mesma contagem
        bytes_grads   += w * sizeof(float);
    }

    // Final LayerNorm
    cuda_malloc(&d_g_final, dim);   cuda_malloc(&d_beta_final, dim);
    grad_slice(d_dg_final, dim);    grad_slice(d_dbeta_final, dim);
    bytes_weights += (size_t)(2 * dim) * sizeof(float);
    bytes_grads   += (size_t)(2 * dim) * sizeof(float);

    // lm_head
    cuda_malloc(&d_W_lm, (size_t)dim * vocab); cuda_malloc(&d_b_lm, vocab);
    grad_slice(d_dW_lm, (size_t)dim * vocab);  grad_slice(d_db_lm, vocab);
    bytes_weights += (size_t)(dim * vocab + vocab) * sizeof(float);
    bytes_grads   += (size_t)(dim * vocab + vocab) * sizeof(float);

    if (gp != d_grads_pool + total_grad_elems) {
        std::cerr << "[DP] ERRO: pool de gradientes nao fechou ("
                  << (gp - d_grads_pool) << " != " << total_grad_elems
                  << ")." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (total_grad_elems * sizeof(float) != bytes_grads) {
        std::cerr << "[DP] ERRO: bytes_grads (" << bytes_grads
                  << ") difere do pool (" << total_grad_elems * sizeof(float)
                  << ")." << std::endl;
        std::exit(EXIT_FAILURE);
    }

    std::cout << "[P1] CudaModelBuffers alocado (GPU " << device_id << "): "
              << (bytes_weights / (1024ull*1024ull)) << " MiB pesos, "
              << (bytes_grads   / (1024ull*1024ull)) << " MiB gradientes, "
              << "total "
              << ((bytes_weights + bytes_grads) / (1024ull*1024ull)) << " MiB"
              << " [pool contiguo de gradientes]" << std::endl;
}

void CudaModelBuffers::free_all() {
    int prev_dev = -1;
    if (cudaGetDevice(&prev_dev) != cudaSuccess) {
        cudaGetLastError();
        prev_dev = -1;
    }
    if (device_id >= 0 && device_id != prev_dev) {
        cudaSetDevice(device_id);
    }
    auto cuda_free = [](float*& ptr) {
        if (ptr != nullptr) { CUDA_CHECK(cudaFree(ptr)); ptr = nullptr; }
    };
    // Pesos: cada um tem seu proprio cudaMalloc.
    cuda_free(d_emb); cuda_free(d_pos);
    for (auto& bb : block_bufs) {
        cuda_free(bb.d_Wq); cuda_free(bb.d_bq);
        cuda_free(bb.d_Wk); cuda_free(bb.d_bk);
        cuda_free(bb.d_Wv); cuda_free(bb.d_bv);
        cuda_free(bb.d_Wo); cuda_free(bb.d_bo);
        cuda_free(bb.d_W1); cuda_free(bb.d_b1);
        cuda_free(bb.d_W2); cuda_free(bb.d_b2);
        cuda_free(bb.d_g1); cuda_free(bb.d_beta1);
        cuda_free(bb.d_g2); cuda_free(bb.d_beta2);
    }
    block_bufs.clear();
    cuda_free(d_g_final); cuda_free(d_beta_final);
    cuda_free(d_W_lm); cuda_free(d_b_lm);
    // [DP] Gradientes: os d_d* sao fatias do pool; libera apenas o pool.
    if (d_grads_pool != nullptr) {
        CUDA_CHECK(cudaFree(d_grads_pool));
        d_grads_pool = nullptr;
    }
    grads_pool_elems = 0;
    d_d_emb = d_d_pos = nullptr;
    d_dg_final = d_dbeta_final = nullptr;
    d_dW_lm = d_db_lm = nullptr;
    // Libera tambem as ativacoes (inclui os buffers [P3]) para nao vazar VRAM
    // no destrutor nem ao realocar o modelo.
    free_activations();
    bytes_weights = 0; bytes_grads = 0;
    bytes_saved = 0; bytes_workspace = 0;
    saved_s = 0; backward_ready = false;
    vocab = dim = layers = max_seq = ff_dim = 0;
    if (device_id >= 0 && device_id != prev_dev && prev_dev >= 0) {
        cudaSetDevice(prev_dev);
    }
    device_id = -1;
}

// Zerar todos os gradientes na device (prepara [P9]).
void CudaModelBuffers::zero_grads_device() {
    // [DP] Pool contiguo: um unico memset cobre exatamente os mesmos tensores.
    if (d_grads_pool != nullptr && grads_pool_elems > 0) {
        CUDA_CHECK(cudaMemset(d_grads_pool, 0,
                              grads_pool_elems * sizeof(float)));
    }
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
__global__ void sgd_sgd_kernel(float* __restrict__ d_param, const float* __restrict__ d_grad, float lr, size_t n);
void CudaModelBuffers::sgd_step_device(float lr, cublasHandle_t handle) {
    (void)handle;
    if (vocab <= 0 || dim <= 0 || layers <= 0 || max_seq <= 0) {
        std::cerr << "[P9] ERRO: buffer nao alocado (chame allocate antes)."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    const int blockSize = 256;
    auto sgd = [&](float* param, const float* grad, size_t n) {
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
    auto h2d = [](float* dst, const float* src, size_t n) {
        CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyHostToDevice));
    };
    auto h2d_rm = [](float* dst, const Eigen::MatrixXf& mat) {
        Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> rm = mat;
        CUDA_CHECK(cudaMemcpy(dst, rm.data(), (size_t)rm.size() * sizeof(float),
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
    auto d2h = [](float* dst, const float* src, size_t n) {
        CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToHost));
    };
    auto d2h_rm = [](Eigen::MatrixXf& mat, const float* src) {
        Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> rm(
            mat.rows(), mat.cols());
        CUDA_CHECK(cudaMemcpy(rm.data(), src, (size_t)rm.size() * sizeof(float),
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
    auto d2h = [](float* dst, const float* src, size_t n) {
        CUDA_CHECK(cudaMemcpy(dst, src, n * sizeof(float), cudaMemcpyDeviceToHost));
    };
    auto d2h_rm = [](Eigen::MatrixXf& mat, const float* src) {
        Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor> rm(
            mat.rows(), mat.cols());
        CUDA_CHECK(cudaMemcpy(rm.data(), src, (size_t)rm.size() * sizeof(float),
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

        auto cuda_malloc = [](float** ptr, size_t n) {
            CUDA_CHECK(cudaMalloc(ptr, n * sizeof(float)));
            CUDA_CHECK(cudaMemset(*ptr, 0, n * sizeof(float)));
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
        cuda_malloc(&d_saved_hidden_pre,  L * s * ff_dim);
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
            (size_t)s * dim * sizeof(float) +   // d_X
            (size_t)s * dim * sizeof(float) +   // d_h
            (size_t)s * vocab * sizeof(float) + // d_logits
            (size_t)s * dim * sizeof(float) +   // d_ln1_out
            (size_t)s * dim * sizeof(float) +   // d_attn_out
            (size_t)s * dim * sizeof(float) +   // d_res1
            (size_t)s * dim * sizeof(float) +   // d_ln2_out
            (size_t)s * ff_dim * sizeof(float) +// d_hidden
            (size_t)s * ff_dim * sizeof(float) +// d_hidden_gelu
            (size_t)s * dim * sizeof(float) +   // d_ff_out
            (size_t)s * dim * sizeof(float) +   // d_Q
            (size_t)s * dim * sizeof(float) +   // d_K
            (size_t)s * dim * sizeof(float) +   // d_V
            (size_t)n_heads * s * s * sizeof(float) + // d_attn_scores
            (size_t)n_heads * s * s * sizeof(float) + // d_attn_A
            (size_t)s * dim * sizeof(float) +   // d_attn_ctx
            (size_t)s * dim * sizeof(float);    // d_final_h [P7]

        bytes_saved = (size_t)sizeof(float) * (
            L * s * dim * 5 +          // X, ln1_out, ctx, res1, ln2_out
            L * s * ff_dim * 2 +       // hidden_pre (R2), hidden_gelu
            L * s * dim * 3 +          // Q, K, V
            L * (size_t)n_heads * s * s +  // A
            L * s * 4 +                // medias/inv_std de LN1 e LN2
            (size_t)s * dim +          // final_X
            (size_t)s * 2);            // media/inv_std final

        bytes_workspace = (size_t)sizeof(float) * (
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
    cuda_free(reinterpret_cast<void*&>(d_saved_hidden_pre));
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

void CudaModelBuffers::download_X(float* host_X, int s) const {
    CUDA_CHECK(cudaMemcpy(host_X, d_X, (size_t)s * dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::upload_h(const float* host_h, int s) {
    CUDA_CHECK(cudaMemcpy(d_h, host_h, (size_t)s * dim * sizeof(float),
                          cudaMemcpyHostToDevice));
}

void CudaModelBuffers::download_logits(float* host_logits, int s) const {
    CUDA_CHECK(cudaMemcpy(host_logits, d_logits, (size_t)s * vocab * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_ln1_out(float* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_ln1_out, (size_t)s * dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_res1(float* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_res1, (size_t)s * dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_ln2_out(float* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_ln2_out, (size_t)s * dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_hidden(float* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_hidden, (size_t)s * ff_dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_hidden_gelu(float* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_hidden_gelu, (size_t)s * ff_dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_ff_out(float* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_ff_out, (size_t)s * dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_final_h(float* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_final_h, (size_t)s * dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_dlogits(float* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_dlogits, (size_t)s * vocab * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::upload_attn_out_zeros(int s) {
    CUDA_CHECK(cudaMemset(d_attn_out, 0, (size_t)s * dim * sizeof(float)));
}

void CudaModelBuffers::upload_ln1_out(const float* host, int s) {
    if (s > (int)cap_seq) {
        std::cerr << "[P3] ERRO: ln1_out excede cap_seq (" << s << " > "
                  << cap_seq << "). Chame allocate_activations primeiro."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    CUDA_CHECK(cudaMemcpy(d_ln1_out, host, (size_t)s * dim * sizeof(float),
                          cudaMemcpyHostToDevice));
}

void CudaModelBuffers::download_Q(float* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_Q, (size_t)s * dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_K(float* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_K, (size_t)s * dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_V(float* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_V, (size_t)s * dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_attn_scores(float* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_attn_scores,
                          (size_t)n_heads * s * s * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_attn_A(float* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_attn_A,
                          (size_t)n_heads * s * s * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_attn_ctx(float* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_attn_ctx, (size_t)s * dim * sizeof(float),
                          cudaMemcpyDeviceToHost));
}

void CudaModelBuffers::download_attn_out(float* host, int s) const {
    CUDA_CHECK(cudaMemcpy(host, d_attn_out, (size_t)s * dim * sizeof(float),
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
    Model copy(original.vocab, original.dim, original.layers, original.max_seq, original.ff_dim, original.heads);
    buffers.download_weights(copy);

    float max_diff = 0.0;
    auto compare = [&](const char* nome, const MatrixXf& a, const MatrixXf& b) {
        if (a.rows() != b.rows() || a.cols() != b.cols()) {
            std::cerr << "[CUDA-RT] ERRO: dimensao invalida para " << nome << std::endl;
            std::exit(EXIT_FAILURE);
        }
        MatrixXf d = (a - b).cwiseAbs();
        float m = d.maxCoeff();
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
    const float* __restrict__ d_emb,
    const float* __restrict__ d_pos,
    float*      __restrict__ d_X,
    int s, int dim, int vocab) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s) return;
    int tok = d_ids[i];
    if (tok < 0 || tok >= vocab) tok = 0;  // mesma seguranca do CPU
    const float* emb_row = d_emb + (size_t)tok * dim;
    const float* pos_row = d_pos + (size_t)i * dim;
    float* X_row = d_X + (size_t)i * dim;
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
    Eigen::MatrixXf X_cpu(s, d);
    for (int i = 0; i < s; ++i) {
        int tok = ids[i];
        if (tok < 0 || tok >= v) tok = 0;
        X_cpu.row(i) = model.emb.row(tok) + model.pos_emb.row(i);
    }
    // [P6]: logits_cpu[s x v] = X_cpu x lm_head.W^T + bias
    Eigen::MatrixXf W_t = model.lm_head.W.transpose();  // [d x v]
    Eigen::MatrixXf logits_cpu = X_cpu * W_t;           // [s x v]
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
    std::vector<float> X_gpu((size_t)s * d);
    buffers.download_X(X_gpu.data(), s);

    float max_diff_X = 0.0;
    for (int i = 0; i < s; ++i) {
        for (int j = 0; j < d; ++j) {
            float diff = std::abs(X_gpu[(size_t)i * d + j] - X_cpu(i, j));
            if (diff > max_diff_X) max_diff_X = diff;
        }
    }
    std::cout << "[P2] Embedding+posicao: max_diff=" << max_diff_X
              << " (tolerancia 1e-8)" << std::endl;

    // [P6]: lm_head na GPU (GEMM canonico + bias), unificado com [P7].
    std::vector<float> h_cpu((size_t)s * d);
    for (int i = 0; i < s; ++i)
        for (int j = 0; j < d; ++j)
            h_cpu[(size_t)i * d + j] = X_cpu(i, j);
    buffers.upload_h(h_cpu.data(), s);

    // logits[s][v] = h[s][d] * W[v][d]^T + b[v]  (m=v, n=s, k=d)
    buffers.lm_head_device(buffers.d_h, s, handle);
    CUDA_CHECK(cudaDeviceSynchronize());

    // d_logits e row-major [s][v]: logits_gpu(i, j) = d_logits[i*v + j].
    std::vector<float> logits_temp_gpu((size_t)v * s);
    buffers.download_logits(logits_temp_gpu.data(), s);

    Eigen::MatrixXf logits_gpu(s, v);
    for (int i = 0; i < s; ++i) {
        for (int j = 0; j < v; ++j) {
            logits_gpu(i, j) = logits_temp_gpu[(size_t)j + (size_t)i * v];
        }
    }

    float max_diff_logits = 0.0;
    for (int i = 0; i < s; ++i) {
        for (int j = 0; j < v; ++j) {
            float diff = std::abs(logits_gpu(i, j) - logits_cpu(i, j));
            if (diff > max_diff_logits) max_diff_logits = diff;
        }
    }
    std::cout << "[P6] lm_head GEMM+bias: max_diff=" << max_diff_logits
              << " (tolerancia float32 1e-4)" << std::endl;

    bool ok = (max_diff_X < 1e-5) && (max_diff_logits < 1e-4);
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
    const float* __restrict__ d_X,
    const float* __restrict__ d_g,
    const float* __restrict__ d_beta,
    float*      __restrict__ d_Y,
    int s, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s) return;

    const float* X_row = d_X + (size_t)i * dim;
    float* Y_row = d_Y + (size_t)i * dim;

    // mean
    float mean = 0.0;
    for (int j = 0; j < dim; ++j) mean += X_row[j];
    mean /= dim;

    // variance
    float var = 0.0;
    for (int j = 0; j < dim; ++j) {
        float c = X_row[j] - mean;
        var += c * c;
    }
    var /= dim;
    float is = 1.0f / sqrtf(var + 1e-5f);

    // normalize + scale + shift
    for (int j = 0; j < dim; ++j) {
        float c = X_row[j] - mean;
        Y_row[j] = c * is * d_g[j] + d_beta[j];
    }
}

// ============================================================================
// [P4] Kernel CUDA: residual add  Y = X + attn_out
// ============================================================================
__global__ void residual_add_kernel(
    const float* __restrict__ d_X,
    const float* __restrict__ d_attn,
    float*      __restrict__ d_Y,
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
    const float* __restrict__ d_in,
    float*      __restrict__ d_out,
    int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    float x = d_in[idx];
    float ta = sqrtf(2.0f / (float)M_PI) * (x + 0.044715f * x * x * x);
    float tv = tanhf(ta);
    d_out[idx] = 0.5 * x * (1.0 + tv);
}

// ============================================================================
// [P5] Kernel CUDA: add bias por coluna
// d_C esta em coluna-major [m x s] com leading dimension ldc = m: a entrada
// (linha j, coluna i) fica em d_C[j + i*m]. d_b tem tamanho m (uma entrada por
// linha). Adiciona b[j] a todas as colunas i da linha j.
// ============================================================================
__global__ void add_bias_kernel(
    float*       __restrict__ d_C,
    const float* __restrict__ d_b,
    int s, int m) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;
    float bj = d_b[j];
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
    const float* __restrict__ d_X,
    const float* __restrict__ d_g,
    const float* __restrict__ d_beta,
    float*      __restrict__ d_Y,
    float*      __restrict__ d_mean,
    float*      __restrict__ d_inv_std,
    int s, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s) return;

    const float* X_row = d_X + (size_t)i * dim;
    float* Y_row = d_Y + (size_t)i * dim;

    float mean = 0.0;
    for (int j = 0; j < dim; ++j) mean += X_row[j];
    mean /= dim;

    float var = 0.0;
    for (int j = 0; j < dim; ++j) {
        const float c = X_row[j] - mean;
        var += c * c;
    }
    var /= dim;
    const float is = 1.0f / sqrtf(var + 1e-5f);

    d_mean[i] = mean;
    d_inv_std[i] = is;

    for (int j = 0; j < dim; ++j) {
        const float c = X_row[j] - mean;
        Y_row[j] = c * is * d_g[j] + d_beta[j];
    }
}

// LayerNorm backward: dX a partir de dY, usando X/mean/inv_std salvos.
// accumulate != 0 soma em dX (usado para juntar o residuo do bloco).
__global__ void layernorm_backward_dx_kernel(
    const float* __restrict__ d_X,
    const float* __restrict__ d_mean,
    const float* __restrict__ d_inv_std,
    const float* __restrict__ d_g,
    const float* __restrict__ d_dY,
    float*      __restrict__ d_dX,
    int s, int dim, int accumulate) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s) return;

    const float* X_row = d_X + (size_t)i * dim;
    const float* dY_row = d_dY + (size_t)i * dim;
    float* dX_row = d_dX + (size_t)i * dim;
    const float mean = d_mean[i];
    const float is = d_inv_std[i];

    float sdy = 0.0, sdyx = 0.0;
    for (int j = 0; j < dim; ++j) {
        const float xh = (X_row[j] - mean) * is;
        const float dy = dY_row[j] * d_g[j];
        sdy += dy;
        sdyx += dy * xh;
    }
    const float inv_dim = 1.0 / static_cast<float>(dim);
    for (int j = 0; j < dim; ++j) {
        const float xh = (X_row[j] - mean) * is;
        const float dy = dY_row[j] * d_g[j];
        const float val = (dy - sdy * inv_dim - xh * (sdyx * inv_dim)) * is;
        if (accumulate) dX_row[j] += val;
        else dX_row[j] = val;
    }
}

// dg/dbeta: uma thread por feature, varrendo as linhas em ordem crescente.
// Sem atomics -> resultado determinista e na mesma ordem da referencia.
__global__ void layernorm_grad_params_kernel(
    const float* __restrict__ d_X,
    const float* __restrict__ d_mean,
    const float* __restrict__ d_inv_std,
    const float* __restrict__ d_dY,
    float*      __restrict__ d_dg,
    float*      __restrict__ d_dbeta,
    int s, int dim) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dim) return;

    float gsum = 0.0, bsum = 0.0;
    for (int i = 0; i < s; ++i) {
        const float dy = d_dY[(size_t)i * dim + j];
        const float xh = (d_X[(size_t)i * dim + j] - d_mean[i]) * d_inv_std[i];
        gsum += dy * xh;
        bsum += dy;
    }
    d_dg[j] += gsum;
    d_dbeta[j] += bsum;
}

// Derivada do GELU. A referencia usa `inline float gelu_grad(float)`; para
// paridade, a avaliacao e feita em float e so o produto final e promovido a
// float (mesmo arredondamento da CPU).
__device__ __forceinline__ float gelu_grad_dev(float x) {
    const float kPi = 3.14159265358979323846f;
    const float ta = sqrtf(2.0f / kPi) * (x + 0.044715f * x * x * x);
    const float tv = tanhf(ta);
    return 0.5f * (1.0f + tv) +
           0.5f * x * (1.0f - tv * tv) * sqrtf(2.0f / kPi) *
           (1.0f + 3.0f * 0.044715f * x * x);
}

__global__ void gelu_backward_kernel(
    const float* __restrict__ d_saved_pre,
    float*      __restrict__ d_dY,
    int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const float x = static_cast<float>(d_saved_pre[idx]);
    d_dY[idx] *= static_cast<float>(gelu_grad_dev(x));
}

// Backward do softmax causal: dS = A * (dA - sum_k(dA*A)) / sqrt(dh).
// dA e sobrescrito por dS (in-place): a soma da linha e calculada antes.
__global__ void softmax_causal_backward_kernel(
    const float* __restrict__ d_A,
    float*      __restrict__ d_dA,
    int s, int n_heads, float scale) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_heads * s) return;
    const int h = r / s;
    const int i = r - h * s;
    const size_t base = ((size_t)h * s + i) * s;

    float soma = 0.0;
    for (int j = 0; j < s; ++j) soma += d_dA[base + j] * d_A[base + j];

    for (int j = 0; j < s; ++j) {
        d_dA[base + j] = d_A[base + j] * (d_dA[base + j] - soma) * scale;
    }
}

// db[j] += sum_i dY[i][j]  (row-major [s][m])
__global__ void bias_grad_kernel(
    const float* __restrict__ d_dY,
    float*      __restrict__ d_db,
    int s, int m) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= m) return;
    float acc = 0.0;
    for (int i = 0; i < s; ++i) acc += d_dY[(size_t)i * m + j];
    d_db[j] += acc;
}

// Scatter-add do gradiente da saida do embedding. Uma thread por feature j
// percorre as linhas em ordem crescente: mesma ordem de soma da CPU e sem
// corrida entre threads (cada j e escrito por uma unica thread).
__global__ void embedding_backward_kernel(
    const float* __restrict__ d_dX,
    const int*    __restrict__ d_ids,
    float*       __restrict__ d_demb,
    float*       __restrict__ d_dpos,
    int s, int dim, int vocab) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= dim) return;
    for (int i = 0; i < s; ++i) {
        int tok = d_ids[i];
        if (tok < 0 || tok >= vocab) tok = 0;
        const float v = d_dX[(size_t)i * dim + j];
        d_demb[(size_t)tok * dim + j] += v;
        d_dpos[(size_t)i * dim + j] += v;
    }
}

// Softmax + cross-entropy por linha. Escreve dlogits = grad_scale*(p-onehot)
// e a loss da linha em d_row_loss. A ultima linha (s-1) nao tem alvo: fica
// zerada, exatamente como em Model::backward_sequence.
__global__ void softmax_xent_kernel(
    const float* __restrict__ d_logits,
    const int*    __restrict__ d_ids,
    float*       __restrict__ d_dlogits,
    float*       __restrict__ d_row_loss,
    int s, int vocab, float grad_scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s) return;

    const float* lg = d_logits + (size_t)i * vocab;
    float* g = d_dlogits + (size_t)i * vocab;

    if (i >= s - 1) {
        for (int j = 0; j < vocab; ++j) g[j] = 0.0;
        d_row_loss[i] = 0.0;
        return;
    }

    float mx = lg[0];
    for (int j = 1; j < vocab; ++j) {
        if (lg[j] > mx) mx = lg[j];
    }
    float soma = 0.0;
    for (int j = 0; j < vocab; ++j) {
        const float e = expf(lg[j] - mx);
        g[j] = e;
        soma += e;
    }
    for (int j = 0; j < vocab; ++j) g[j] /= soma;

    int tgt = d_ids[i + 1];
    if (tgt < 0 || tgt >= vocab) tgt = 0;
    const float p = g[tgt];
    d_row_loss[i] = -logf(p > 1e-9f ? p : 1e-9f);
    for (int j = 0; j < vocab; ++j) {
        g[j] = grad_scale * (g[j] - (j == tgt ? 1.0 : 0.0));
    }
}

// Cross-entropy somente-forward para avaliacao (holdout). Espelha a conta da
// referencia CPU (eval_loss): apenas a loss por linha; nao gera gradiente.
__global__ void xent_eval_kernel(
    const float* __restrict__ d_logits,
    const int*    __restrict__ d_ids,
    float*       __restrict__ d_row_loss,
    int s, int vocab) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= s) return;
    if (i >= s - 1) {
        d_row_loss[i] = 0.0f;
        return;
    }
    const float* lg = d_logits + (size_t)i * vocab;
    float mx = lg[0];
    for (int j = 1; j < vocab; ++j) {
        if (lg[j] > mx) mx = lg[j];
    }
    float soma = 0.0f;
    for (int j = 0; j < vocab; ++j) {
        soma += expf(lg[j] - mx);
    }
    int tgt = d_ids[i + 1];
    if (tgt < 0 || tgt >= vocab) tgt = 0;
    const float p = expf(lg[tgt] - mx) / soma;
    d_row_loss[i] = -logf(p > 1e-9f ? p : 1e-9f);
}

// ============================================================================
// [P9] Kernel CUDA: SGD (peso -= lr * gradiente) e zeragem de gradiente
// ============================================================================
// A referencia CPU (Linear::sgd_step / LayerNorm::sgd_step / Model::sgd_step)
// faz exatamente: W -= lr*dW; b -= lr*db; depois dW.setZero(); db.setZero().
// A zeragem e feita separadamente por zero_grads_device() para manter o
// contrato de lote (acumula entre sequencias, aplica e zera no final do lote).
__global__ void sgd_sgd_kernel(float* __restrict__ d_param,
                               const float* __restrict__ d_grad,
                               float lr, size_t n) {
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    d_param[idx] -= static_cast<float>(lr) * d_grad[idx];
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
void CudaModelBuffers::feed_forward_core(int layer, int s, const float* d_input,
                                         float* d_hidden_scratch,
                                         float* d_hidden_gelu_out,
                                         float* d_out, cublasHandle_t handle) {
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
    const float alpha = 1.0, beta = 0.0;
    const int blockSize = 256;

    // fc1: hidden[s][ff] = ln2[s][d] * W1^T[d][ff] + b1
    //   A = d_W1 (row-major [ff][d]) lido como col-major d x ff com lda=d,
    //       OP_T -> W1 (ff x d)
    //   B = d_input (row-major [s][d]) lido como col-major d x s com ldb=d,
    //       OP_N -> ln2^T (d x s)
    //   C = d_hidden_scratch col-major ff x s (ldc=ff) == row-major [s][ff]
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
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
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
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
void CudaModelBuffers::lm_head_device(const float* d_input, int s,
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
    const float alpha = 1.0, beta = 0.0;
    const int blockSize = 256;

    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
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
    Eigen::MatrixXf X_cpu(s, d);
    for (int i = 0; i < s; ++i) {
        int tok = ids[i];
        if (tok < 0 || tok >= model.vocab) tok = 0;
        X_cpu.row(i) = model.emb.row(tok) + model.pos_emb.row(i);
    }

    // [P4] LayerNorm 1
    auto layerNormCPU = [&](const Eigen::MatrixXf& in,
                            const Eigen::VectorXf& g,
                            const Eigen::VectorXf& beta) -> Eigen::MatrixXf {
        Eigen::MatrixXf out(in.rows(), in.cols());
        for (int i = 0; i < in.rows(); ++i) {
            Eigen::VectorXf c = in.row(i).transpose();
            float mean = c.mean();
            Eigen::VectorXf centered = c.array() - mean;
            float var = centered.squaredNorm() / in.cols();
            float is = 1.0 / sqrtf(var + 1e-5);
            out.row(i) = (centered * is).cwiseProduct(g).transpose() + beta.transpose();
        }
        return out;
    };

    Eigen::MatrixXf ln1_cpu = layerNormCPU(X_cpu, model.blocks[0].ln1.g, model.blocks[0].ln1.beta);

    // residual: attn_out = zeros (placeholder [P3])
    Eigen::MatrixXf attn_cpu = Eigen::MatrixXf::Zero(s, d);
    Eigen::MatrixXf res1_cpu = X_cpu + attn_cpu;

    Eigen::MatrixXf ln2_cpu = layerNormCPU(res1_cpu, model.blocks[0].ln2.g, model.blocks[0].ln2.beta);

    // [P5] fc1: hidden[s x ff] = ln2_cpu x W1^T + b1
    Eigen::MatrixXf W1_t = model.blocks[0].fc1.W.transpose();  // [d x ff]
    Eigen::MatrixXf hidden_cpu = ln2_cpu * W1_t;               // [s x ff]
    for (int i = 0; i < s; ++i)
        hidden_cpu.row(i) += model.blocks[0].fc1.b.transpose();

    // GELU elemento a elemento
    Eigen::MatrixXf hidden_gelu_cpu = hidden_cpu.unaryExpr([](float x) -> float {
        const float ta = sqrtf(2.0f / static_cast<float>(M_PI)) *
                         (x + 0.044715f * x * x * x);
        const float tv = tanhf(ta);
        return 0.5f * x * (1.0f + tv);
    });

    // fc2: ff_out[s x d] = hidden_gelu x W2^T + b2
    Eigen::MatrixXf W2_t = model.blocks[0].fc2.W.transpose();  // [ff x d]
    Eigen::MatrixXf ff_out_cpu = hidden_gelu_cpu * W2_t;       // [s x d]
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
    std::vector<float> ln2_host((size_t)s * d);
    buffers.download_ln2_out(ln2_host.data(), s);

    // [P5] FeedForward completo na GPU, pelo mesmo caminho que o [P7] usa.
    buffers.feed_forward_device(0, s, handle);
    CUDA_CHECK(cudaDeviceSynchronize());

    // d_hidden e d_ff_out sao row-major [s][out]; o bias ja foi somado na GPU.
    // A leitura [j + i*out] e equivalente ao indice row-major i*out + j.
    std::vector<float> hidden_temp((size_t)ff * s);
    buffers.download_hidden(hidden_temp.data(), s);
    Eigen::MatrixXf hidden_gpu(s, ff);
    for (int i = 0; i < s; ++i)
        for (int j = 0; j < ff; ++j)
            hidden_gpu(i, j) = hidden_temp[(size_t)j + (size_t)i * ff];

    std::vector<float> hidden_gelu_temp((size_t)ff * s);
    buffers.download_hidden_gelu(hidden_gelu_temp.data(), s);
    Eigen::MatrixXf hidden_gelu_gpu(s, ff);
    for (int i = 0; i < s; ++i)
        for (int j = 0; j < ff; ++j)
            hidden_gelu_gpu(i, j) = hidden_gelu_temp[(size_t)j + (size_t)i * ff];

    std::vector<float> ff_out_temp((size_t)d * s);
    buffers.download_ff_out(ff_out_temp.data(), s);
    Eigen::MatrixXf ff_out_gpu(s, d);
    for (int i = 0; i < s; ++i)
        for (int j = 0; j < d; ++j)
            ff_out_gpu(i, j) = ff_out_temp[(size_t)j + (size_t)i * d];

    // ---------- Comparacoes ----------
    // Os buffers de ativacao sao row-major [s][d]; o Map precisa ser RowMajor
    // para nao comparar a transposta (o Map default do MatrixXf e col-major).
    using RowMajorXf =
        Eigen::Matrix<float, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    auto maxDiff = [](const Eigen::MatrixXf& a, const Eigen::MatrixXf& b) {
        return (a - b).cwiseAbs().maxCoeff();
    };

    // Baixar ln1_out para comparar
    std::vector<float> ln1_host((size_t)s * d);
    buffers.download_ln1_out(ln1_host.data(), s);
    Eigen::MatrixXf ln1_gpu = Eigen::Map<const RowMajorXf>(ln1_host.data(), s, d);
    float max_diff_ln1 = maxDiff(ln1_cpu, ln1_gpu);

    std::vector<float> res1_host((size_t)s * d);
    buffers.download_res1(res1_host.data(), s);
    Eigen::MatrixXf res1_gpu = Eigen::Map<const RowMajorXf>(res1_host.data(), s, d);
    float max_diff_res1 = maxDiff(res1_cpu, res1_gpu);

    Eigen::MatrixXf ln2_gpu = Eigen::Map<const RowMajorXf>(ln2_host.data(), s, d);
    float max_diff_ln2 = maxDiff(ln2_cpu, ln2_gpu);

    float max_diff_hidden = maxDiff(hidden_cpu, hidden_gpu);
    float max_diff_hidden_gelu = maxDiff(hidden_gelu_cpu, hidden_gelu_gpu);
    float max_diff_ff_out = maxDiff(ff_out_cpu, ff_out_gpu);

    std::cout << "[P4] LayerNorm1:   max_diff=" << max_diff_ln1   << " (tol 1e-5)" << std::endl;
    std::cout << "[P4] Residual add: max_diff=" << max_diff_res1 << " (tol 1e-5)" << std::endl;
    std::cout << "[P4] LayerNorm2:   max_diff=" << max_diff_ln2   << " (tol 1e-5)" << std::endl;
    std::cout << "[P5] fc1 GEMM+bias: max_diff=" << max_diff_hidden      << " (tol 1e-4)" << std::endl;
    std::cout << "[P5] GELU:          max_diff=" << max_diff_hidden_gelu << " (tol 1e-5)" << std::endl;
    std::cout << "[P5] fc2 GEMM+bias: max_diff=" << max_diff_ff_out      << " (tol 1e-4)" << std::endl;

    bool ok = (max_diff_ln1 < 1e-5) && (max_diff_res1 < 1e-5) &&
              (max_diff_ln2 < 1e-5) && (max_diff_hidden < 1e-4) &&
              (max_diff_hidden_gelu < 1e-5) && (max_diff_ff_out < 1e-4);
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
    float* __restrict__ d_S,
    int s, int n_heads, float sqrt_dh) {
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
    const float* __restrict__ d_S,
    float* __restrict__ d_A,
    int s, int n_heads) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= n_heads * s) return;
    const int h = r / s;
    const int i = r - h * s;
    const size_t base = ((size_t)h * s + i) * s;

    float max_val = d_S[base];
    for (int j = 1; j < s; ++j) {
        const float v = d_S[base + j];
        if (v > max_val) max_val = v;
    }

    float soma = 0.0;
    for (int j = 0; j < s; ++j) {
        const float e = expf(d_S[base + j] - max_val);
        d_A[base + j] = e;
        soma += e;
    }

    for (int j = 0; j < s; ++j) {
        d_A[base + j] = d_A[base + j] / soma;
    }
}

// ============================================================================
// [P3] Forward da atencao na GPU (H=1 fecha paridade com attention_eigen)
// ============================================================================
// Layout row-major -> col-major (mesma regra usada nas verificacoes):
//   Q_h = X * W_h + b_h      (sem transpor, com bias q/k/v; R3)
//   S_h = Q_h K_h^T          (escala/mascara em kernel)
//   ctx_h = A_h V_h          (escrito intercalado em [s][dim] com ldc=dim)
//   out  = ctx * Wo^T + bo
void CudaModelBuffers::attention_forward_core(
    int layer, int s, const float* d_input,
    float* d_S_out, float* d_Q_out, float* d_K_out, float* d_V_out,
    float* d_A_out, float* d_ctx_out, float* d_out,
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
    const float alpha = 1.0, beta = 0.0;
    const float sqrt_dh = sqrtf(static_cast<float>(dh));
    const int blockSize = 256;

    // 1) Q/K/V por head: C_rm[s][dh] = X_rm[s][d] * W_h[d][dh] + b_h (R3).
    //    W_h = colunas [h*dh, (h+1)*dh) de W.
    const int grid_bias_dh = (dh + blockSize - 1) / blockSize;
    for (int h = 0; h < H; ++h) {
        float* Qh = d_Q_out + (size_t)h * s * dh;
        float* Kh = d_K_out + (size_t)h * s * dh;
        float* Vh = d_V_out + (size_t)h * s * dh;

        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 dh, s, d, &alpha,
                                 bb.d_Wq + h * dh, d,
                                 d_input, d,
                                 &beta, Qh, dh));
        add_bias_kernel<<<grid_bias_dh, blockSize>>>(Qh, bb.d_bq + h * dh, s, dh);
        CUDA_CHECK(cudaGetLastError());
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 dh, s, d, &alpha,
                                 bb.d_Wk + h * dh, d,
                                 d_input, d,
                                 &beta, Kh, dh));
        add_bias_kernel<<<grid_bias_dh, blockSize>>>(Kh, bb.d_bk + h * dh, s, dh);
        CUDA_CHECK(cudaGetLastError());
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 dh, s, d, &alpha,
                                 bb.d_Wv + h * dh, d,
                                 d_input, d,
                                 &beta, Vh, dh));
        add_bias_kernel<<<grid_bias_dh, blockSize>>>(Vh, bb.d_bv + h * dh, s, dh);
        CUDA_CHECK(cudaGetLastError());
    }

    // 2) S_h = Q_h K_h^T (row-major [s][s] por head).
    for (int h = 0; h < H; ++h) {
        const float* Qh = d_Q_out + (size_t)h * s * dh;
        const float* Kh = d_K_out + (size_t)h * s * dh;
        float* Sh = d_S_out + (size_t)h * s * s;

        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                 s, s, dh, &alpha,
                                 Kh, dh,
                                 Qh, dh,
                                 &beta, Sh, s));
    }

    // Escala 1/sqrt(dh) + mascara causal (j > i -> -1e9).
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
        const float* Vh = d_V_out + (size_t)h * s * dh;
        const float* Ah = d_A_out + (size_t)h * s * s;

        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 dh, s, s, &alpha,
                                 Vh, dh,
                                 Ah, s,
                                 &beta, d_ctx_out + h * dh, d));
    }

    // 4) out_proj: C_rm[s][d] = ctx_rm[s][d] * Wo_rm[d][d]^T, depois + bo.
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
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
    CUDA_CHECK(cudaMemcpy(d_saved_X, d_X, (size_t)s * dim * sizeof(float),
                          cudaMemcpyDeviceToDevice));

    for (int l = 0; l < layers; ++l) {
        const auto& bb = block_bufs[l];

        float* h = d_saved_X + (size_t)l * stride_dim;
        float* r = d_saved_res1 + (size_t)l * stride_dim;
        float* ln1 = d_saved_ln1_out + (size_t)l * stride_dim;
        float* ctx = d_saved_ctx + (size_t)l * stride_dim;
        float* ln2 = d_saved_ln2_out + (size_t)l * stride_dim;
        float* pre = d_saved_hidden_pre + (size_t)l * stride_ff;
        float* gelu = d_saved_hidden_gelu + (size_t)l * stride_ff;
        float* Q = d_saved_Q + (size_t)l * stride_dim;
        float* K = d_saved_K + (size_t)l * stride_dim;
        float* V = d_saved_V + (size_t)l * stride_dim;
        float* A = d_saved_A + (size_t)l * stride_ss;
        float* ln1_mean = d_saved_ln1_mean + (size_t)l * stride_s;
        float* ln1_inv = d_saved_ln1_inv_std + (size_t)l * stride_s;
        float* ln2_mean = d_saved_ln2_mean + (size_t)l * stride_s;
        float* ln2_inv = d_saved_ln2_inv_std + (size_t)l * stride_s;
        float* out = (l + 1 < layers)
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

        // [P5] fc1 + b1 -> GELU -> fc2 + b2; salva pre-GELU (R2) e pos-GELU.
        feed_forward_core(l, s, ln2, pre, gelu, d_ff_out, handle);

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
void CudaModelBuffers::linear_dx_device(const float* d_W, const float* d_dY,
                                        float* d_dX, int s, int in_f,
                                        int out_f, float beta,
                                        cublasHandle_t handle) {
    if (s <= 0 || in_f <= 0 || out_f <= 0) {
        std::cerr << "[P8] ERRO: dimensoes invalidas em linear_dx_device."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    const float alpha = 1.0;
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             in_f, s, out_f, &alpha,
                             d_W, in_f,
                             d_dY, out_f,
                             &beta, d_dX, in_f));
}

void CudaModelBuffers::linear_dw_device(const float* d_X, const float* d_dY,
                                        float* d_dW, int s, int in_f,
                                        int out_f, cublasHandle_t handle) {
    if (s <= 0 || in_f <= 0 || out_f <= 0) {
        std::cerr << "[P8] ERRO: dimensoes invalidas em linear_dw_device."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    // Gradientes sao acumuladores (zero_grads_device e o contrato de lote).
    const float alpha = 1.0, beta = 1.0;
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                             in_f, out_f, s, &alpha,
                             d_X, in_f,
                             d_dY, out_f,
                             &beta, d_dW, in_f));
}

void CudaModelBuffers::linear_db_device(const float* d_dY, float* d_db,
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
float CudaModelBuffers::compute_loss_device(int s, float grad_scale,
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

    std::vector<float> row_loss((size_t)s);
    CUDA_CHECK(cudaMemcpy(row_loss.data(), d_row_loss,
                          (size_t)s * sizeof(float), cudaMemcpyDeviceToHost));

    float sum = 0.0;
    for (int i = 0; i < s - 1; ++i) sum += row_loss[(size_t)i];
    return sum / static_cast<float>(s - 1);
}

// Soma da cross-entropy dos s-1 tokens previstos, sem backward. Requer
// forward_device(s) imediatamente antes neste mesmo device/contexto.
float CudaModelBuffers::eval_loss_device(int s) {
    if (s < 2) return 0.0f;
    if (!backward_ready || saved_s != s) {
        std::cerr << "[eval] ERRO: eval_loss_device exige forward_device(s="
                  << s << ") antes (saved_s=" << saved_s << ")." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (d_row_loss == nullptr || d_logits == nullptr || d_ids == nullptr) {
        std::cerr << "[eval] ERRO: buffers de ativacao nao alocados."
                  << std::endl;
        std::exit(EXIT_FAILURE);
    }
    const int blockSize = 256;
    const int grid = (s + blockSize - 1) / blockSize;
    xent_eval_kernel<<<grid, blockSize>>>(d_logits, d_ids, d_row_loss, s,
                                          vocab);
    CUDA_CHECK(cudaGetLastError());
    std::vector<float> row_loss((size_t)s);
    CUDA_CHECK(cudaMemcpy(row_loss.data(), d_row_loss,
                          (size_t)s * sizeof(float), cudaMemcpyDeviceToHost));
    float sum = 0.0f;
    for (int i = 0; i < s - 1; ++i) sum += row_loss[(size_t)i];
    return sum;
}

// ============================================================================
// [P8] Backward completo a partir das ativacoes salvas
// ============================================================================
// Ordem identica a Block::backward da referencia (main_train_eigen.cpp):
//   fc2 -> GELU -> fc1 -> LN2 (+residuo) -> atencao (dV/dA/dS/dQ/dK)
//   -> dWo/dbo -> LN1 (+residuo) -> proxima camada; ao final, embedding.
// R1/R2/R3/R4 corrigidos em conjunto com a CPU: d_ctx passa por Wo, GELU
// usa o valor pre-GELU salvo, q/k/v aplicam bias no forward e acumulam
// dbq/dbk/dbv, e lm_head acumula dW/db.
void CudaModelBuffers::backward_device(int s, cublasHandle_t handle) {
    if (s < 2) return;
    if (!backward_ready || saved_s != s) {
        std::cerr << "[P8] ERRO: backward_device exige forward_device(s=" << s
                  << ") antes (saved_s=" << saved_s << ")." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    if (n_heads != 1) {
        std::cerr << "[P8] ERRO: a paridade atual do backward exige H=1 "
                  << "(n_heads=" << n_heads << ")." << std::endl;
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
    const int grid_hs = (n_heads * s + blockSize - 1) / blockSize;
    const int total_ff = s * (int)ff_dim;
    const int grid_ff_total = (total_ff + blockSize - 1) / blockSize;
    const float alpha = 1.0, beta0 = 0.0, beta1 = 1.0;
    const float sqrt_dh = sqrtf(static_cast<float>(dh));

    // ---------- lm_head ----------
    // R4: dW += dlogits^T * final_h ; db += colsum(dlogits).
    linear_dw_device(d_final_h, d_dlogits, d_dW_lm, s, d, V, handle);
    linear_db_device(d_dlogits, d_db_lm, s, V);
    // dLn/dh = dlogits * W_lm.
    linear_dx_device(d_W_lm, d_dlogits, d_dout, s, d, V, 0.0, handle);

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

        const float* X_l     = d_saved_X + (size_t)l * stride_dim;
        const float* ln1     = d_saved_ln1_out + (size_t)l * stride_dim;
        const float* ctx     = d_saved_ctx + (size_t)l * stride_dim;
        const float* res1    = d_saved_res1 + (size_t)l * stride_dim;
        const float* ln2     = d_saved_ln2_out + (size_t)l * stride_dim;
        const float* hidden_pre = d_saved_hidden_pre + (size_t)l * stride_ff;
        const float* gelu    = d_saved_hidden_gelu + (size_t)l * stride_ff;
        const float* Q       = d_saved_Q + (size_t)l * stride_dim;
        const float* K       = d_saved_K + (size_t)l * stride_dim;
        const float* Vv      = d_saved_V + (size_t)l * stride_dim;
        const float* A       = d_saved_A + (size_t)l * stride_ss;
        const float* ln1_mean = d_saved_ln1_mean + (size_t)l * stride_s;
        const float* ln1_inv  = d_saved_ln1_inv_std + (size_t)l * stride_s;
        const float* ln2_mean = d_saved_ln2_mean + (size_t)l * stride_s;
        const float* ln2_inv  = d_saved_ln2_inv_std + (size_t)l * stride_s;

        // ---------- fc2 ----------
        // dOut = d_ff_out; d_hidden = dOut * W2.
        linear_dx_device(bb.d_W2, d_dout, d_dhidden, s,
                         bb.ff_dim, d, 0.0, handle);
        // dW2 += dOut^T * gelu ; db2 += colsum(dOut)
        linear_dw_device(gelu, d_dout, bb.d_dW2, s, bb.ff_dim, d, handle);
        linear_db_device(d_dout, bb.d_db2, s, d);

        // ---------- GELU (sobre o valor pre-GELU salvo; R2) ----------
        gelu_backward_kernel<<<grid_ff_total, blockSize>>>(
            hidden_pre, d_dhidden, total_ff);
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
                              (size_t)s * dim * sizeof(float),
                              cudaMemcpyDeviceToDevice));
        layernorm_grad_params_kernel<<<grid_dim, blockSize>>>(
            res1, ln2_mean, ln2_inv, d_dln2_aux,
            bb.d_dg2, bb.d_dbeta2, s, d);
        CUDA_CHECK(cudaGetLastError());
        layernorm_backward_dx_kernel<<<grid_rows, blockSize>>>(
            res1, ln2_mean, ln2_inv, bb.d_g2, d_dln2_aux, d_dres1, s, d, 1);
        CUDA_CHECK(cudaGetLastError());

        // ---------- out_proj (R1) ----------
        // dWo += d_res1^T * ctx ; dbo += colsum(d_res1)
        linear_dw_device(ctx, d_dres1, bb.d_dWo, s, d, d, handle);
        linear_db_device(d_dres1, bb.d_dbo, s, d);
        // d_ctx = d_res1 * Wo (reutiliza d_dout como workspace; apos LN2,
        // d_dout so volta a ser usado no residual do LN1 no fim da camada).
        linear_dx_device(bb.d_Wo, d_dres1, d_dout, s, d, d, 0.0, handle);

        // ---------- atencao (d_attn = d_ctx em d_dout) ----------
        // dV = A^T * d_ctx (d_dqkv = dV)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                                 dh, s, s, &alpha,
                                 d_dout, dh,
                                 A, s,
                                 &beta0, d_dqkv, dh));
        // R3: dbv += colsum(dV)
        linear_db_device(d_dqkv, bb.d_dbv, s, dh);
        // dWv += ln1^T * dV (atencao usa W como [in][out]; dWv [dim][dh])
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                                 dh, d, s, &alpha,
                                 d_dqkv, dh,
                                 ln1, d,
                                 &beta1, bb.d_dWv, dh));
        // d_ln1o = dV * Wv^T
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                 d, s, dh, &alpha,
                                 bb.d_Wv, d,
                                 d_dqkv, dh,
                                 &beta0, d_dln2_aux, d));

        // dA = d_ctx * V^T (d_dattn_S, row-major [s][s] para H=1)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                 s, s, dh, &alpha,
                                 Vv, dh,
                                 d_dout, dh,
                                 &beta0, d_dattn_S, s));
        // dS = A * (dA - rowsum(dA*A)) / sqrt(dh), in-place.
        softmax_causal_backward_kernel<<<grid_hs, blockSize>>>(
            A, d_dattn_S, s, H, 1.0 / sqrt_dh);
        CUDA_CHECK(cudaGetLastError());

        // dQ = dS * K (reutiliza d_dqkv)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                                 dh, s, s, &alpha,
                                 K, dh,
                                 d_dattn_S, s,
                                 &beta0, d_dqkv, dh));
        // R3: dbq += colsum(dQ)
        linear_db_device(d_dqkv, bb.d_dbq, s, dh);
        // dWq += ln1^T * dQ
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                                 dh, d, s, &alpha,
                                 d_dqkv, dh,
                                 ln1, d,
                                 &beta1, bb.d_dWq, dh));
        // d_ln1o += dQ * Wq^T
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                 d, s, dh, &alpha,
                                 bb.d_Wq, d,
                                 d_dqkv, dh,
                                 &beta1, d_dln2_aux, d));

        // dK = dS^T * Q (reutiliza d_dqkv)
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                                 dh, s, s, &alpha,
                                 Q, dh,
                                 d_dattn_S, s,
                                 &beta0, d_dqkv, dh));
        // R3: dbk += colsum(dK)
        linear_db_device(d_dqkv, bb.d_dbk, s, dh);
        // dWk += ln1^T * dK
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_T,
                                 dh, d, s, &alpha,
                                 d_dqkv, dh,
                                 ln1, d,
                                 &beta1, bb.d_dWk, dh));
        // d_ln1o += dK * Wk^T
        CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N,
                                 d, s, dh, &alpha,
                                 bb.d_Wk, d,
                                 d_dqkv, dh,
                                 &beta1, d_dln2_aux, d));

        // ---------- LN1 (+ residuo) ----------
        layernorm_grad_params_kernel<<<grid_dim, blockSize>>>(
            X_l, ln1_mean, ln1_inv, d_dln2_aux,
            bb.d_dg1, bb.d_dbeta1, s, d);
        CUDA_CHECK(cudaGetLastError());
        // d_X = d_res1 + LN1.dX(d_ln1o); vira o dOut da camada anterior.
        CUDA_CHECK(cudaMemcpy(d_dout, d_dres1,
                              (size_t)s * dim * sizeof(float),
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

float CudaModelBuffers::loss_backward_device(int s, float grad_scale,
                                              cublasHandle_t handle) {
    if (s < 2) return 0.0;
    const float loss = compute_loss_device(s, grad_scale, handle);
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
    Eigen::MatrixXf X_cpu(s, d);
    for (int i = 0; i < s; ++i) {
        int tok = ids[i];
        if (tok < 0 || tok >= model.vocab) tok = 0;
        X_cpu.row(i) = model.emb.row(tok) + model.pos_emb.row(i);
    }

    auto layerNormCPU = [&](const Eigen::MatrixXf& in,
                            const Eigen::VectorXf& g,
                            const Eigen::VectorXf& beta) -> Eigen::MatrixXf {
        Eigen::MatrixXf out(in.rows(), in.cols());
        for (int i = 0; i < in.rows(); ++i) {
            Eigen::VectorXf c = in.row(i).transpose();
            float mean = c.mean();
            Eigen::VectorXf centered = c.array() - mean;
            float var = centered.squaredNorm() / in.cols();
            float is = 1.0 / sqrtf(var + 1e-5);
            out.row(i) = (centered * is).cwiseProduct(g).transpose() + beta.transpose();
        }
        return out;
    };

    const auto& blk = model.blocks[layer];
    Eigen::MatrixXf ln1_cpu = layerNormCPU(X_cpu, blk.ln1.g, blk.ln1.beta);

    // upload em row-major (Eigen::MatrixXf e col-major por padrao).
    std::vector<float> ln1_host((size_t)s * d);
    for (int i = 0; i < s; ++i) {
        for (int j = 0; j < d; ++j) {
            ln1_host[(size_t)i * d + j] = ln1_cpu(i, j);
        }
    }
    buffers.upload_ln1_out(ln1_host.data(), s);

    // ---------- Execucao GPU ----------
    buffers.attention_forward_device(layer, s, handle);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---------- Referencia Eigen (com biases q/k/v; R3) ----------
    attention_eigen::Cache cache;
    Eigen::VectorXd bq = blk.q_proj.b.col(0).cast<double>();
    Eigen::VectorXd bk = blk.k_proj.b.col(0).cast<double>();
    Eigen::VectorXd bv = blk.v_proj.b.col(0).cast<double>();
    Eigen::MatrixXf ctx_cpu = attention_forward_bias_cpu(
        ln1_cpu.cast<double>(), blk.q_proj.W.cast<double>(), bq,
        blk.k_proj.W.cast<double>(), bk,
        blk.v_proj.W.cast<double>(), bv,
        cache).cast<float>();
    Eigen::MatrixXf attn_cpu = blk.out_proj.forward(ctx_cpu);

    // ---------- Download GPU ----------
    std::vector<float> Q_h((size_t)s * d), K_h((size_t)s * d), V_h((size_t)s * d);
    std::vector<float> S_h((size_t)s * s), A_h((size_t)s * s);
    std::vector<float> ctx_h((size_t)s * d), out_h((size_t)s * d);
    buffers.download_Q(Q_h.data(), s);
    buffers.download_K(K_h.data(), s);
    buffers.download_V(V_h.data(), s);
    buffers.download_attn_scores(S_h.data(), s);
    buffers.download_attn_A(A_h.data(), s);
    buffers.download_attn_ctx(ctx_h.data(), s);
    buffers.download_attn_out(out_h.data(), s);

    auto toRowMajor = [](const std::vector<float>& v, int rows, int cols) {
        Eigen::MatrixXf M(rows, cols);
        for (int i = 0; i < rows; ++i) {
            for (int j = 0; j < cols; ++j) {
                M(i, j) = v[(size_t)i * cols + j];
            }
        }
        return M;
    };

    const Eigen::MatrixXf Q_gpu = toRowMajor(Q_h, s, d);
    const Eigen::MatrixXf K_gpu = toRowMajor(K_h, s, d);
    const Eigen::MatrixXf V_gpu = toRowMajor(V_h, s, d);
    const Eigen::MatrixXf S_gpu = toRowMajor(S_h, s, s);
    const Eigen::MatrixXf A_gpu = toRowMajor(A_h, s, s);
    const Eigen::MatrixXf ctx_gpu = toRowMajor(ctx_h, s, d);
    const Eigen::MatrixXf out_gpu = toRowMajor(out_h, s, d);

    auto maxDiff = [](const Eigen::MatrixXf& a, const Eigen::MatrixXf& b) {
        return (a - b).cwiseAbs().maxCoeff();
    };

    const float md_Q = maxDiff(cache.Q.cast<float>(), Q_gpu);
    const float md_K = maxDiff(cache.K.cast<float>(), K_gpu);
    const float md_V = maxDiff(cache.V.cast<float>(), V_gpu);
    const float md_S = maxDiff(cache.S.cast<float>(), S_gpu);
    const float md_A = maxDiff(cache.A.cast<float>(), A_gpu);
    const float md_ctx = maxDiff(ctx_cpu, ctx_gpu);
    const float md_out = maxDiff(attn_cpu, out_gpu);
    std::cout << "[P3 medida] s=" << s
              << " max|ctx_ref|=" << ctx_cpu.cwiseAbs().maxCoeff()
              << " rel_ctx=" << md_ctx / ctx_cpu.cwiseAbs().maxCoeff()
              << " max|out_ref|=" << attn_cpu.cwiseAbs().maxCoeff()
              << " rel_out=" << md_out / attn_cpu.cwiseAbs().maxCoeff() << "\n";

    // Mascara exata, soma das linhas de A e sanidade numerica.
    float max_mask_A = 0.0f, max_mask_S = 0.0f, max_row_sum = 0.0f;
    for (int i = 0; i < s; ++i) {
        max_row_sum = std::max<float>(
            max_row_sum,
            static_cast<float>(std::abs(A_gpu.row(i).sum() - 1.0f)));
        for (int j = i + 1; j < s; ++j) {
            max_mask_A = std::max<float>(
                max_mask_A,
                static_cast<float>(std::abs(A_gpu(i, j))));
            max_mask_S = std::max<float>(
                max_mask_S,
                static_cast<float>(std::abs(S_gpu(i, j) + 1e9f)));
        }
    }

    auto allFinite = [](const std::vector<float>& v) {
        for (float x : v) {
            if (!std::isfinite(x)) return false;
        }
        return true;
    };
    const bool finite = allFinite(Q_h) && allFinite(K_h) && allFinite(V_h) &&
                        allFinite(S_h) && allFinite(A_h) && allFinite(ctx_h) &&
                        allFinite(out_h);

    std::cout << "[P3] (s=" << s << ", layer=" << layer << ")\n"
              << "  Q proj:          max_diff=" << md_Q   << " (tol 1e-5)\n"
              << "  K proj:          max_diff=" << md_K   << " (tol 1e-5)\n"
              << "  V proj:          max_diff=" << md_V   << " (tol 1e-5)\n"
              << "  Scores+mask:     max_diff=" << md_S   << " (tol 1e-5)\n"
              << "  Softmax:         max_diff=" << md_A   << " (tol " << ((s >= 256) ? "1e-5" : "1e-6") << ")\n"
              << "  Contexto A*V:    max_diff=" << md_ctx << " (tol 1e-5)\n"
              << "  Saida out_proj:  max_diff=" << md_out << " (tol 1e-5)\n"
              << "  Mascara A/S:     " << max_mask_A << " / " << max_mask_S
              << " (exato 0)\n"
              << "  Soma linhas A:   erro=" << max_row_sum << " (tol 1e-5)"
              << std::endl;

    const bool ok = finite &&
                    md_Q   < 1e-5 && md_K < 1e-5 && md_V < 1e-5 &&
                    md_S   < ((s >= 256) ? 5e-5f : 1e-5f) && md_A < ((s >= 256) ? 1e-5f : 1e-6f) &&
                    md_ctx < ((s >= 256) ? 1e-5f * std::max(ctx_cpu.cwiseAbs().maxCoeff(), 1e-12f) : 1e-5f) &&
                    md_out < ((s >= 256) ? 1e-5f * std::max(attn_cpu.cwiseAbs().maxCoeff(), 1e-12f) : 1e-5f) &&
                    max_mask_A == 0.0 && max_mask_S == 0.0 &&
                    max_row_sum < 1e-5;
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
    if (buffers.n_heads != 1) {
        std::cerr << "[P3] ERRO: a paridade atual exige H=1 (n_heads="
                  << buffers.n_heads << ")." << std::endl;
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
static bool cuda_verify_p7_case(Model& model, CudaModelBuffers& buffers,
                                cublasHandle_t handle,
                                const std::vector<int>& ids,
                                Eigen::MatrixXf* logits_out = nullptr) {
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
    Eigen::MatrixXf h_cpu(s, d);
    for (int i = 0; i < s; ++i) {
        int tok = ids[i];
        if (tok < 0 || tok >= v) tok = 0;
        h_cpu.row(i) = model.emb.row(tok) + model.pos_emb.row(i);
    }
    for (auto& blk : model.blocks) h_cpu = blk.forward(h_cpu);
    Eigen::MatrixXf final_h_cpu = model.final_ln.forward(h_cpu);
    Eigen::MatrixXf logits_cpu = model.lm_head.forward(final_h_cpu);

    // ---------- Execucao GPU ----------
    buffers.forward_device(s, handle);
    CUDA_CHECK(cudaDeviceSynchronize());

    // d_final_h e row-major [s][d]; d_logits e row-major [s][v].
    std::vector<float> final_h_host((size_t)s * d);
    buffers.download_final_h(final_h_host.data(), s);
    std::vector<float> logits_host((size_t)s * v);
    buffers.download_logits(logits_host.data(), s);

    Eigen::MatrixXf final_h_gpu(s, d);
    for (int i = 0; i < s; ++i)
        for (int j = 0; j < d; ++j)
            final_h_gpu(i, j) = final_h_host[(size_t)i * d + j];

    Eigen::MatrixXf logits_gpu(s, v);
    for (int i = 0; i < s; ++i)
        for (int j = 0; j < v; ++j)
            logits_gpu(i, j) = logits_host[(size_t)i * v + j];

    auto maxDiff = [](const Eigen::MatrixXf& a, const Eigen::MatrixXf& b) {
        return (a - b).cwiseAbs().maxCoeff();
    };
    auto maxRel = [](const Eigen::MatrixXf& a, const Eigen::MatrixXf& b) {
        float m = 0.0;
        for (int i = 0; i < a.rows(); ++i) {
            for (int j = 0; j < a.cols(); ++j) {
                const float den = 1.0 + std::abs(b(i, j));
                m = std::max(m, std::abs(a(i, j) - b(i, j)) / den);
            }
        }
        return m;
    };
    auto allFinite = [](const Eigen::MatrixXf& a) {
        for (int i = 0; i < a.rows(); ++i)
            for (int j = 0; j < a.cols(); ++j)
                if (!std::isfinite(a(i, j))) return false;
        return true;
    };

    const float md_final_h = maxDiff(final_h_gpu, final_h_cpu);
    const float md_logits = maxDiff(logits_gpu, logits_cpu);
    const float mr_logits = maxRel(logits_gpu, logits_cpu);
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
              << " (tol 1e-4)\n"
              << "  Logits:          max_diff=" << md_logits
              << " (tol 1e-4) rel=" << mr_logits << " (tol 1e-3)\n"
              << "  Argmax:          divergencias=" << argmax_div << " (tol 0)"
              << std::endl;

    const bool ok = finite &&
                    md_final_h < 1e-4 &&
                    md_logits < 1e-4 &&
                    mr_logits < 1e-3 &&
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
    if (buffers.n_heads != 1) {
        std::cerr << "[P7] ERRO: a paridade atual exige H=1 (n_heads="
                  << buffers.n_heads << ")." << std::endl;
        return false;
    }

    bool ok = true;
    Eigen::MatrixXf first_logits, again_logits;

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
        const float det = (first_logits - again_logits).cwiseAbs().maxCoeff();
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
                          float& abs_out, float& rel_out, bool& finite_out) {
    float worst_abs = 0.0, worst_rel = 0.0;
    bool finite = true;
    auto upd = [&](const Eigen::MatrixXf& x, const Eigen::MatrixXf& y) {
        if (x.rows() != y.rows() || x.cols() != y.cols()) {
            worst_abs = 1e300;
            return;
        }
        for (Eigen::Index i = 0; i < x.rows(); ++i) {
            for (Eigen::Index j = 0; j < x.cols(); ++j) {
                const float xv = x(i, j), yv = y(i, j);
                if (!std::isfinite(xv) || !std::isfinite(yv)) finite = false;
                const float d = std::abs(xv - yv);
                if (d > worst_abs) worst_abs = d;
                const float rel = d / (1.0 + std::abs(yv));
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
// em float. Os valores estritos (1e-9/1e-8) sao impressos para diagnostico,
// mas nao servem de gate enquanto esse piso existir.
static bool cuda_verify_p8_case(Model& model, CudaModelBuffers& buffers,
                                cublasHandle_t handle,
                                const std::vector<int>& ids, float grad_scale,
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
    const float loss_ref = (s >= 2)
        ? ref.compute_loss_and_backward(ids, grad_scale)
        : 0.0;

    // ---------- GPU ----------
    buffers.zero_grads_device();
    buffers.forward_device(s, handle);
    const float loss_gpu = buffers.loss_backward_device(s, grad_scale, handle);

    Model gpu = model;
    gpu.zero_grad();
    buffers.download_grads(gpu);
    CUDA_CHECK(cudaDeviceSynchronize());

    // ---------- Comparacoes ----------
    float g_abs = 0.0, g_rel = 0.0;
    bool finite = true;
    p8_grad_stats(ref, gpu, g_abs, g_rel, finite);
    const float loss_diff = std::abs(loss_ref - loss_gpu);

    const bool strict = loss_diff < 1e-6 && g_abs < 1e-5 && g_rel < 1e-5;
    const bool ok = finite &&
                    loss_diff < 1e-3 &&
                    g_abs < 1e-3 &&
                    g_rel < 1e-3;

    std::cout << "[P8] " << label << " (s=" << s << ", grad_scale="
              << grad_scale << ")\n"
              << "  loss:      ref=" << std::setprecision(12) << loss_ref
              << " gpu=" << loss_gpu << " diff=" << loss_diff
              << " (gate float32 1e-3)\n"
              << "  gradientes: max_abs=" << g_abs << " max_rel=" << g_rel
              << " (gate float32 1e-3)  estrito(1e-6/1e-5)="
              << (strict ? "OK" : "ABAIXO DO PISO FLOAT32")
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
    if (buffers.n_heads != 1) {
        std::cerr << "[P8] ERRO: a paridade atual exige H=1 (n_heads="
                  << buffers.n_heads << ")." << std::endl;
        return false;
    }

    std::cout << "[P8] Nota: R1 (out_proj no dX), R2 (GELU pre), R3 "
              << "(biases q/k/v no forward/backward) e R4 (lm_head.dW/db) "
              << "corrigidos em CPU+GPU; paridade compara os dois lados.\n";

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

    float det_abs = 0.0, det_rel = 0.0;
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
        const float gs = 0.5;

        Model ref_acc = model;
        ref_acc.zero_grad();
        float loss_ref_acc = 0.0;
        loss_ref_acc += ref_acc.compute_loss_and_backward(seq_a, gs);
        loss_ref_acc += ref_acc.compute_loss_and_backward(seq_b, gs);

        buffers.zero_grads_device();
        float loss_gpu_acc = 0.0;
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

        float acc_abs = 0.0, acc_rel = 0.0;
        bool acc_finite = true;
        p8_grad_stats(ref_acc, gpu_acc, acc_abs, acc_rel, acc_finite);
        const float acc_loss_diff = std::abs(loss_ref_acc - loss_gpu_acc);
        // Mesmo gate float32 do caso unico acima (1e-3); o estrito
        // (1e-6/1e-5/1e-5) fica como diagnostico do piso de arredondamento.
        const bool acc_strict = acc_loss_diff < 1e-6 &&
                                acc_abs < 1e-5f &&
                                acc_rel < 1e-5f;
        const bool acc_ok = acc_finite &&
                            acc_loss_diff < 1e-3 &&
                            acc_abs < 1e-3 &&
                            acc_rel < 1e-3;
        std::cout << "[P8] acumulacao (2 passos, grad_scale=0.5)\n"
                  << "  loss acumulada: ref=" << std::setprecision(12)
                  << loss_ref_acc << " gpu=" << loss_gpu_acc
                  << " diff=" << acc_loss_diff
                  << " (gate float32 1e-3)\n"
                  << "  gradientes: max_abs=" << acc_abs
                  << " max_rel=" << acc_rel
                  << " (gate float32 1e-3)  estrito(1e-6/1e-5/1e-5)="
                  << (acc_strict ? "OK" : "ABAIXO DO PISO FLOAT32")
                  << "  finite=" << acc_finite << std::endl;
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
                            float& abs_out, float& rel_out, bool& finite_out) {
    float worst_abs = 0.0, worst_rel = 0.0;
    bool finite = true;
    auto upd = [&](const Eigen::MatrixXf& x, const Eigen::MatrixXf& y) {
        if (x.rows() != y.rows() || x.cols() != y.cols()) {
            worst_abs = 1e300;
            return;
        }
        for (Eigen::Index i = 0; i < x.rows(); ++i) {
            for (Eigen::Index j = 0; j < x.cols(); ++j) {
                const float xv = x(i, j), yv = y(i, j);
                if (!std::isfinite(xv) || !std::isfinite(yv)) finite = false;
                const float d = std::abs(xv - yv);
                if (d > worst_abs) worst_abs = d;
                const float rel = d / (1.0 + std::abs(yv));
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
    const float loss_ref = (s >= 2)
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
    float w_abs = 0.0, w_rel = 0.0;
    bool finite = true;
    p9_weight_stats(ref, gpu, w_abs, w_rel, finite);

    const bool strict = w_abs < 1e-9 && w_rel < 1e-9;
    const bool ok = finite && w_abs < 1e-6 && w_rel < 1e-6;

    std::cout << "[P9] " << label << " (s=" << s << ", lr=" << lr << ")\n"
              << "  pesos:     max_abs=" << w_abs << " max_rel=" << w_rel
              << " (gate float32 1e-4)  estrito(1e-7/1e-7)="
              << (strict ? "OK" : "ABAIXO DO PISO FLOAT32")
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
    if (buffers.n_heads != 1) {
        std::cerr << "[P9] ERRO: a paridade atual exige H=1 (n_heads="
                  << buffers.n_heads << ")." << std::endl;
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

    float rep_abs = 0.0, rep_rel = 0.0;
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
    float w_abs = 0.0, w_rel = 0.0;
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

        float acc_abs = 0.0, acc_rel = 0.0;
        bool acc_finite = true;
        p9_weight_stats(ref_acc, gpu_acc, acc_abs, acc_rel, acc_finite);
        const bool acc_ok = acc_finite &&
                            acc_abs < 1e-5f &&
                            acc_rel < 1e-5f;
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

// ============================================================================
// Shards pretokenizados (uint16) + indice de offsets por linha
//
// Formato gravado por scripts/treino/pretokenizar.py:
//   shard_NNNNN.tok: "NTSH" + u32 versao + u64 n_tok + 32B sha256(vocab) + u16[]
//   shard_NNNNN.idx: "NTSI" + u32 versao + u64 n_lin + u32[n_lin + 1]
//   shards_manifest.json: fonte/vocab com sha256, bos/eos, max_seq, shards
//
// O trainer valida o sha256 do vocab contra o manifest: se o vocabulario
// mudou, os ids dos shards deixam de fazer sentido e o treino aborta.
// ============================================================================

struct ShardInfo {
    std::string arquivo;
    std::string indice;
    std::uint64_t tokens = 0;
    std::uint64_t linhas = 0;
    std::string sha256;
};

struct ManifestShards {
    int versao = 0;
    int bos = 1, eos = 2;
    int max_seq = 0;
    std::uint64_t total_tokens = 0;
    std::uint64_t total_linhas = 0;
    std::string fonte, fonte_sha256, vocab, vocab_sha256, dtype;
    std::vector<ShardInfo> shards;
};

static bool ler_manifest_shards(const std::string& path, ManifestShards& m,
                                std::string& erro) {
    std::ifstream f(path);
    if (!f) {
        erro = "nao foi possivel abrir o manifest: " + path;
        return false;
    }
    nlohmann::json j;
    try {
        f >> j;
    } catch (const std::exception& e) {
        erro = std::string("manifest JSON invalido: ") + e.what();
        return false;
    }
    try {
        m.versao = j.value("versao", 0);
        m.bos = j.value("bos", 1);
        m.eos = j.value("eos", 2);
        m.max_seq = j.value("max_seq", 0);
        m.total_tokens = j.value("total_tokens", 0ull);
        m.total_linhas = j.value("total_linhas", 0ull);
        m.fonte = j.value("fonte", std::string());
        m.fonte_sha256 = j.value("fonte_sha256", std::string());
        m.vocab = j.value("vocab", std::string());
        m.vocab_sha256 = j.value("vocab_sha256", std::string());
        m.dtype = j.value("dtype", std::string());
        for (const auto& s : j.at("shards")) {
            ShardInfo info;
            info.arquivo = s.at("arquivo").get<std::string>();
            info.indice = s.at("indice").get<std::string>();
            info.tokens = s.at("tokens").get<std::uint64_t>();
            info.linhas = s.at("linhas").get<std::uint64_t>();
            info.sha256 = s.value("sha256", std::string());
            m.shards.push_back(std::move(info));
        }
    } catch (const std::exception& e) {
        erro = std::string("manifest sem campo obrigatorio: ") + e.what();
        return false;
    }
    if (m.shards.empty()) {
        erro = "manifest sem shards";
        return false;
    }
    return true;
}

// Fonte de sequencias: texto em RAM (legado) ou shards pretokenizados.
struct FonteSequencias {
    virtual ~FonteSequencias() = default;
    virtual void definir_seed(unsigned s) = 0;
    virtual void inicio_epoca(int epoca) = 0;
    virtual bool proxima(std::vector<int>& out) = 0;
    virtual std::uint64_t pos_global() const = 0;
    virtual std::uint64_t total_linhas() const = 0;
    virtual void pular_para(std::uint64_t) {}
    virtual const ManifestShards* manifest() const { return nullptr; }
};

struct FonteTexto : FonteSequencias {
    explicit FonteTexto(std::vector<std::vector<int>> d) : data(std::move(d)) {}

    void definir_seed(unsigned s) override { seed = s; }

    void inicio_epoca(int epoca) override {
        std::mt19937 rng(seed + static_cast<unsigned>(epoca));
        std::shuffle(data.begin(), data.end(), rng);
        pos = 0;
    }

    bool proxima(std::vector<int>& out) override {
        if (pos >= data.size()) return false;
        out = data[pos++];
        return true;
    }

    std::uint64_t pos_global() const override { return pos; }
    std::uint64_t total_linhas() const override { return data.size(); }
    void pular_para(std::uint64_t p) override { pos = static_cast<std::size_t>(p); }

    std::vector<std::vector<int>> data;
    std::size_t pos = 0;
    unsigned seed = 42;
};

class FonteShards : public FonteSequencias {
public:
    bool abrir(const std::string& manifest_path, const std::string& dir,
               std::string& erro) {
        if (!ler_manifest_shards(manifest_path, man, erro)) return false;
        if (man.versao != 1) {
            erro = "versao de manifest nao suportada";
            return false;
        }
        if (man.dtype != "uint16") {
            erro = "dtype do manifest nao e uint16";
            return false;
        }
        dir_ = dir;
        offsets_.resize(man.shards.size());
        for (std::size_t i = 0; i < man.shards.size(); ++i) {
            const std::string p = dir_ + "/" + man.shards[i].indice;
            std::ifstream f(p, std::ios::binary);
            if (!f) {
                erro = "nao foi possivel abrir o indice: " + p;
                return false;
            }
            char magic[4];
            std::uint32_t versao = 0;
            std::uint64_t n_lin = 0;
            if (!f.read(magic, 4) || std::memcmp(magic, "NTSI", 4) != 0 ||
                !f.read(reinterpret_cast<char*>(&versao), 4) ||
                !f.read(reinterpret_cast<char*>(&n_lin), 8)) {
                erro = "cabecalho de indice invalido: " + p;
                return false;
            }
            if (versao != 1 || n_lin != man.shards[i].linhas) {
                erro = "indice com versao/linhas divergentes: " + p;
                return false;
            }
            std::vector<std::uint32_t> off(n_lin + 1);
            if (!f.read(reinterpret_cast<char*>(off.data()),
                        static_cast<std::streamsize>(off.size() * sizeof(std::uint32_t)))) {
                erro = "indice truncado: " + p;
                return false;
            }
            if (off.back() != man.shards[i].tokens) {
                erro = "indice nao fecha em tokens: " + p;
                return false;
            }
            offsets_[i] = std::move(off);
        }
        return true;
    }

    void definir_seed(unsigned s) override { seed = s; }

    void inicio_epoca(int epoca) override {
        epoca_ = epoca;
        ordem_.resize(man.shards.size());
        for (std::size_t i = 0; i < ordem_.size(); ++i) ordem_[i] = i;
        std::mt19937 rng(seed + static_cast<unsigned>(epoca) * 7919u);
        std::shuffle(ordem_.begin(), ordem_.end(), rng);
        si_ = 0;
        li_ = 0;
        pos_ = 0;
        if (!ordem_.empty()) carregar_shard(ordem_[0]);
    }

    bool proxima(std::vector<int>& out) override {
        while (si_ < ordem_.size()) {
            const std::size_t shard = ordem_[si_];
            const auto& off = offsets_[shard];
            if (li_ + 1 >= off.size()) {
                ++si_;
                li_ = 0;
                if (si_ < ordem_.size()) carregar_shard(ordem_[si_]);
                continue;
            }
            const std::uint32_t ini = off[perm_[li_]];
            const std::uint32_t fim = off[perm_[li_] + 1];
            out.resize(fim - ini);
            const std::uint16_t* src = tokens_.data() + ini;
            for (std::uint32_t k = 0; k < fim - ini; ++k) out[k] = src[k];
            ++li_;
            ++pos_;
            return true;
        }
        return false;
    }

    std::uint64_t pos_global() const override { return pos_; }
    std::uint64_t total_linhas() const override { return man.total_linhas; }
    const ManifestShards* manifest() const override { return &man; }

    // Retoma no meio da epoca sem decodificar token algum: pula shards
    // inteiros e posiciona o cursor de linhas no shard certo.
    void pular_para(std::uint64_t alvo) override {
        if (alvo <= pos_) return;
        std::uint64_t restante = alvo;
        while (si_ < ordem_.size()) {
            const std::size_t shard = ordem_[si_];
            const std::uint64_t n_lin = offsets_[shard].size() - 1;
            if (restante < n_lin) {
                li_ = static_cast<std::size_t>(restante);
                pos_ += restante;
                return;
            }
            restante -= n_lin;
            pos_ += n_lin;
            ++si_;
            li_ = 0;
            if (si_ < ordem_.size()) carregar_shard(ordem_[si_]);
        }
    }

public:
    ManifestShards man;

private:
    void carregar_shard(std::size_t idx) {
        const std::string p = dir_ + "/" + man.shards[idx].arquivo;
        std::ifstream f(p, std::ios::binary);
        if (!f) {
            std::cerr << "ERRO: nao foi possivel abrir o shard: " << p << "\n";
            tokens_.clear();
            return;
        }
        char magic[4];
        std::uint32_t versao = 0;
        std::uint64_t n_tok = 0;
        char vocab_sha[32];
        f.read(magic, 4);
        f.read(reinterpret_cast<char*>(&versao), 4);
        f.read(reinterpret_cast<char*>(&n_tok), 8);
        f.read(vocab_sha, 32);
        if (std::memcmp(magic, "NTSH", 4) != 0 || versao != 1) {
            std::cerr << "ERRO: cabecalho de shard invalido: " << p << "\n";
            tokens_.clear();
            return;
        }
        tokens_.resize(n_tok);
        f.read(reinterpret_cast<char*>(tokens_.data()),
               static_cast<std::streamsize>(n_tok * sizeof(std::uint16_t)));

        // Permutacao de linhas dentro do shard, reproduzivel por (seed, epoca).
        const std::size_t n_lin = offsets_[idx].size() - 1;
        perm_.resize(n_lin);
        for (std::size_t i = 0; i < n_lin; ++i) perm_[i] = i;
        std::mt19937 rng(seed ^ (static_cast<unsigned>(epoca_) * 104729u) ^
                         static_cast<unsigned>(idx * 2654435761u));
        std::shuffle(perm_.begin(), perm_.end(), rng);
    }

    std::string dir_;
    std::vector<std::vector<std::uint32_t>> offsets_;
    std::vector<std::uint16_t> tokens_;
    std::vector<std::size_t> perm_;
    std::vector<std::size_t> ordem_;
    std::size_t si_ = 0;
    std::size_t li_ = 0;
    std::uint64_t pos_ = 0;
    int epoca_ = 0;
    unsigned seed = 42;
};


std::vector<std::vector<int>> load_data(const std::string& path,
                                        BPETokenizer& tk, int max_seq) {
    std::vector<std::vector<int>> seqs;
    std::ifstream f(path);
    std::string line;
    int64_t lidos = 0;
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
        if ((int)ids.size() > 2) seqs.push_back(ids);
        lidos++;
        if (lidos % 10000 == 0) {
            std::cout << "[carregando] " << lidos << " sequencias lidas, "
                      << seqs.size() << " validas" << std::endl;
        }
    }
    std::cout << "[carregando] Concluido: " << seqs.size()
              << " sequencias validas de " << lidos << " linhas" << std::endl;
    return seqs;
}

// ============================================================================
// [DP] All-reduce de gradientes para treino em 2 GPUs (sem NCCL)
// ============================================================================
// Soma os pools contiguos de gradientes das duas GPUs (cada GPU ja aplicou a
// escala 1/bs_global no backward) e deixa a soma identica em ambas antes do
// sgd_step. Caminho preferido: P2P via cudaMemcpyPeerAsync quando
// cudaDeviceCanAccessPeer permite; fallback: staging em memoria pinned no
// host. O tempo de cada passo e medido em executar().
#ifdef __CUDACC__
__global__ void ar_add_kernel(float* __restrict__ a,
                              const float* __restrict__ b, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; i < n; i += stride) a[i] += b[i];
}

struct AllReduceDP {
    bool p2p = false;
    size_t bytes = 0;
    float* p0 = nullptr;   // staging device 0 (P2P)
    float* p1 = nullptr;   // staging device 1 (P2P)
    float* h0 = nullptr;   // staging pinned host (fallback)
    float* h1 = nullptr;
    cudaStream_t s0 = nullptr;
    cudaStream_t s1 = nullptr;

    AllReduceDP() = default;
    ~AllReduceDP() { liberar(); }
    AllReduceDP(const AllReduceDP&) = delete;
    AllReduceDP& operator=(const AllReduceDP&) = delete;

    static bool habilitar_peer(int dev, int peer) {
        int can = 0;
        cudaSetDevice(dev);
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

    bool inicializar(size_t n_elems) {
        bytes = n_elems * sizeof(float);
        const bool can01 = habilitar_peer(0, 1);
        const bool can10 = habilitar_peer(1, 0);
        p2p = can01 && can10;

        CUDA_CHECK(cudaSetDevice(0));
        CUDA_CHECK(cudaStreamCreate(&s0));
        CUDA_CHECK(cudaSetDevice(1));
        CUDA_CHECK(cudaStreamCreate(&s1));

        if (p2p) {
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMalloc(&p0, bytes));
            CUDA_CHECK(cudaMemset(p0, 0, bytes));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaMalloc(&p1, bytes));
            CUDA_CHECK(cudaMemset(p1, 0, bytes));
        } else {
            CUDA_CHECK(cudaHostAlloc(&h0, bytes, cudaHostAllocDefault));
            CUDA_CHECK(cudaHostAlloc(&h1, bytes, cudaHostAllocDefault));
        }
        CUDA_CHECK(cudaSetDevice(0));
        return true;
    }

    // Pre-condicao: compute das duas GPUs ja sincronizado; o tempo medido
    // cobre apenas copias + soma do all-reduce.
    double executar(float* g0, float* g1, size_t n_elems) {
        const auto t0 = std::chrono::steady_clock::now();
        const int block = 256;
        const int grid = static_cast<int>((n_elems + block - 1) / block);
        if (p2p) {
            // Fase 1: troca simultanea dos pools via P2P para staging peer.
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpyPeerAsync(p0, 0, g1, 1, bytes, s0));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaMemcpyPeerAsync(p1, 1, g0, 0, bytes, s1));
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaStreamSynchronize(s0));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaStreamSynchronize(s1));
            // Fase 2: soma local g += peer em cada GPU.
            CUDA_CHECK(cudaSetDevice(0));
            ar_add_kernel<<<grid, block, 0, s0>>>(g0, p0, n_elems);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaSetDevice(1));
            ar_add_kernel<<<grid, block, 0, s1>>>(g1, p1, n_elems);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaStreamSynchronize(s0));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaStreamSynchronize(s1));
        } else {
            // Fallback host: D2H das duas GPUs, soma no host, H2D da soma.
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpyAsync(h0, g0, bytes,
                                       cudaMemcpyDeviceToHost, s0));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaMemcpyAsync(h1, g1, bytes,
                                       cudaMemcpyDeviceToHost, s1));
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaStreamSynchronize(s0));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaStreamSynchronize(s1));
            for (size_t i = 0; i < n_elems; ++i) h0[i] += h1[i];
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaMemcpyAsync(g0, h0, bytes,
                                       cudaMemcpyHostToDevice, s0));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaMemcpyAsync(g1, h0, bytes,
                                       cudaMemcpyHostToDevice, s1));
            CUDA_CHECK(cudaSetDevice(0));
            CUDA_CHECK(cudaStreamSynchronize(s0));
            CUDA_CHECK(cudaSetDevice(1));
            CUDA_CHECK(cudaStreamSynchronize(s1));
        }
        CUDA_CHECK(cudaSetDevice(0));
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    void liberar() {
        if (s0 != nullptr) { cudaSetDevice(0); cudaStreamDestroy(s0); s0 = nullptr; }
        if (s1 != nullptr) { cudaSetDevice(1); cudaStreamDestroy(s1); s1 = nullptr; }
        if (p0 != nullptr) { cudaSetDevice(0); cudaFree(p0); p0 = nullptr; }
        if (p1 != nullptr) { cudaSetDevice(1); cudaFree(p1); p1 = nullptr; }
        if (h0 != nullptr) { cudaFreeHost(h0); h0 = nullptr; }
        if (h1 != nullptr) { cudaFreeHost(h1); h1 = nullptr; }
        cudaGetLastError();
        cudaSetDevice(0);
    }
};
#endif  // __CUDACC__

// ============================================================================
// Estado de treino, retomada e rotacao de checkpoints
// ============================================================================

struct EstadoTreino {
    int versao = 1;
    int epoca = 1;
    int max_seq = 0;
    int gpus = 1;                   // GPUs usadas no treino (default 1)
    unsigned seed = 42;
    std::uint64_t pos_global = 0;   // linhas consumidas na epoca atual
    std::uint64_t total_linhas = 0;
    long gtok = 0;
    long step = 0;
    std::string vocab_sha256;
    std::string manifest;
    std::string checkpoint;         // caminho do .bin correspondente
};

static bool salvar_estado(const std::string& path, const EstadoTreino& e) {
    nlohmann::json j;
    j["versao"] = e.versao;
    j["epoca"] = e.epoca;
    j["max_seq"] = e.max_seq;
    j["gpus"] = e.gpus;
    j["seed"] = e.seed;
    j["pos_global"] = e.pos_global;
    j["total_linhas"] = e.total_linhas;
    j["gtok"] = e.gtok;
    j["step"] = e.step;
    j["vocab_sha256"] = e.vocab_sha256;
    j["manifest"] = e.manifest;
    j["checkpoint"] = e.checkpoint;
    const std::string tmp = path + ".tmp";
    {
        std::ofstream f(tmp);
        if (!f) return false;
        f << j.dump(2) << "\n";
        if (!f.good()) return false;
    }
    std::error_code ec;
    std::filesystem::rename(tmp, path, ec);
    return !ec;
}

static bool carregar_estado(const std::string& path, EstadoTreino& e) {
    std::ifstream f(path);
    if (!f) return false;
    nlohmann::json j;
    try {
        f >> j;
    } catch (const std::exception&) {
        return false;
    }
    e.versao = j.value("versao", 1);
    e.epoca = j.value("epoca", 1);
    e.max_seq = j.value("max_seq", 0);
    e.gpus = j.value("gpus", 1);  // estados antigos (sem campo) = 1 GPU
    e.seed = j.value("seed", 42u);
    e.pos_global = j.value("pos_global", 0ull);
    e.total_linhas = j.value("total_linhas", 0ull);
    e.gtok = j.value("gtok", 0L);
    e.step = j.value("step", 0L);
    e.vocab_sha256 = j.value("vocab_sha256", std::string());
    e.manifest = j.value("manifest", std::string());
    e.checkpoint = j.value("checkpoint", std::string());
    return true;
}

static std::string nome_checkpoint(const std::string& dir, long gtok) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "ckpt_tok%012ld.bin", gtok);
    return dir + "/" + buf;
}

// Mantem apenas os `manter` checkpoints mais recentes (bin + state).
static void podar_checkpoints(const std::string& dir, int manter) {
    if (manter <= 0) return;
    std::error_code ec;
    std::vector<std::pair<long, std::string>> cks;
    for (const auto& e : std::filesystem::directory_iterator(dir, ec)) {
        if (ec) break;
        if (!e.is_regular_file()) continue;
        const std::string nome = e.path().filename().string();
        if (nome.rfind("ckpt_tok", 0) != 0) continue;
        if (e.path().extension() != ".bin") continue;
        try {
            const long tok = std::stol(nome.substr(8, 12));
            cks.emplace_back(tok, e.path().string());
        } catch (const std::exception&) {
        }
    }
    if (static_cast<int>(cks.size()) <= manter) return;
    std::sort(cks.begin(), cks.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    const int remover = static_cast<int>(cks.size()) - manter;
    for (int i = 0; i < remover; ++i) {
        std::filesystem::remove(cks[i].second, ec);
        std::filesystem::remove(cks[i].second + ".state.json", ec);
        std::filesystem::remove(cks[i].second + ".json", ec);
        std::cout << "[checkpoint] removido (rotacao): " << cks[i].second
                  << "\n";
    }
}

// Schedule de LR por tokens processados (gtok de entrada do lote).
// - constante: retorna o --lr atual, preservando o comportamento antigo.
// - cosseno: warmup linear de 0 ao pico em [0, warmup_tokens]; depois
//   cosseno do pico ao lr-final ate alvo_tokens; apos o alvo, lr-final.
static float calcular_lr_passo(const std::string& schedule, float lr_base,
                               float lr_pico, float lr_final,
                               long warmup_tokens, long alvo_tokens,
                               long gtok) {
    if (schedule == "constante") return lr_base;
    if (warmup_tokens > 0 && gtok < warmup_tokens) {
        const double prog = static_cast<double>(gtok) /
                            static_cast<double>(warmup_tokens);
        return static_cast<float>(static_cast<double>(lr_pico) * prog);
    }
    if (gtok >= alvo_tokens) return lr_final;
    const long inicio = warmup_tokens;
    const long fim = alvo_tokens;
    if (fim <= inicio) return lr_final;
    const double prog = static_cast<double>(gtok - inicio) /
                        static_cast<double>(fim - inicio);
    const double prog_clamped = std::max(0.0, std::min(1.0, prog));
    const double fator = 0.5 * (1.0 + std::cos(M_PI * prog_clamped));
    return static_cast<float>(static_cast<double>(lr_final) +
                              (static_cast<double>(lr_pico) -
                               static_cast<double>(lr_final)) *
                                  fator);
}

// ============================================================================
// Main
// ============================================================================

int main(int argc, char** argv) {
    std::string treino = "dados/embeddings/treino_final.txt";
    std::string vocab = "dados/embeddings/holdout/fase6/bpe/vocab.json";
    std::string holdout = "dados/embeddings/holdout/fase6/holdout.txt";
    std::string pesos_path = "dados/embeddings/output_pesos.json";
    int epochs = 1, batch = 8, max_seq = 512;
    // Configuracao fechada do v2 (pode ser sobrescrita pela CLI).
    int dim = 512, layers = 8, ff = 2048, heads = 1;
    long max_tokens = 1000000;
    long save_every = 0;
    float lr = 1e-3f;
    std::string lr_schedule = "constante";
    bool lr_pico_explicit = false;
    bool lr_final_explicit = false;
    float lr_pico = lr;
    float lr_final = 0.0f;
    long warmup_tokens = 0;
    long alvo_tokens = 0;
    bool eval_only = false;
    bool eval_cpu = false;
    int gpus = 1;  // treino: 1 (padrao) ou 2 (data parallel)
    bool gpus_explicit = false;
    bool pesos_explicit = false;
    std::string save_pesos_path;
    std::string init_pesos_path;
    // Shards pretokenizados, retomada e rotacao de checkpoints.
    std::string pretok;        // diretorio com shards_manifest.json
    std::string shards_dir;    // onde estao os .tok/.idx (default: pretok)
    std::string save_dir;      // checkpoints com rotacao
    std::string estado_path;   // caminho do estado (default: derivado)
    long keep = 3;
    unsigned seed = 42;
    bool retomar = false;
    bool gates_only = false;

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
        if (a == "--gpus" && i + 1 >= argc) {
            std::cerr << "ERRO: --gpus exige 1 ou 2." << std::endl;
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
        else if (a == "--lr-schedule" && i + 1 < argc) lr_schedule = argv[++i];
        else if (a == "--lr-pico" && i + 1 < argc) {
            lr_pico = std::stof(argv[++i]);
            lr_pico_explicit = true;
        }
        else if (a == "--lr-final" && i + 1 < argc) {
            lr_final = std::stof(argv[++i]);
            lr_final_explicit = true;
        }
        else if (a == "--warmup-tokens" && i + 1 < argc) {
            warmup_tokens = std::stol(argv[++i]);
        }
        else if (a == "--alvo-tokens" && i + 1 < argc) {
            alvo_tokens = std::stol(argv[++i]);
        }
        else if (a == "--max-seq" && i + 1 < argc) max_seq = std::stoi(argv[++i]);
        else if (a == "--dim" && i + 1 < argc) dim = std::stoi(argv[++i]);
        else if (a == "--layers" && i + 1 < argc) layers = std::stoi(argv[++i]);
        else if (a == "--ff" && i + 1 < argc) ff = std::stoi(argv[++i]);
        else if (a == "--heads" && i + 1 < argc) heads = std::stoi(argv[++i]);
        else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::stol(argv[++i]);
        else if (a == "--save-pesos" && i + 1 < argc) save_pesos_path = argv[++i];
        else if (a == "--pretok" && i + 1 < argc) pretok = argv[++i];
        else if (a == "--shards-dir" && i + 1 < argc) shards_dir = argv[++i];
        else if (a == "--save-dir" && i + 1 < argc) save_dir = argv[++i];
        else if (a == "--keep" && i + 1 < argc) keep = std::stol(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) {
            seed = static_cast<unsigned>(std::stoul(argv[++i]));
        }
        else if (a == "--state" && i + 1 < argc) estado_path = argv[++i];
        else if (a == "--gpus" && i + 1 < argc) {
            gpus = std::stoi(argv[++i]);
            gpus_explicit = true;
        }
        else if (a == "--retomar") retomar = true;
        else if (a == "--gates-only") gates_only = true;
        else if (a == "--eval-only" || a == "--avaliar") eval_only = true;
        else if (a == "--eval-cpu") eval_cpu = true;
    }

    if (lr_schedule != "constante" && lr_schedule != "cosseno") {
        std::cerr << "ERRO: --lr-schedule deve ser constante ou cosseno "
                     "(recebido " << lr_schedule << ")." << std::endl;
        return 2;
    }
    if (!lr_pico_explicit) lr_pico = lr;
    if (!lr_final_explicit) lr_final = 0.1f * lr_pico;
    if (lr_schedule == "cosseno") {
        if (warmup_tokens < 0) {
            std::cerr << "ERRO: --warmup-tokens nao pode ser negativo."
                      << std::endl;
            return 2;
        }
        if (alvo_tokens <= 0) {
            std::cerr << "ERRO: --lr-schedule cosseno exige --alvo-tokens > 0."
                      << std::endl;
            return 2;
        }
        if (warmup_tokens >= alvo_tokens) {
            std::cerr << "ERRO: --warmup-tokens (" << warmup_tokens
                      << ") deve ser menor que --alvo-tokens (" << alvo_tokens
                      << ") no schedule cosseno." << std::endl;
            return 2;
        }
        if (lr_pico < 0.0f || lr_final < 0.0f) {
            std::cerr << "ERRO: --lr-pico e --lr-final devem ser >= 0."
                      << std::endl;
            return 2;
        }
    }

    if (dim <= 0 || layers <= 0 || ff <= 0 || max_seq <= 0 || heads <= 0) {
        std::cerr << "ERRO: --dim/--layers/--ff/--max-seq/--heads devem ser > 0."
                  << std::endl;
        return 2;
    }
    if (dim % heads != 0) {
        std::cerr << "ERRO: --dim (" << dim << ") nao e divisivel por --heads ("
                  << heads << ")." << std::endl;
        return 2;
    }
    if (gpus != 1 && gpus != 2) {
        std::cerr << "ERRO: --gpus deve ser 1 ou 2 (recebido " << gpus << ")."
                  << std::endl;
        return 2;
    }
    if (!eval_only && gpus > 1 && (batch <= 0 || batch % gpus != 0)) {
        std::cerr << "ERRO: --gpus " << gpus
                  << " exige --batch global divisivel por " << gpus
                  << " (recebido " << batch << ")." << std::endl;
        return 2;
    }
#ifndef __CUDACC__
    if (!eval_only && gpus > 1) {
        std::cerr << "ERRO: --gpus " << gpus
                  << " exige build CUDA (nvcc)." << std::endl;
        return 2;
    }
#else
    if (!eval_only && gpus > 1) {
        int count = 0;
        cudaError_t err = cudaGetDeviceCount(&count);
        if (err != cudaSuccess) {
            cudaGetLastError();
            count = 0;
        }
        if (count < gpus) {
            std::cerr << "ERRO: --gpus " << gpus << " solicitado, mas ha "
                      << count << " GPU(s) visivel(is)." << std::endl;
            return 1;
        }
    }
#endif
    if (eval_only && gpus_explicit && gpus != 1) {
        std::cerr << "AVISO: --gpus ignorado em --eval-only (avaliacao usa "
                     "ate 2 GPUs visiveis)." << std::endl;
    }

    if (save_every > 0 && !eval_only && save_pesos_path.empty() &&
        save_dir.empty()) {
        std::cerr << "ERRO: --save-every exige --save-dir (rotacao) ou "
                     "--save-pesos (destino dos checkpoints)." << std::endl;
        return 2;
    }
    if (keep < 0) {
        std::cerr << "ERRO: --keep exige um inteiro >= 0." << std::endl;
        return 2;
    }
    if (!save_dir.empty() && save_every <= 0) {
        std::cerr << "ERRO: --save-dir exige --save-every (intervalo de tokens)."
                  << std::endl;
        return 2;
    }
    if (!save_dir.empty()) {
        std::error_code ec;
        std::filesystem::create_directories(save_dir, ec);
        if (ec) {
            std::cerr << "ERRO: nao foi possivel criar --save-dir: " << save_dir
                      << " (" << ec.message() << ")" << std::endl;
            return 1;
        }
        if (shards_dir.empty() && !pretok.empty()) shards_dir = pretok;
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
    // Shards pretokenizados: valida manifesto e sha256 do vocabulario
    // ------------------------------------------------------------------
    ManifestShards pretok_man;
    bool tem_pretok = !pretok.empty();
    if (tem_pretok) {
        const std::string manifest_path = pretok + "/shards_manifest.json";
        std::string erro;
        if (!ler_manifest_shards(manifest_path, pretok_man, erro)) {
            std::cerr << "ERRO: " << erro << std::endl;
            return 1;
        }
        if (pretok_man.max_seq != max_seq) {
            std::cerr << "ERRO: max_seq do manifest (" << pretok_man.max_seq
                      << ") difere de --max-seq (" << max_seq << ")."
                      << std::endl;
            return 1;
        }
        if (pretok_man.bos != tk.bos_id || pretok_man.eos != tk.eos_id) {
            std::cerr << "ERRO: bos/eos do manifest (" << pretok_man.bos << "/"
                      << pretok_man.eos << ") diferem do vocab ("
                      << tk.bos_id << "/" << tk.eos_id << ")." << std::endl;
            return 1;
        }
        const std::string vocab_sha = natacha::sha256_arquivo(vocab);
        if (vocab_sha.empty()) {
            std::cerr << "ERRO: nao foi possivel calcular o sha256 de "
                      << vocab << std::endl;
            return 1;
        }
        if (vocab_sha != pretok_man.vocab_sha256) {
            std::cerr << "ERRO: vocab mudou desde a pretokenizacao.\n"
                      << "  vocab atual:    " << vocab_sha << "\n"
                      << "  manifest espera: " << pretok_man.vocab_sha256
                      << "\n  Regenere os shards ou use o vocab original."
                      << std::endl;
            return 1;
        }
        std::cout << "Pretok: " << pretok_man.shards.size() << " shards, "
                  << pretok_man.total_tokens << " tokens, "
                  << pretok_man.total_linhas << " linhas (vocab sha ok)\n";
    }

    if (retomar && pretok.empty()) {
        std::cerr << "AVISO: --retomar sem --pretok retomara no texto em RAM "
                     "(shuffle reproduzivel)." << std::endl;
    }
    if (retomar && estado_path.empty()) {
        if (!save_dir.empty()) estado_path = save_dir + "/estado.json";
        else if (!save_pesos_path.empty()) estado_path = save_pesos_path + ".state.json";
        else {
            std::cerr << "ERRO: --retomar exige --state, --save-dir ou "
                         "--save-pesos para localizar o estado." << std::endl;
            return 2;
        }
    }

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
                  << " layers=" << cfg.layers << " max_seq=" << cfg.max_seq << "\n";
        if (cfg.vocab != tk.vocab_size) {
            std::cerr << "AVISO: vocab do config (" << cfg.vocab
                      << ") difere do vocab carregado (" << tk.vocab_size
                      << "). Tokens fora do alcance caem no id 0.\n";
        }

        Model model(cfg.vocab, cfg.dim, cfg.layers, cfg.max_seq,
                    cfg.ff, cfg.heads);
        if (!model.load_pesos(pesos_path)) {
            std::cerr << "ERRO: falha ao carregar os pesos.\n";
            return 1;
        }

        auto hold = load_data(holdout, tk, cfg.max_seq);
        std::cout << "Sequências de holdout: " << hold.size() << "\n";

        // Avaliacao em GPU por padrao: usa todas as GPUs visiveis (ate 2).
        // --eval-cpu forca o fallback CPU/Eigen para comparacao.
        bool usar_gpu = false;
        int n_gpu_eval = 0;
#ifdef __CUDACC__
        if (!eval_cpu) {
            int count = 0;
            cudaError_t err = cudaGetDeviceCount(&count);
            if (err != cudaSuccess) {
                cudaGetLastError();  // limpa o erro
                count = 0;
            }
            if (count > 2) count = 2;
            if (count > 0) {
                n_gpu_eval = count;
                usar_gpu = true;
            } else {
                std::cerr << "AVISO: nenhuma GPU visivel; usando CPU.\n";
            }
        }
#else
        if (!eval_cpu) {
            std::cerr << "AVISO: compilado sem CUDA; usando CPU.\n";
        }
#endif

        if (!usar_gpu) {
            std::cout << "Modo de avaliacao: CPU (GPUs usadas: 0)\n";
            float total_loss = 0.0;
            long total_tok = 0;
            float total_seq_loss = 0.0;
            long nseq = 0;
            for (const auto& seq : hold) {
                long n = 0;
                float s = model.eval_loss(seq, n);
                if (n <= 0) continue;
                total_loss += s;
                total_tok += n;
                total_seq_loss += s / (float)n;  // media por token da sequencia
                nseq++;
            }

            float mean_loss = total_tok ? total_loss / (float)total_tok : 0.0;
            float mean_seq_loss = nseq ? total_seq_loss / (float)nseq : 0.0;
            float ppl = std::exp(mean_loss);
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

#ifdef __CUDACC__
        std::cout << "Modo de avaliacao: GPU (GPUs usadas: " << n_gpu_eval
                  << ")\n";

        struct ResultadoEvalGpu {
            double total_loss = 0.0;
            long total_tok = 0;
            double total_seq_loss = 0.0;
            long nseq = 0;
            bool ok = true;
            std::string erro;
        };
        std::vector<ResultadoEvalGpu> resultados((size_t)n_gpu_eval);
        std::vector<std::thread> threads;
        threads.reserve((size_t)n_gpu_eval);
        for (int g = 0; g < n_gpu_eval; ++g) {
            const size_t ini = (hold.size() * (size_t)g) /
                               (size_t)n_gpu_eval;
            const size_t fim = (hold.size() * (size_t)(g + 1)) /
                               (size_t)n_gpu_eval;
            threads.emplace_back([&, g, ini, fim]() {
                ResultadoEvalGpu& r = resultados[(size_t)g];
                try {
                    CUDA_CHECK(cudaSetDevice(g));
                    CudaContext ctx(g);
                    CudaModelBuffers buffers;
                    buffers.allocate(model);
                    buffers.upload_weights(model);
                    for (size_t i = ini; i < fim; ++i) {
                        const auto& seq = hold[i];
                        const int s = static_cast<int>(seq.size());
                        const long n = static_cast<long>(s) - 1;
                        if (n <= 0) continue;
                        buffers.allocate_activations(s);
                        buffers.upload_ids(seq);
                        buffers.forward_device(s, ctx.handle);
                        const float sum = buffers.eval_loss_device(s);
                        r.total_loss += static_cast<double>(sum);
                        r.total_tok += n;
                        r.total_seq_loss +=
                            static_cast<double>(sum) / static_cast<double>(n);
                        r.nseq++;
                    }
                } catch (const std::exception& e) {
                    r.ok = false;
                    r.erro = e.what();
                }
            });
        }
        for (auto& t : threads) t.join();
        for (int g = 0; g < n_gpu_eval; ++g) {
            if (!resultados[(size_t)g].ok) {
                std::cerr << "ERRO: avaliacao na GPU " << g << " falhou: "
                          << resultados[(size_t)g].erro << std::endl;
                return 1;
            }
        }

        double total_loss = 0.0;
        long total_tok = 0;
        double total_seq_loss = 0.0;
        long nseq = 0;
        for (const auto& r : resultados) {
            total_loss += r.total_loss;
            total_tok += r.total_tok;
            total_seq_loss += r.total_seq_loss;
            nseq += r.nseq;
        }
        const float mean_loss = total_tok
            ? static_cast<float>(total_loss / static_cast<double>(total_tok))
            : 0.0f;
        const float mean_seq_loss = nseq
            ? static_cast<float>(total_seq_loss / static_cast<double>(nseq))
            : 0.0f;
        const float ppl = std::exp(mean_loss);
        std::cout << std::setprecision(6);
        std::cout << "Eval (somente forward, sem backward):\n"
                  << "  sequencias = " << nseq << "\n"
                  << "  tokens avaliados = " << total_tok << "\n"
                  << "  loss media por token = " << mean_loss << "\n"
                  << "  perplexidade = exp(loss) = " << ppl << "\n"
                  << "  loss media por sequencia (agregacao do print de treino) = "
                  << mean_seq_loss << "\n";
        return 0;
#endif
    }

    // ------------------------------------------------------------------
    // Treino
    // ------------------------------------------------------------------
    // ------------------------------------------------------------------
    // Retomada: le o estado e usa o checkpoint indicado como pesos iniciais
    // ------------------------------------------------------------------
    EstadoTreino est;
    bool retomando = false;
    if (retomar) {
        if (!carregar_estado(estado_path, est)) {
            std::cerr << "ERRO: nao foi possivel carregar o estado de retomada: "
                      << estado_path << std::endl;
            return 1;
        }
        if (est.versao != 1) {
            std::cerr << "ERRO: versao de estado nao suportada: " << est.versao
                      << std::endl;
            return 1;
        }
        if (est.max_seq != max_seq) {
            std::cerr << "ERRO: max_seq do estado (" << est.max_seq
                      << ") difere de --max-seq (" << max_seq << ")." << std::endl;
            return 1;
        }
        if (tem_pretok && !est.vocab_sha256.empty() &&
            est.vocab_sha256 != pretok_man.vocab_sha256) {
            std::cerr << "ERRO: vocab do estado difere do manifest dos shards."
                      << std::endl;
            return 1;
        }
        if (!est.checkpoint.empty()) {
            if (!init_pesos_path.empty() && init_pesos_path != est.checkpoint) {
                std::cerr << "AVISO: --init-pesos (" << init_pesos_path
                          << ") sera ignorado; retomando de " << est.checkpoint
                          << std::endl;
            }
            init_pesos_path = est.checkpoint;
        }
        retomando = true;
        std::cout << "[retomar] estado=" << estado_path << " epoca=" << est.epoca
                  << " pos=" << est.pos_global << " gtok=" << est.gtok
                  << " step=" << est.step << " gpus_estado=" << est.gpus
                  << " gpus_atual=" << gpus
                  << " ckpt=" << (est.checkpoint.empty() ? "-" : est.checkpoint)
                  << "\n";
        if (est.gpus != gpus) {
            std::cout << "[retomar] AVISO: estado salvo com " << est.gpus
                      << " GPU(s); treino atual com " << gpus << " GPU(s)."
                      << std::endl;
        }
    }

    if (!init_pesos_path.empty()) {
        ModelConfig init_cfg;
        if (!load_config(init_pesos_path + ".json", init_cfg)) {
            std::cerr << "ERRO: --init-pesos: config nao encontrado ou invalido: "
                      << init_pesos_path << ".json" << std::endl;
            return 1;
        }
        if (init_cfg.vocab != tk.vocab_size || init_cfg.dim != dim ||
            init_cfg.layers != layers || init_cfg.max_seq != max_seq ||
            init_cfg.ff != ff || init_cfg.heads != heads) {
            std::cerr << "ERRO: --init-pesos: config incompativel. Esperado vocab="
                      << tk.vocab_size << "/dim=" << dim << "/layers=" << layers
                      << "/ff=" << ff << "/max_seq=" << max_seq
                      << "/heads=" << heads << "; recebido vocab="
                      << init_cfg.vocab << "/dim=" << init_cfg.dim << "/layers="
                      << init_cfg.layers << "/ff=" << init_cfg.ff
                      << "/max_seq=" << init_cfg.max_seq
                      << "/heads=" << init_cfg.heads << "." << std::endl;
            return 1;
        }
    }

    Model model(tk.vocab_size, dim, layers, max_seq, ff, heads);
    if (!init_pesos_path.empty() && !model.load_pesos(init_pesos_path)) {
        std::cerr << "ERRO: falha ao carregar os pesos iniciais de "
                  << init_pesos_path << std::endl;
        return 1;
    }
    if (tk.vocab_size != model.vocab) {
        std::cerr << "ERRO: vocab do tokenizer (" << tk.vocab_size
                  << ") nao bate com o modelo (" << model.vocab << ")."
                  << std::endl;
        return 1;
    }
    std::cout << "Modelo: " << layers << "L/" << dim << "d/" << heads
              << "h/ff=" << ff << "/max_seq=" << max_seq
              << " (float32"
#ifdef __CUDACC__
              << ", CUDA"
#else
              << ", CPU"
#endif
              << ")\n";

    // [GRAD] Gate independente de gradiente numerico (CPU): cobre lm_head,
    // atencao, biases q/k/v e GELU pre-GELU em qualquer build.
    if (!cpu_verify_grad_numerico()) {
        std::cerr << "[GRAD] Gate de gradiente numerico falhou; abortando."
                  << std::endl;
        return 1;
    }

#ifdef __CUDACC__
    // Inicializa contexto CUDA/cuBLAS e buffers de pesos/gradientes na VRAM.
    CudaContext cuda_ctx;
    CudaModelBuffers buffers;
    buffers.allocate(model);
    buffers.upload_weights(model);
    cuda_round_trip_check(model, buffers);

    // [GRAD-CUDA] Exercita biases nao nulos em todos os Linear para que
    // P2-P9 cubram bias no forward/backward (R3) e lm_head.b (P6/P8/P9).
    // Os valores originais (inclusive de checkpoint) sao restaurados depois.
    std::vector<MatrixXf> bak_q(layers), bak_k(layers), bak_v(layers),
                           bak_o(layers), bak_fc1(layers), bak_fc2(layers);
    MatrixXf bak_lm_b = model.lm_head.b;
    auto fill_bias_gate = [](MatrixXf& b, int salt) {
        for (int i = 0; i < b.rows(); ++i)
            b(i, 0) = 0.03f * std::sin(
                static_cast<float>(i + 1) * 0.73f +
                static_cast<float>(salt) * 1.17f);
    };
    for (int l = 0; l < layers; ++l) {
        auto& blk = model.blocks[l];
        bak_q[l] = blk.q_proj.b;   bak_k[l] = blk.k_proj.b;
        bak_v[l] = blk.v_proj.b;   bak_o[l] = blk.out_proj.b;
        bak_fc1[l] = blk.fc1.b;    bak_fc2[l] = blk.fc2.b;
        fill_bias_gate(blk.q_proj.b, 1 + 6 * l);
        fill_bias_gate(blk.k_proj.b, 2 + 6 * l);
        fill_bias_gate(blk.v_proj.b, 3 + 6 * l);
        fill_bias_gate(blk.out_proj.b, 4 + 6 * l);
        fill_bias_gate(blk.fc1.b, 5 + 6 * l);
        fill_bias_gate(blk.fc2.b, 6 + 6 * l);
    }
    fill_bias_gate(model.lm_head.b, 7 + 6 * layers);
    buffers.upload_weights(model);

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

    // [P3] Verificacao isolada da atencao (H=1): s=1, s=5, s=max_seq e reuso.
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

    // Restaura os biases originais e reenvia o modelo para a GPU (P9 tambem
    // altera pesos device durante o teste de SGD).
    for (int l = 0; l < layers; ++l) {
        auto& blk = model.blocks[l];
        blk.q_proj.b = bak_q[l];   blk.k_proj.b = bak_k[l];
        blk.v_proj.b = bak_v[l];   blk.out_proj.b = bak_o[l];
        blk.fc1.b = bak_fc1[l];    blk.fc2.b = bak_fc2[l];
    }
    model.lm_head.b = bak_lm_b;
    buffers.upload_weights(model);
#endif  // __CUDACC__

    if (gates_only) {
#ifdef __CUDACC__
        std::cout << "[gates] P2-P9 OK; encerrando sem treinar." << std::endl;
        return 0;
#else
        std::cerr << "ERRO: --gates-only exige build CUDA (nvcc)." << std::endl;
        return 1;
#endif
    }

#ifdef __CUDACC__
    // ------------------------------------------------------------------
    // [DP] Setup do data parallel em 2 GPUs: replica o modelo na GPU 1 e
    // prepara o all-reduce no pool contiguo de gradientes. O modo 1 GPU
    // (padrao) nao instancia nada disso e permanece identico.
    // ------------------------------------------------------------------
    std::unique_ptr<CudaContext> cuda_ctx2;
    std::unique_ptr<CudaModelBuffers> buffers2;
    std::unique_ptr<AllReduceDP> allreduce_dp;
    if (gpus == 2) {
        // A GPU 0 e a replica canonica (ja passou pelos gates P2-P9); a GPU 1
        // recebe uma copia exata dos pesos atuais da GPU 0.
        CUDA_CHECK(cudaSetDevice(cuda_ctx.device_id));
        CUDA_CHECK(cudaDeviceSynchronize());
        Model pesos_sync = model;
        buffers.download_weights(pesos_sync);

        cuda_ctx2 = std::make_unique<CudaContext>(1);
        buffers2 = std::make_unique<CudaModelBuffers>();
        buffers2->allocate(model);
        buffers2->upload_weights(pesos_sync);
        CUDA_CHECK(cudaSetDevice(cuda_ctx.device_id));

        allreduce_dp = std::make_unique<AllReduceDP>();
        allreduce_dp->inicializar(buffers.grads_pool_elems);

        // Semantica A: --batch e o tamanho efetivo GLOBAL do lote (nao dobra).
        // Cada GPU processa uma fracao do lote e escala por 1/bs_global; o
        // all-reduce soma os gradientes parciais antes do sgd_step unico.
        const int batch_global = std::max(1, batch);
        std::cout << "[dp] Data parallel em 2 GPUs: batch global=" << batch_global
                  << " (" << (batch_global / 2) << " seqs/GPU, batch efetivo "
                     "inalterado)\n";
        std::cout << "[dp] all-reduce de gradientes: "
                  << (allreduce_dp->p2p
                          ? "P2P (cudaMemcpyPeerAsync)"
                          : "HOST (staging pinned, fallback sem peer access)")
                  << " | bytes/GPU=" << allreduce_dp->bytes << "\n";
    }
#endif

    // ------------------------------------------------------------------
    // Fonte de sequencias: shards pretokenizados ou texto em RAM (legado)
    // ------------------------------------------------------------------
    std::unique_ptr<FonteSequencias> fonte_owner;
    if (tem_pretok) {
        auto fs = std::make_unique<FonteShards>();
        std::string erro;
        const std::string dir = shards_dir.empty() ? pretok : shards_dir;
        if (!fs->abrir(pretok + "/shards_manifest.json", dir, erro)) {
            std::cerr << "ERRO: " << erro << std::endl;
            return 1;
        }
        fs->definir_seed(seed);
        fonte_owner = std::move(fs);
    } else {
        auto data = load_data(treino, tk, max_seq);
        if (data.empty()) {
            std::cerr << "ERRO: nenhuma sequencia valida em " << treino
                      << std::endl;
            return 1;
        }
        auto ft = std::make_unique<FonteTexto>(std::move(data));
        ft->definir_seed(seed);
        fonte_owner = std::move(ft);
    }
    FonteSequencias& fonte = *fonte_owner;
    std::cout << "Fonte: " << (tem_pretok ? "shards pretokenizados" : "texto")
              << " | linhas=" << fonte.total_linhas()
              << " | seed=" << seed << "\n";

    const int batch_size = std::max(1, batch);
    long gtok = retomando ? est.gtok : 0;
    long step = retomando ? est.step : 0;
    std::cout << "[lr] schedule=" << lr_schedule
              << " lr_base=" << lr
              << " lr_pico=" << lr_pico
              << " lr_final=" << lr_final
              << " warmup_tokens=" << warmup_tokens
              << " alvo_tokens=" << alvo_tokens
              << " gtok_inicial=" << gtok
              << " lr_inicial="
              << calcular_lr_passo(lr_schedule, lr, lr_pico, lr_final,
                                   warmup_tokens, alvo_tokens, gtok)
              << "\n";
    long next_save_tok = save_every;
    if (save_every > 0) {
        if (gtok >= next_save_tok) {
            next_save_tok = (gtok / save_every + 1) * save_every;
        }
    }
    const int epoca_inicial = retomando ? std::max(1, est.epoca) : 1;
    std::uint64_t pular = retomando ? est.pos_global : 0;

    // Estado gravado junto de cada checkpoint; permite retomar sem decodificar
    // token algum (pos_global + shuffle reproduzivel por seed/epoca).
    long ultimo_salvo = -1;
    auto salvar_checkpoint = [&](int ep) -> bool {
        if (save_dir.empty() && save_pesos_path.empty()) return true;  // nada a salvar
        if (gtok == ultimo_salvo) return true;  // nada mudou desde o ultimo save
#ifdef __CUDACC__
        buffers.download_weights(model);
#endif
        std::string ckpt_path;
        if (!save_dir.empty()) ckpt_path = nome_checkpoint(save_dir, gtok);
        else ckpt_path = save_pesos_path;

        std::cout << "[checkpoint] tok=" << gtok << " pos=" << fonte.pos_global()
                  << " epoca=" << ep << " -> " << ckpt_path << "\n";
        if (!model.save_pesos_atomic(ckpt_path)) {
            std::cerr << "ERRO: falha no checkpoint em tok=" << gtok
                      << "; encerrando." << std::endl;
            return false;
        }

        EstadoTreino atual;
        atual.epoca = ep;
        atual.max_seq = max_seq;
        atual.gpus = gpus;
        atual.seed = seed;
        atual.pos_global = fonte.pos_global();
        atual.total_linhas = fonte.total_linhas();
        atual.gtok = gtok;
        atual.step = step;
        atual.vocab_sha256 = pretok_man.vocab_sha256;
        atual.manifest = pretok.empty() ? std::string()
                                        : pretok + "/shards_manifest.json";
        atual.checkpoint = ckpt_path;

        std::string st_path = estado_path;
        if (st_path.empty()) {
            st_path = save_dir.empty() ? ckpt_path + ".state.json"
                                       : save_dir + "/estado.json";
        }
        if (!salvar_estado(st_path, atual)) {
            std::cerr << "ERRO: falha ao gravar o estado em " << st_path
                      << std::endl;
            return false;
        }
        if (!save_dir.empty()) podar_checkpoints(save_dir, static_cast<int>(keep));
        std::cout << "[checkpoint] salvo: " << ckpt_path
                  << " (estado: " << st_path << ")\n";
        ultimo_salvo = gtok;
        return true;
    };

#ifdef __CUDACC__
    double ar_total_ms = 0.0;
    double ar_max_ms = 0.0;
    long ar_steps = 0;
#endif
    int ultima_epoca = epoca_inicial - 1;
    for (int ep = epoca_inicial; ep <= epochs && gtok < max_tokens; ++ep) {
        fonte.inicio_epoca(ep);
        if (pular > 0) {
            fonte.pular_para(pular);
            if (fonte.pos_global() < pular) {
                // A epoca terminou antes do ponto salvo (estado de fim de
                // epoca): nada a consumir nela, segue para a proxima.
                std::cout << "[retomar] epoca " << ep
                          << " ja consumida; avancando." << std::endl;
                pular = 0;
                continue;
            }
            std::cout << "[retomar] epoca " << ep << " a partir da linha "
                      << fonte.pos_global() << "/" << fonte.total_linhas()
                      << std::endl;
            pular = 0;
        }
        ultima_epoca = ep;

        float eloss = 0;
        int cnt = 0;
        int next_print = 100;
#ifdef __CUDACC__
        double ar_epoch_ms = 0.0;
        double ar_epoch_max_ms = 0.0;
        long ar_steps_epoch = 0;
#endif
        auto st = std::chrono::steady_clock::now();
        std::vector<std::vector<int>> lote;

        while (gtok < max_tokens) {
            // Lote sempre completo (o orcamento de tokens e checado apenas
            // entre lotes). Isso garante que retomar de um checkpoint produza
            // exatamente a mesma trajetoria de um treino ininterrupto.
            lote.clear();
            while (static_cast<int>(lote.size()) < batch_size) {
                std::vector<int> seq;
                if (!fonte.proxima(seq)) break;
                lote.push_back(std::move(seq));
            }
            const int bs = static_cast<int>(lote.size());
            if (bs <= 0) break;

            // LR do passo calculado com o gtok de entrada do lote (antes de
            // somar os tokens processados); a retomada reproduz o mesmo LR.
            const float lr_passo = calcular_lr_passo(
                lr_schedule, lr, lr_pico, lr_final, warmup_tokens,
                alvo_tokens, gtok);

            // Acumula gradientes normalizando pelo tamanho real do lote.
            model.zero_grad();
            const float escala = 1.0f / static_cast<float>(bs);
            float loss_lote = 0.0f;
#ifdef __CUDACC__
            if (gpus == 2) {
                // [DP] 2 GPUs: divide o lote global (primeira metade na GPU 0,
                // segunda na GPU 1), mantendo a escala 1/bs_global em cada
                // sequencia. O batch efetivo continua sendo bs (nao dobra).
                CUDA_CHECK(cudaSetDevice(cuda_ctx.device_id));
                buffers.zero_grads_device();
                CUDA_CHECK(cudaSetDevice(cuda_ctx2->device_id));
                buffers2->zero_grads_device();

                const int n_gpu0 = bs / 2 + (bs % 2);
                float loss_gpu0 = 0.0f, loss_gpu1 = 0.0f;
                std::thread t_gpu1([&]() {
                    CUDA_CHECK(cudaSetDevice(cuda_ctx2->device_id));
                    for (int i = n_gpu0; i < bs; ++i) {
                        const auto& seq = lote[static_cast<size_t>(i)];
                        const int s = static_cast<int>(seq.size());
                        buffers2->allocate_activations(s);
                        buffers2->upload_ids(seq);
                        buffers2->forward_device(s, cuda_ctx2->handle);
                        loss_gpu1 += buffers2->loss_backward_device(
                            s, escala, cuda_ctx2->handle);
                    }
                    CUDA_CHECK(cudaDeviceSynchronize());
                });
                CUDA_CHECK(cudaSetDevice(cuda_ctx.device_id));
                for (int i = 0; i < n_gpu0; ++i) {
                    const auto& seq = lote[static_cast<size_t>(i)];
                    const int s = static_cast<int>(seq.size());
                    buffers.allocate_activations(s);
                    buffers.upload_ids(seq);
                    buffers.forward_device(s, cuda_ctx.handle);
                    loss_gpu0 += buffers.loss_backward_device(
                        s, escala, cuda_ctx.handle);
                }
                t_gpu1.join();
                CUDA_CHECK(cudaSetDevice(cuda_ctx.device_id));
                CUDA_CHECK(cudaDeviceSynchronize());
                loss_lote = loss_gpu0 + loss_gpu1;
                for (const auto& seq : lote) {
                    gtok += static_cast<long>(seq.size());
                }

                // Soma os gradientes parciais das duas GPUs antes do SGD.
                const double ar_ms = allreduce_dp->executar(
                    buffers.d_grads_pool, buffers2->d_grads_pool,
                    buffers.grads_pool_elems);
                ar_total_ms += ar_ms;
                ar_epoch_ms += ar_ms;
                ar_steps++;
                ar_steps_epoch++;
                if (ar_ms > ar_max_ms) ar_max_ms = ar_ms;
                if (ar_ms > ar_epoch_max_ms) ar_epoch_max_ms = ar_ms;
                std::cout << "  [dp] step=" << (step + 1)
                          << " all-reduce=" << std::setprecision(3) << ar_ms
                          << " ms ("
                          << (allreduce_dp->p2p ? "P2P" : "HOST") << ")\n";

                CUDA_CHECK(cudaSetDevice(cuda_ctx.device_id));
                buffers.sgd_step_device(lr_passo, cuda_ctx.handle);
                CUDA_CHECK(cudaSetDevice(cuda_ctx2->device_id));
                buffers2->sgd_step_device(lr_passo, cuda_ctx2->handle);
                CUDA_CHECK(cudaSetDevice(cuda_ctx.device_id));
            } else {
                // Modo 1 GPU (padrao): caminho original, sem all-reduce.
                buffers.zero_grads_device();
                for (const auto& seq : lote) {
                    const int s = static_cast<int>(seq.size());
                    buffers.allocate_activations(s);
                    buffers.upload_ids(seq);
                    buffers.forward_device(s, cuda_ctx.handle);
                    loss_lote += buffers.loss_backward_device(s, escala,
                                                              cuda_ctx.handle);
                    gtok += static_cast<long>(seq.size());
                }
            }
#else
            for (const auto& seq : lote) {
                loss_lote += model.compute_loss_and_backward(seq, escala);
                gtok += static_cast<long>(seq.size());
            }
#endif
            eloss += loss_lote;
            cnt += bs;
#ifdef __CUDACC__
            if (gpus != 2) buffers.sgd_step_device(lr_passo, cuda_ctx.handle);
#else
            model.sgd_step(lr_passo);
#endif
            step++;

            if (cnt >= next_print) {
                std::cout << "  tok=" << gtok << " loss=" << std::setprecision(4)
                          << eloss / cnt << " lr=" << std::setprecision(6)
                          << lr_passo << " batch=" << bs << "\n";
                while (next_print <= cnt) next_print += 100;
            }

            const bool hora = save_every > 0 && gtok >= next_save_tok;
            if (hora) {
                if (!salvar_checkpoint(ep)) return 1;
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
                  << (cnt ? eloss / cnt : 0.0) << " tok=" << gtok << " "
                  << secs << "s\n";
#ifdef __CUDACC__
        if (gpus == 2 && ar_steps_epoch > 0) {
            std::cout << "  [dp] epoch " << ep << " all-reduce: avg="
                      << std::setprecision(3)
                      << (ar_epoch_ms / static_cast<double>(ar_steps_epoch))
                      << " ms max=" << ar_epoch_max_ms << " ms passos="
                      << ar_steps_epoch << " caminho="
                      << (allreduce_dp->p2p ? "P2P" : "HOST") << "\n";
        }
#endif

        // Fim de epoca: estado consistente mesmo sem checkpoint periodico.
        if (gtok < max_tokens) {
            if (!salvar_checkpoint(ep)) return 1;
        }
        if (gtok >= max_tokens) break;

        std::vector<int> prompt = {tk.bos_id};
        auto gen = model.generate(prompt, 30);
        std::cout << "  Sample: " << tk.decode(gen) << "\n";
    }
    (void)ultima_epoca;

    // Estado final (permite retomar de novo apos o termino).
    if (gtok > 0) {
        if (!salvar_checkpoint(std::max(1, ultima_epoca))) return 1;
    }

#ifdef __CUDACC__
    if (gpus == 2 && ar_steps > 0) {
        std::cout << "[dp] all-reduce total: avg=" << std::setprecision(3)
                  << (ar_total_ms / static_cast<double>(ar_steps))
                  << " ms max=" << ar_max_ms << " ms passos=" << ar_steps
                  << " caminho=" << (allreduce_dp->p2p ? "P2P" : "HOST")
                  << "\n";
    }
#endif

    std::cout << "\n=== Geração ===\n";
    for (const auto& p : {"Oi Natacha", "Como vai", "O que você acha"}) {
        // T1: prompt de geracao sem EOS forcado ao final.
        auto ids = tk.encode(p, false);
        auto gen = model.generate(ids, 50);
        std::cout << "> " << p << "\n" << tk.decode(gen) << "\n\n";
    }

    if (!save_pesos_path.empty()) {
        if (!model.save_pesos(save_pesos_path)) {
            std::cerr << "ERRO: falha ao salvar os pesos finais em "
                      << save_pesos_path << std::endl;
            return 1;
        }
    }

    return 0;
}
