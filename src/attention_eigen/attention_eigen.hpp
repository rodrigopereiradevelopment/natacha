#pragma once

#include <Eigen/Dense>
#include <vector>

/**
 * @file attention_eigen.hpp
 * @brief Single-head attention implementation using Eigen (matrizes 2D).
 * 
 * Implementação baseada no AttentionLayer.cpp original (validada por gradiente numérico),
 * mas usando Eigen::MatrixXD para operações matriciais 2D (seq_len x dim).
 * 
 * Formas dos tensores (single-head):
 *   - Input:     [seq_len x d_model]
 *   - Wq, Wk:    [d_model x d_k]
 *   - Wv:        [d_model x d_v]
 *   - Q, K:      [seq_len x d_k]
 *   - V:         [seq_len x d_v]
 *   - Scores:    [seq_len x seq_len]
 *   - A (atenção): [seq_len x seq_len]
 *   - Output:    [seq_len x d_v]
 */

#pragma once

#include <Eigen/Dense>
#include <vector>

using Eigen::MatrixXd;

namespace attention_eigen {

// ============================================================================
// Softmax estável (row-wise)
// ============================================================================
Eigen::MatrixXd softmax_estavel(const Eigen::MatrixXd& scores);

// ============================================================================
// Cache do forward pass (necessário para backward)
// ============================================================================
struct Cache {
    Eigen::MatrixXd Q, K, V;      // Projeções: [seq_len x d_k], [seq_len x d_k], [seq_len x d_v]
    Eigen::MatrixXd S;            // Scores antes do softmax: [seq_len x seq_len]
    Eigen::MatrixXd A;            // Pesos de atenção após softmax: [seq_len x seq_len]
    Eigen::MatrixXd input;        // Input original: [seq_len x d_model]
    int seq_len = 0;
    int d_model = 0;
    int d_k = 0;
    int d_v = 0;
};

// ============================================================================
// Forward pass
// ============================================================================

/**
 * Forward pass do single-head attention com máscara causal.
 * 
 * @param input  Input [seq_len x d_model]
 * @param Wq     Peso de query [d_model x d_k]
 * @param Wk     Peso de key   [d_model x d_k]
 * @param Wv     Peso de value [d_model x d_v]
 * @param cache  Cache populado com Q, K, V, S, A, input (para backward)
 * @return       Output [seq_len x d_v]
 */
Eigen::MatrixXd forward(
    const Eigen::MatrixXd& input,
    const Eigen::MatrixXd& Wq,
    const Eigen::MatrixXd& Wk,
    const Eigen::MatrixXd& Wv,
    Cache& cache
);

/**
 * Single-head attention com Q, K, V já projetados (para testes de backward isolado).
 * 
 * @param Q [seq_len x d_k]
 * @param K [seq_len x d_k]
 * @param V [seq_len x d_v]
 * @return  Output [seq_len x d_v]
 */
Eigen::MatrixXd single_head_attention(
    const Eigen::MatrixXd& Q,
    const Eigen::MatrixXd& K,
    const Eigen::MatrixXd& V
);

// ============================================================================
// Backward pass
// ============================================================================

/**
 * Backward pass do single-head attention (com Q, K, V já projetados).
 * 
 * @param Q     [seq_len x d_k]
 * @param K     [seq_len x d_k]
 * @param V     [seq_len x d_v]
 * @param A     Pesos de atenção [seq_len x seq_len]
 * @param dO    Gradiente da saída [seq_len x d_v]
 * @param dQ    [out] Gradiente de Q [seq_len x d_k]
 * @param dK    [out] Gradiente de K [seq_len x d_k]
 * @param dV    [out] Gradiente de V [seq_len x d_v]
 */
void single_head_attention_backward(
    const Eigen::MatrixXd& Q,
    const Eigen::MatrixXd& K,
    const Eigen::MatrixXd& V,
    const Eigen::MatrixXd& A,
    const Eigen::MatrixXd& dO,
    Eigen::MatrixXd& dQ,
    Eigen::MatrixXd& dK,
    Eigen::MatrixXd& dV
);

/**
 * Backward pass completo (com projeções lineares) usando Cache.
 * 
 * @param dO       Gradiente da saída [seq_len x d_v]
 * @param cache    Cache do forward (contém Q, K, V, A, input)
 * @param dWq      [out] Gradiente de Wq [d_model x d_k]
 * @param dWk      [out] Gradiente de Wk [d_model x d_k]
 * @param dWv      [out] Gradiente de Wv [d_model x d_v]
 */
void backward(
    const Eigen::MatrixXd& dO,
    const Cache& cache,
    Eigen::MatrixXd& dWq,
    Eigen::MatrixXd& dWk,
    Eigen::MatrixXd& dWv
);

// ============================================================================
// Softmax estável (exportada para testes)
// ============================================================================
Eigen::MatrixXd softmax_estavel(const Eigen::MatrixXd& scores);

// ============================================================================
// Caso especial: seq_len = 1 (deve retornar V)
// ============================================================================
/**
 * Forward com seq_len = 1 deve retornar V (tolerância 1e-12).
 */
Eigen::MatrixXd forward_seq1(const Eigen::MatrixXd& v);

} // namespace attention_eigen