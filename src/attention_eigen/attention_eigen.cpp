#include "attention_eigen.hpp"
#include <Eigen/Dense>
#include <cmath>
#include <iostream>

using namespace Eigen;
using namespace std;

namespace attention_eigen {

// ============================================================================
// Softmax estável (row-wise)
// ============================================================================
MatrixXd softmax_estavel(const MatrixXd& scores) {
    MatrixXd exp_scores(scores.rows(), scores.cols());
    for (int i = 0; i < scores.rows(); ++i) {
        double max_val = scores.row(i).maxCoeff();
        for (int j = 0; j < scores.cols(); ++j) {
            exp_scores(i, j) = std::exp(scores(i, j) - max_val);
        }
        double soma = exp_scores.row(i).sum();
        for (int j = 0; j < scores.cols(); ++j) {
            exp_scores(i, j) /= soma;
        }
    }
    return exp_scores;
}

// ============================================================================
// Forward pass
// ============================================================================

MatrixXd forward(
    const MatrixXd& input,
    const MatrixXd& Wq,
    const MatrixXd& Wk,
    const MatrixXd& Wv,
    Cache& cache
) {
    cache.input = input;
    cache.seq_len = input.rows();
    cache.d_model = input.cols();
    cache.d_k = Wq.cols();
    cache.d_v = Wv.cols();
    
    // Projeções lineares
    cache.Q = input * Wq;  // [seq_len x d_k]
    cache.K = input * Wk;  // [seq_len x d_k]
    cache.V = input * Wv;  // [seq_len x d_v]
    
    cache.d_k = cache.K.cols();
    cache.d_v = cache.V.cols();
    cache.d_model = input.cols();
    
    int seq_len = cache.seq_len;
    int d_k = cache.d_k;
    
    // Scores: Q * K^T / sqrt(d_k)
    cache.S = (cache.Q * cache.K.transpose()) / std::sqrt(static_cast<double>(d_k));
    
    // Máscara Causal
    for (int i = 0; i < seq_len; ++i) {
        for (int j = i + 1; j < seq_len; ++j) {
            cache.S(i, j) = -1e9;
        }
    }
    
    cache.A = softmax_estavel(cache.S);
    return cache.A * cache.V;
}

MatrixXd single_head_attention(
    const MatrixXd& Q,
    const MatrixXd& K,
    const MatrixXd& V
) {
    int seq_len = Q.rows();
    int d_k = K.cols();
    
    MatrixXd scores = (Q * K.transpose()) / std::sqrt(static_cast<double>(K.cols()));
    
    // Máscara causal
    for (int i = 0; i < seq_len; ++i) {
        for (int j = i + 1; j < seq_len; ++j) {
            scores(i, j) = -1e9;
        }
    }
    
    MatrixXd A = softmax_estavel(scores);
    return A * V;
}

MatrixXd forward_seq1(const MatrixXd& v) {
    return v;
}

// ============================================================================
// Backward pass
// ============================================================================

void single_head_attention_backward(
    const MatrixXd& Q,
    const MatrixXd& K,
    const MatrixXd& V,
    const MatrixXd& A,
    const MatrixXd& dO,
    MatrixXd& dQ,
    MatrixXd& dK,
    MatrixXd& dV
) {
    int seq_len = Q.rows();
    int d_k = K.cols();
    int d_v = V.cols();
    
    // 1. Gradiente de V: dV = A^T * dO
    dV = A.transpose() * dO;
    
    // 2. Gradiente de A: dA = dO * V^T
    MatrixXd dA = dO * V.transpose();
    
    // 3. Gradiente do softmax: dS_ij = A_ij * (dA_ij - sum_k(dA_ik * A_ik))
    MatrixXd dS(A.rows(), A.cols());
    for (int i = 0; i < A.rows(); ++i) {
        double soma = 0.0;
        for (int k = 0; k < A.cols(); ++k) {
            soma += dA(i, k) * A(i, k);
        }
        for (int j = 0; j < A.cols(); ++j) {
            dS(i, j) = A(i, j) * (dA(i, j) - soma);
        }
    }
    
    // 4. Gradiente dos scores: ajuste da escala 1/sqrt(d_k)
    dS = dS / std::sqrt(static_cast<double>(d_k));
    
    // 5. Gradientes de Q e K
    dQ = dS * K;
    dK = dS.transpose() * Q;
}

void backward(
    const MatrixXd& dO,
    const Cache& cache,
    MatrixXd& dWq,
    MatrixXd& dWk,
    MatrixXd& dWv
) {
    int seq_len = cache.seq_len;
    int d_model = cache.d_model;
    int d_k = cache.d_k;
    int d_v = cache.d_v;
    
    // 1. Gradiente de V: dV = A^T * dO
    MatrixXd dV = cache.A.transpose() * dO;
    
    // 2. Gradiente de A: dA = dO * V^T
    MatrixXd dA = dO * cache.V.transpose();
    
    // 3. Gradiente do softmax: dS_ij = A_ij * (dA_ij - sum_k(dA_ik * A_ik))
    MatrixXd dS(cache.A.rows(), cache.A.cols());
    for (int i = 0; i < cache.A.rows(); ++i) {
        double soma = 0.0;
        for (int k = 0; k < cache.A.cols(); ++k) {
            soma += dA(i, k) * cache.A(i, k);
        }
        for (int j = 0; j < cache.A.cols(); ++j) {
            dS(i, j) = cache.A(i, j) * (dA(i, j) - soma);
        }
    }
    
    // 4. Gradiente dos scores: ajuste da escala 1/sqrt(d_k)
    dS = dS / std::sqrt(static_cast<double>(cache.d_k));
    
    // 5. Gradientes de Q e K
    MatrixXd dQ = dS * cache.K;
    MatrixXd dK = dS.transpose() * cache.Q;
    
    // 6. Gradientes dos pesos
    dWq = cache.input.transpose() * dQ;
    dWk = cache.input.transpose() * dK;
    dWv = cache.input.transpose() * dV;
}

} // namespace attention_eigen