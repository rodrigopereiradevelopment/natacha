#include <iostream>
#include <Eigen/Dense>
#include <cmath>
#include <vector>

using namespace Eigen;
using namespace std;

// Função auxiliar para o Softmax (estável)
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

/**
 * Single-Head Attention: recebe Q, K, V já projetados
 * e aplica máscara causal + softmax estável.
 * 
 * @param Q Matriz de queries (seq_len x d_k)
 * @param K Matriz de keys   (seq_len x d_k)
 * @param V Matriz de values (seq_len x d_v)
 * @return  Matriz de saída (seq_len x d_v)
 */
MatrixXd single_head_attention(
    const Eigen::MatrixXd& Q,
    const Eigen::MatrixXd& K,
    const Eigen::MatrixXd& V
) {
    int seq_len = Q.rows();
    int d_k = K.cols();
    
    // 1. Calcula scores: Q * K^T / sqrt(d_k)
    MatrixXd scores = (Q * K.transpose()) / std::sqrt(static_cast<double>(d_k));
    
    // 2. Máscara causal (impede olhar para o futuro)
    for (int i = 0; i < seq_len; ++i) {
        for (int j = i + 1; j < seq_len; ++j) {
            scores(i, j) = -1e9;
        }
    }
    
    // 3. Softmax para obter pesos de atenção
    MatrixXd A = softmax_estavel(scores);
    
    // 4. Saída: Pesos * V
    return A * V;
}

// Forward Pass
struct Cache {
    MatrixXd Q, K, V, S, A;
    MatrixXd input;
};

MatrixXd forward(const MatrixXd& input, const MatrixXd& Wq, const MatrixXd& Wk, const MatrixXd& Wv, Cache& cache) {
    cache.input = input;
    cache.Q = input * Wq;
    cache.K = input * Wk;
    cache.V = input * Wv;

    int seq_len = input.rows();
    int d_k = cache.K.cols();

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

// Backward Pass
void backward(const MatrixXd& dO, Cache& cache, 
              MatrixXd& dWq, MatrixXd& dWk, MatrixXd& dWv) {
    // 1. Gradiente de V
    MatrixXd dV = cache.A.transpose() * dO;

    // 2. Gradiente de A
    MatrixXd dA = dO * cache.V.transpose();

    // 3. Gradiente do Softmax (dS)
    MatrixXd dS(cache.A.rows(), cache.A.cols());
    for (int i = 0; i < cache.A.rows(); ++i) {
        for (int j = 0; j < cache.A.cols(); ++j) {
            double soma = 0.0;
            for (int k = 0; k < cache.A.cols(); ++k) {
                soma += dA(i, k) * cache.A(i, k);
            }
            dS(i, j) = cache.A(i, j) * (dA(i, j) - soma);
        }
    }

    // 4. Gradiente de S (ajuste da escala)
    int d_k = cache.K.cols();
    dS = dS / std::sqrt(static_cast<double>(d_k));

    // 5. Gradientes de Q e K
    MatrixXd dQ = dS * cache.K;
    MatrixXd dK = dS.transpose() * cache.Q;

    // 6. Gradientes dos Pesos
    dWq = cache.input.transpose() * dQ;
    dWk = cache.input.transpose() * dK;
    dWv = cache.input.transpose() * dV;
}

// Teste Numérico de Gradiente
void testar_gradiente() {
    cout << "=== TESTE DE GRADIENTE NUMERICO ===" << endl;
    
    // 1. Setup
    MatrixXd input(3, 4);
    input << 1.0, 0.5, 0.1, 0.0,
             0.2, 1.0, 0.3, 0.8,
             0.0, 0.1, 1.0, 0.5;
    
    MatrixXd Wq = MatrixXd::Random(4, 4);
    MatrixXd Wk = MatrixXd::Random(4, 4);
    MatrixXd Wv = MatrixXd::Random(4, 4);

    // 2. Forward e Backward
    Cache cache;
    MatrixXd O = forward(input, Wq, Wk, Wv, cache);

    // Suponha uma perda fictícia: L = sum(O)
    MatrixXd dO = MatrixXd::Ones(O.rows(), O.cols());

    MatrixXd dWq(4, 4), dWk(4, 4), dWv(4, 4);
    backward(dO, cache, dWq, dWk, dWv);

    // 3. Teste Numérico (perturba um peso de Wq)
    double epsilon = 1e-5;
    double erro_max = 0.0;

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            // Salva o valor original
            double original = Wq(i, j);

            // Perturba +epsilon
            Wq(i, j) = original + epsilon;
            Cache cache_plus;
            MatrixXd O_plus = forward(input, Wq, Wk, Wv, cache_plus);
            double L_plus = O_plus.sum();

            // Perturba -epsilon
            Wq(i, j) = original - epsilon;
            Cache cache_minus;
            MatrixXd O_minus = forward(input, Wq, Wk, Wv, cache_minus);
            double L_minus = O_minus.sum();

            // Restaura
            Wq(i, j) = original;

            // Gradiente numérico
            double grad_num = (L_plus - L_minus) / (2.0 * epsilon);
            double grad_analitico = dWq(i, j);

            double erro = std::abs(grad_num - grad_analitico);
            if (erro > erro_max) erro_max = erro;

            cout << "Wq(" << i << "," << j << "): Num=" << grad_num 
                 << " Analitico=" << grad_analitico 
                 << " Erro=" << erro << endl;
        }
    }

    cout << "\nErro maximo: " << erro_max << endl;
    if (erro_max < 1e-4) {
        cout << "[OK] Gradiente validado!" << endl;
    } else {
        cout << "[ERRO] Gradiente incorreto." << endl;
    }
}

/**
 * Backward do single-head attention.
 * 
 * @param Q     Queries usadas no forward (seq_len x d_k)
 * @param K     Keys usadas no forward (seq_len x d_k)
 * @param V     Values usadas no forward (seq_len x d_v)
 * @param A     Pesos de atenção salvos (seq_len x seq_len)
 * @param dO    Gradiente da saída (seq_len x d_v)
 * @param dQ    Gradiente de Q (seq_len x d_k)  [saída]
 * @param dK    Gradiente de K (seq_len x d_k)  [saída]
 * @param dV    Gradiente de V (seq_len x d_v)  [saída]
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
) {
    int seq_len = Q.rows();
    int d_k = K.cols();
    int d_v = V.cols();

    // 1. Gradiente de V: dV = A^T * dO   (d_v x seq_len * seq_len x d_v = d_v x d_v)
    dV = A.transpose() * dO;

    // 2. Gradiente de A: dA = dO * V^T   (seq_len x d_v * d_v x seq_len = seq_len x seq_len)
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
    dQ = dS * K;                    // (seq_len x d_k)
    dK = dS.transpose() * Q;        // (d_k x seq_len)
}

/**
 * Self-attention original: projeta o input em Q, K, V e aplica a
 * single-head attention com máscara causal + softmax estável.
 *
 * Mantida para compatibilidade (declarada em AttentionLayer.hpp).
 */
MatrixXd self_attention(
    const Eigen::MatrixXd& input,
    const Eigen::MatrixXd& Wq,
    const Eigen::MatrixXd& Wk,
    const Eigen::MatrixXd& Wv
) {
    MatrixXd Q = input * Wq;
    MatrixXd K = input * Wk;
    MatrixXd V = input * Wv;
    return single_head_attention(Q, K, V);
}