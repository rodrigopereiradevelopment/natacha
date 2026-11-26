#include "attention_eigen.hpp"
#include "../../src/attention/AttentionLayer.hpp"
#include <iostream>
#include <iomanip>
#include <cmath>
#include <random>

using namespace Eigen;
using namespace std;
using namespace attention_eigen;

// ============================================================================
// Utilitários de teste
// ============================================================================

double max_abs_diff(const MatrixXd& a, const MatrixXd& b) {
    double max_diff = 0.0;
    for (int i = 0; i < a.rows(); ++i) {
        for (int j = 0; j < a.cols(); ++j) {
            double diff = std::abs(a(i, j) - b(i, j));
            if (diff > max_diff) max_diff = diff;
        }
    }
    return max_diff;
}

void print_matrix(const string& name, const MatrixXd& m) {
    cout << name << " (" << m.rows() << "x" << m.cols() << "):\n" << m << "\n\n";
}

// ============================================================================
// Teste A: Gradiente numérico para Wq, Wk, Wv
// ============================================================================
void test_gradient_numerico() {
    cout << "=== TESTE A: Gradiente Numerico (Wq, Wk, Wv) ===\n\n";
    
    MatrixXd input(3, 4);
    input << 1.0, 0.5, 0.1, 0.0,
             0.2, 1.0, 0.3, 0.8,
             0.0, 0.1, 1.0, 0.5;
    
    MatrixXd Wq = MatrixXd::Random(4, 4);
    MatrixXd Wk = MatrixXd::Random(4, 4);
    MatrixXd Wv = MatrixXd::Random(4, 4);
    
    Cache cache;
    MatrixXd O = forward(input, Wq, Wk, Wv, cache);
    
    MatrixXd dWq(4, 4), dWk(4, 4), dWv(4, 4);
    backward(MatrixXd::Ones(O.rows(), O.cols()), cache, dWq, dWk, dWv);
    
    cout << "=== Gradiente Wq ===\n";
    double erro_max_Wq = 0.0;
    double eps = 1e-5;
    
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double original = Wq(i, j);
            
            Wq(i, j) = original + eps;
            Cache c1;
            double L_plus = forward(input, Wq, Wk, Wv, c1).sum();
            
            Wq(i, j) = original - eps;
            Cache c2;
            double L_minus = forward(input, Wq, Wk, Wv, c2).sum();
            
            Wq(i, j) = original;
            
            double grad_num = (L_plus - L_minus) / (2.0 * eps);
            double grad_analitico = dWq(i, j);
            double erro = std::abs(grad_num - grad_analitico);
            
            if (erro > 0) {
                cout << "Wq(" << i << "," << j << "): Num=" << grad_num 
                     << " Ana=" << grad_analitico << " Erro=" << erro << endl;
            }
            if (erro > erro_max_Wq) erro_max_Wq = erro;
        }
    }
    cout << "Erro maximo Wq: " << erro_max_Wq << "\n\n";
    
    cout << "=== Gradiente Wk ===\n";
    double erro_max_Wk = 0.0;
    
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double original = Wk(i, j);
            
            Wk(i, j) = original + eps;
            Cache c1;
            double L_plus = forward(input, Wq, Wk, Wv, c1).sum();
            
            Wk(i, j) = original - eps;
            Cache c2;
            double L_minus = forward(input, Wq, Wk, Wv, c2).sum();
            
            Wk(i, j) = original;
            
            double grad_num = (L_plus - L_minus) / (2.0 * eps);
            double grad_analitico = dWk(i, j);
            double erro = std::abs(grad_num - grad_analitico);
            
            if (erro > 0) {
                cout << "Wk(" << i << "," << j << "): Num=" << grad_num 
                     << " Ana=" << grad_analitico << " Erro=" << erro << endl;
            }
            if (erro > erro_max_Wk) erro_max_Wk = erro;
        }
    }
    cout << "Erro maximo Wk: " << erro_max_Wk << "\n\n";
    
    cout << "=== Gradiente Wv ===\n";
    double erro_max_Wv = 0.0;
    
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double original = Wv(i, j);
            
            Wv(i, j) = original + eps;
            Cache c1;
            double L_plus = forward(input, Wq, Wk, Wv, c1).sum();
            
            Wv(i, j) = original - eps;
            Cache c2;
            double L_minus = forward(input, Wq, Wk, Wv, c2).sum();
            
            Wv(i, j) = original;
            
            double grad_num = (L_plus - L_minus) / (2.0 * eps);
            double grad_analitico = dWv(i, j);
            double erro = std::abs(grad_num - grad_analitico);
            
            if (erro > 0) {
                cout << "Wv(" << i << "," << j << "): Num=" << grad_num 
                     << " Ana=" << grad_analitico << " Erro=" << erro << endl;
            }
            if (erro > erro_max_Wv) erro_max_Wv = erro;
        }
    }
    cout << "Erro maximo Wv: " << erro_max_Wv << "\n\n";
    
    bool passou = (erro_max_Wq < 1e-4) && (erro_max_Wk < 1e-4) && (erro_max_Wv < 1e-4);
    cout << "=== RESULTADO TESTE A ===\n";
    cout << "Wq max erro: " << erro_max_Wq << " " << (erro_max_Wq < 1e-4 ? "[OK]" : "[FAIL]") << "\n";
    cout << "Wk max erro: " << erro_max_Wk << " " << (erro_max_Wk < 1e-4 ? "[OK]" : "[FAIL]") << "\n";
    cout << "Wv max erro: " << erro_max_Wv << " " << (erro_max_Wv < 1e-4 ? "[OK]" : "[FAIL]") << "\n";
    cout << "Resultado: " << (passou ? "PASSOU" : "FALHOU") << "\n\n";
}

// ============================================================================
// Teste B: Borda seq_len = 1
// ============================================================================
void test_borda_seq1() {
    cout << "\n=== TESTE B: Borda seq_len = 1 ===\n\n";
    
    MatrixXd v = MatrixXd::Random(1, 4);
    MatrixXd result = forward_seq1(v);
    
    double diff = max_abs_diff(result, v);
    cout << "Input V:\n" << v << "\n";
    cout << "Output:\n" << result << "\n";
    cout << "Diferenca maxima: " << diff << "\n";
    
    bool passou = diff < 1e-12;
    cout << "Resultado: " << (passou ? "PASSOU" : "FALHOU") << " (tol=1e-12)\n\n";
}

// ============================================================================
// Teste C: Comparacao com src/attention/
// ============================================================================
void test_comparacao_pura() {
    cout << "\n=== TESTE C: Comparacao com src/attention/ (seq_len > 1) ===\n\n";
    
    int seq_lens[] = {3, 8};
    
    for (int s = 0; s < 2; ++s) {
        int seq_len = seq_lens[s];
        
        MatrixXd input = MatrixXd::Random(seq_len, 4);
        MatrixXd Wq = MatrixXd::Random(4, 4);
        MatrixXd Wk = MatrixXd::Random(4, 4);
        MatrixXd Wv = MatrixXd::Random(4, 4);
        
        Cache cache_nosso;
        MatrixXd out_nosso = forward(input, Wq, Wk, Wv, cache_nosso);
        
        MatrixXd out_original = self_attention(input, Wq, Wk, Wv);
        
        double diff = max_abs_diff(out_original, out_nosso);
        
        cout << "Seq_len=" << seq_len
             << ": attention_eigen::forward vs self_attention | erro_max="
             << setprecision(17) << diff << " "
             << (diff < 1e-6 ? "[OK]" : "[FAIL]") << "\n";
    }
    
    bool passou = true;
    for (int s = 0; s < 2; ++s) {
        int seq_len = seq_lens[s];
        MatrixXd input = MatrixXd::Random(seq_len, 4);
        MatrixXd Wq = MatrixXd::Random(4, 4);
        MatrixXd Wk = MatrixXd::Random(4, 4);
        MatrixXd Wv = MatrixXd::Random(4, 4);
        Cache cache;
        MatrixXd out_nosso = forward(input, Wq, Wk, Wv, cache);
        MatrixXd out_original = self_attention(input, Wq, Wk, Wv);
        double diff = max_abs_diff(out_original, out_nosso);
        if (diff >= 1e-6) passou = false;
    }
    cout << "Resultado: " << (passou ? "PASSOU" : "FALHOU") << " (tol=1e-6)\n\n";
}

// ============================================================================
// Teste D: Gradiente numerico completo (Wq, Wk, Wv e input) com valores aleatorios
// ============================================================================
void test_gradiente_completo() {
    cout << "\n=== TESTE D: Gradiente Numerico Completo (Wq, Wk, Wv, W_input) ===\n\n";
    
    MatrixXd input(4, 4);
    input << 1.0, 0.5, 0.1, 0.0,
             0.2, 1.0, 0.3, 0.8,
             0.0, 0.1, 1.0, 0.5,
             0.5, 0.2, 0.8, 0.3;
    
    MatrixXd Wq = MatrixXd::Random(4, 4);
    MatrixXd Wk = MatrixXd::Random(4, 4);
    MatrixXd Wv = MatrixXd::Random(4, 4);
    
    Cache cache;
    MatrixXd O = forward(input, Wq, Wk, Wv, cache);
    
    MatrixXd dWq(4, 4), dWk(4, 4), dWv(4, 4);
    backward(MatrixXd::Ones(O.rows(), O.cols()), cache, dWq, dWk, dWv);
    
    cout << "=== Gradiente Wq ===\n";
    double erro_max_Wq = 0.0;
    double eps = 1e-5;
    
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double original = Wq(i, j);
            
            Wq(i, j) = original + eps;
            Cache c1;
            double L_plus = forward(input, Wq, Wk, Wv, c1).sum();
            
            Wq(i, j) = original - eps;
            Cache c2;
            double L_minus = forward(input, Wq, Wk, Wv, c2).sum();
            
            Wq(i, j) = original;
            
            double grad_num = (L_plus - L_minus) / (2.0 * eps);
            double grad_analitico = dWq(i, j);
            double erro = std::abs(grad_num - grad_analitico);
            
            if (erro > 0) {
                cout << "Wq(" << i << "," << j << "): Num=" << grad_num 
                     << " Ana=" << grad_analitico << " Erro=" << erro << endl;
            }
            if (erro > erro_max_Wq) erro_max_Wq = erro;
        }
    }
    cout << "Erro maximo Wq: " << erro_max_Wq << "\n\n";
    
    cout << "=== Gradiente Wk ===\n";
    double erro_max_Wk = 0.0;
    
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double original = Wk(i, j);
            
            Wk(i, j) = original + eps;
            Cache c1;
            double L_plus = forward(input, Wq, Wk, Wv, c1).sum();
            
            Wk(i, j) = original - eps;
            Cache c2;
            double L_minus = forward(input, Wq, Wk, Wv, c2).sum();
            
            Wk(i, j) = original;
            
            double grad_num = (L_plus - L_minus) / (2.0 * eps);
            double grad_analitico = dWk(i, j);
            double erro = std::abs(grad_num - grad_analitico);
            
            if (erro > 0) {
                cout << "Wk(" << i << "," << j << "): Num=" << grad_num 
                     << " Ana=" << grad_analitico << " Erro=" << erro << endl;
            }
            if (erro > erro_max_Wk) erro_max_Wk = erro;
        }
    }
    cout << "Erro maximo Wk: " << erro_max_Wk << "\n\n";
    
    cout << "=== Gradiente Wv ===\n";
    double erro_max_Wv = 0.0;
    
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double original = Wv(i, j);
            
            Wv(i, j) = original + eps;
            Cache c1;
            double L_plus = forward(input, Wq, Wk, Wv, c1).sum();
            
            Wv(i, j) = original - eps;
            Cache c2;
            double L_minus = forward(input, Wq, Wk, Wv, c2).sum();
            
            Wv(i, j) = original;
            
            double grad_num = (L_plus - L_minus) / (2.0 * eps);
            double grad_analitico = dWv(i, j);
            double erro = std::abs(grad_num - grad_analitico);
            
            if (erro > 0) {
                cout << "Wv(" << i << "," << j << "): Num=" << grad_num 
                     << " Ana=" << grad_analitico << " Erro=" << erro << endl;
            }
            if (erro > erro_max_Wv) erro_max_Wv = erro;
        }
    }
    cout << "Erro maximo Wv: " << erro_max_Wv << "\n\n";
    
    cout << "=== Gradiente w.r.t. entrada (input) ===\n";
    double erro_max_input = 0.0;

    // Gradiente analitico da entrada para L = sum(O):
    //   dO = 1
    //   dQ, dK, dV = single_head_attention_backward(Q, K, V, A, dO)
    //   dX = dQ * Wq^T + dK * Wk^T + dV * Wv^T
    MatrixXd dO = MatrixXd::Ones(O.rows(), O.cols());
    MatrixXd dQ, dK, dV;
    attention_eigen::single_head_attention_backward(cache.Q, cache.K, cache.V, cache.A,
                                                    dO, dQ, dK, dV);
    MatrixXd dX_analitico = dQ * Wq.transpose()
                          + dK * Wk.transpose()
                          + dV * Wv.transpose();

    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            double original = input(i, j);

            input(i, j) = original + eps;
            Cache c1;
            double L_plus = forward(input, Wq, Wk, Wv, c1).sum();

            input(i, j) = original - eps;
            Cache c2;
            double L_minus = forward(input, Wq, Wk, Wv, c2).sum();

            input(i, j) = original;

            double grad_num = (L_plus - L_minus) / (2.0 * eps);
            double grad_analitico = dX_analitico(i, j);
            double erro = std::abs(grad_num - grad_analitico);

            cout << "Input(" << i << "," << j << "): Num=" << setprecision(17) << grad_num
                 << " Ana=" << setprecision(17) << grad_analitico
                 << " Erro=" << setprecision(17) << erro << endl;
            if (erro > erro_max_input) erro_max_input = erro;
        }
    }
    cout << "Erro maximo input: " << setprecision(17) << erro_max_input
         << " " << (erro_max_input < 1e-4 ? "[OK]" : "[FAIL]") << "\n\n";

    bool passou = (erro_max_Wq < 1e-4) && (erro_max_Wk < 1e-4) &&
                  (erro_max_Wv < 1e-4) && (erro_max_input < 1e-4);
    cout << "=== RESULTADO TESTE D ===\n";
    cout << "Wq max erro: " << erro_max_Wq << " " << (erro_max_Wq < 1e-4 ? "[OK]" : "[FAIL]") << "\n";
    cout << "Wk max erro: " << erro_max_Wk << " " << (erro_max_Wk < 1e-4 ? "[OK]" : "[FAIL]") << "\n";
    cout << "Wv max erro: " << erro_max_Wv << " " << (erro_max_Wv < 1e-4 ? "[OK]" : "[FAIL]") << "\n";
    cout << "Input max erro: " << erro_max_input << " " << (erro_max_input < 1e-4 ? "[OK]" : "[FAIL]") << "\n";
    cout << "Resultado: " << (passou ? "PASSOU" : "FALHOU") << "\n\n";
}

// ============================================================================
// Teste d: Mascara causal (seq_len 3 e 5)
// ============================================================================
void test_mascara_causal() {
    cout << "\n=== TESTE D: Mascara Causal ===\n\n";
    
    int seq_lens[] = {3, 5};
    bool passou = true;
    
    for (int s = 0; s < 2; ++s) {
        int seq_len = seq_lens[s];
        
        MatrixXd input = MatrixXd::Random(seq_len, 4);
        MatrixXd Wq = MatrixXd::Random(4, 4);
        MatrixXd Wk = MatrixXd::Random(4, 4);
        MatrixXd Wv = MatrixXd::Random(4, 4);
        
        Cache cache;
        forward(input, Wq, Wk, Wv, cache);
        
        MatrixXd A = cache.A;

        cout << "Matriz A (seq_len=" << seq_len << "):\n"
             << setprecision(6) << A << "\n\n";

        double max_acima_diagonal = 0.0;
        for (int i = 0; i < seq_len; ++i) {
            for (int j = i + 1; j < seq_len; ++j) {
                double val = std::abs(A(i, j));
                if (val > max_acima_diagonal) max_acima_diagonal = val;
            }
        }
        
        double max_dev_linha = 0.0;
        for (int i = 0; i < seq_len; ++i) {
            double soma_linha = A.row(i).sum();
            double dev = std::abs(soma_linha - 1.0);
            if (dev > max_dev_linha) max_dev_linha = dev;
        }
        
        cout << "Seq_len=" << seq_len << ": max_acima_diagonal=" << setprecision(17) << max_acima_diagonal 
             << " | max_dev_linha=" << setprecision(17) << max_dev_linha << "\n";
        
        if (max_acima_diagonal > 1e-12 || max_dev_linha > 1e-12) passou = false;
    }
    
    cout << "Resultado: " << (passou ? "PASSOU" : "FALHOU") << " (tol=1e-12)\n\n";
}

// ============================================================================
// Teste E: Entradas grandes (x100) - sem NaN/Inf, linhas somam 1
// ============================================================================
void test_estabilidade_numerica() {
    cout << "\n=== TESTE E: Entradas Grandes (x100) ===\n\n";

    MatrixXd Wq = MatrixXd::Identity(4, 4);
    MatrixXd Wk = MatrixXd::Identity(4, 4);
    MatrixXd Wv = MatrixXd::Identity(4, 4);

    auto checar = [&](const string& nome, const MatrixXd& entrada,
                      MatrixXd& saida, Cache& cache) -> bool {
        try {
            saida = forward(entrada, Wq, Wk, Wv, cache);
        } catch (...) {
            cout << nome << ": ERRO - falha na computacao\n\n";
            return false;
        }

        int nan_inf_saida = 0, nan_inf_A = 0;
        for (int i = 0; i < saida.rows(); ++i)
            for (int j = 0; j < saida.cols(); ++j)
                if (!std::isfinite(saida(i, j))) nan_inf_saida++;

        double max_dev_linha = 0.0;
        for (int i = 0; i < cache.A.rows(); ++i) {
            for (int j = 0; j < cache.A.cols(); ++j)
                if (!std::isfinite(cache.A(i, j))) nan_inf_A++;
            double dev = std::abs(cache.A.row(i).sum() - 1.0);
            if (dev > max_dev_linha) max_dev_linha = dev;
        }

        cout << nome << ":\n"
             << "  NaN/Inf na saida = " << nan_inf_saida << "\n"
             << "  NaN/Inf em A = " << nan_inf_A << "\n"
             << "  max|soma_linha(A) - 1| = " << setprecision(17) << max_dev_linha << "\n"
             << "  max saida = " << setprecision(17) << saida.maxCoeff() << "\n";

        bool ok = (nan_inf_saida == 0) && (nan_inf_A == 0) && (max_dev_linha < 1e-12);
        cout << "  " << (ok ? "[OK]" : "[FAIL]") << "\n\n";
        return ok;
    };

    MatrixXd input_grande(3, 4);
    input_grande << 1e6, 1e6, 1e6, 1e6,
                    1e6, 1e6, 1e6, 1e6,
                    1e6, 1e6, 1e6, 1e6;
    Cache cache_grande;
    MatrixXd out_grande;
    bool ok_grande = checar("Entrada grande (1e6)", input_grande, out_grande, cache_grande);

    MatrixXd input_pequeno(3, 4);
    input_pequeno << 1e-6, 1e-6, 1e-6, 1e-6,
                     1e-6, 1e-6, 1e-6, 1e-6,
                     1e-6, 1e-6, 1e-6, 1e-6;
    Cache cache_pequeno;
    MatrixXd out_pequeno;
    bool ok_pequeno = checar("Entrada pequena (1e-6)", input_pequeno, out_pequeno, cache_pequeno);

    MatrixXd input_misto(3, 4);
    input_misto << 1e6, 1e-6, 1.0, 0.0,
                   1e-6, 1e6, 1.0, 0.0,
                   0.0, 1e6, 1e-6, 1.0;
    Cache cache_misto;
    MatrixXd out_misto;
    bool ok_misto = checar("Entrada mista", input_misto, out_misto, cache_misto);

    bool passou = ok_grande && ok_pequeno && ok_misto;
    cout << "Resultado: " << (passou ? "PASSOU" : "FALHOU")
         << " (NaN/Inf=0 e |soma_linha(A)-1| < 1e-12)\n\n";
}

// ============================================================================
// Teste F: Saida do forward == A * V calculado à mão
// ============================================================================
void test_saida_igual_av() {
    cout << "\n=== TESTE F: Saida do Forward == A*V calculado à mão ===\n\n";
    
    MatrixXd input(3, 4);
    input << 1.0, 0.5, 0.1, 0.0,
             0.2, 1.0, 0.3, 0.8,
             0.0, 0.1, 1.0, 0.5;
    
    MatrixXd Wq = MatrixXd::Random(4, 4);
    MatrixXd Wk = MatrixXd::Random(4, 4);
    MatrixXd Wv = MatrixXd::Random(4, 4);
    
    Cache cache;
    MatrixXd out = forward(input, Wq, Wk, Wv, cache);
    
    MatrixXd Q = input * Wq;
    MatrixXd K = input * Wk;
    MatrixXd V = input * Wv;
    
    int seq_len = input.rows();
    int d_k = K.cols();
    MatrixXd scores = (Q * K.transpose()) / std::sqrt(static_cast<double>(d_k));
    
    for (int i = 0; i < seq_len; ++i) {
        for (int j = i + 1; j < seq_len; ++j) {
            scores(i, j) = -1e9;
        }
    }
    
    MatrixXd A = attention_eigen::softmax_estavel(scores);
    MatrixXd A_V_manual = A * V;
    
    double diff = max_abs_diff(out, A_V_manual);
    cout << "Diferenca entre forward() e A*V manual: " << diff << "\n";
    
    bool passou = diff < 1e-12;
    cout << "Resultado: " << (passou ? "PASSOU" : "FALHOU") << " (tol=1e-12)\n\n";
}

// ============================================================================
// Main
// ============================================================================
int main() {
    cout << "============================================================\n";
    cout << "TESTES ATTENTION_EIGEN\n";
    cout << "============================================================\n\n";
    
    test_gradient_numerico();
    test_borda_seq1();
    test_comparacao_pura();
    test_gradiente_completo();
    test_mascara_causal();
    test_estabilidade_numerica();
    test_saida_igual_av();
    
    cout << "============================================================\n";
    cout << "RESUMO FINAL\n";
    cout << "============================================================\n";
    
    return 0;
}