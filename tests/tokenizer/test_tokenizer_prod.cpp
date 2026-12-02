// tests/tokenizer/test_tokenizer_prod.cpp
//
// Testa a struct BPETokenizer DE PRODUÇÃO (src/embeddings/main_train_eigen.cpp),
// não uma cópia. O main de produção é renomeado via macro para não rodar.
//
// Compilação (a partir da raiz do projeto):
//   g++ -std=c++17 -O2 -I./src/embeddings -I./src/attention_eigen \
//       -I/usr/include/eigen3 tests/tokenizer/test_tokenizer_prod.cpp \
//       src/attention_eigen/attention_eigen.cpp \
//       -o /tmp/opencode/test_tokenizer_prod -lpthread
//
// Uso:
//   ./test_tokenizer_prod [caminho/para/vocab.json]
//   (sem argumento usa dados/embeddings/holdout/fase6/bpe/vocab.json)

#define main natacha_train_main
#include "../../src/embeddings/main_train_eigen.cpp"
#undef main

#include <cstdio>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

static int falhas = 0;

static void check(bool cond, const std::string& msg) {
    if (cond) {
        std::cout << "[OK]   " << msg << "\n";
    } else {
        std::cout << "[FAIL] " << msg << "\n";
        falhas++;
    }
}

static std::string temp_path(const std::string& nome) {
    std::ifstream probe("/tmp/opencode/.probe");
    std::ofstream test("/tmp/opencode/.probe");
    if (test) {
        test.close();
        std::remove("/tmp/opencode/.probe");
        return "/tmp/opencode/" + nome;
    }
    return "/tmp/" + nome;
}

static void write_file(const std::string& path, const std::string& conteudo) {
    std::ofstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "Erro: nao consegui escrever " << path << "\n";
        std::exit(1);
    }
    f << conteudo;
}

int main(int argc, char** argv) {
    const std::string vocab_path =
        (argc > 1) ? argv[1]
                   : "dados/embeddings/holdout/fase6/bpe/vocab.json";

    std::cout << "=== Load do vocab real de producao ===\n";
    std::cout << "vocab: " << vocab_path << "\n";

    BPETokenizer tk;
    if (!tk.load(vocab_path)) {
        std::cerr << "Erro: falha no load do vocab real; abortando.\n";
        return 1;
    }
    std::cout << "vocab_size=" << tk.vocab_size << "\n";
    check(tk.vocab_size > 0, "vocab real carregado");
    check(tk.unk_id == 0 && tk.bos_id == 1 && tk.eos_id == 2 && tk.pad_id == 3,
          "ids especiais 0/1/2/3 preservados");
    std::cout << "\n";

    // ------------------------------------------------------------------
    // 1. Round-trip de 10 frases em português com acento e pontuação.
    // ------------------------------------------------------------------
    const std::vector<std::string> frases = {
        "A Natacha gosta de música clássica.",
        "Você já leu o livro sobre coração e pulmão?",
        "O pão de queijo é delicioso, não é?",
        "Ele disse: — Vamos ao parque amanhã!",
        "A ação do filme foi emocionante; chorei muito.",
        "Órgão, avô e linguiça: três palavras com acento.",
        "O quilômetro é uma unidade de distância.",
        "Ela comprou café, leite e açúcar no mercado.",
        "Não sei se é possível, mas vamos tentar.",
        "A música começou às oito horas (pontualmente).",
    };

    std::cout << "=== Teste 1: round-trip (10 frases, struct de producao) ===\n";
    for (size_t k = 0; k < frases.size(); ++k) {
        const auto ids = tk.encode(frases[k]);
        const std::string volta = tk.decode(ids);

        std::cout << "Frase " << (k + 1) << ": \"" << frases[k] << "\"\n";
        std::cout << "  ids:";
        for (int id : ids) std::cout << " " << id;
        std::cout << "\n  decode: \"" << volta << "\"\n";

        check(volta == frases[k],
              "round-trip frase " + std::to_string(k + 1));
    }
    std::cout << "\n";

    // ------------------------------------------------------------------
    // 2. Load de vocab com escapes (\" , \\ , \u00e9 , \n).
    // ------------------------------------------------------------------
    std::cout << "=== Teste 2: load de escapes ===\n";
    const std::string esc_path = temp_path("natacha_prod_vocab_escapes.json");
    write_file(esc_path, R"JSON({
  "<unk>": 0,
  "<s>": 1,
  "</s>": 2,
  "<pad>": 3,
  "caf\u00e9": 4,
  "a\"b": 5,
  "c\\d": 6,
  "linha\nquebrada": 7
})JSON");

    BPETokenizer esc;
    check(esc.load(esc_path), "load do vocab com escapes");
    check(esc.vocab.count("café") == 1 && esc.vocab["café"] == 4,
          "escape \\u00e9 decodifica para café");
    check(esc.vocab.count("a\"b") == 1 && esc.vocab["a\"b"] == 5,
          "escape \\\" decodifica para aspas");
    check(esc.vocab.count("c\\d") == 1 && esc.vocab["c\\d"] == 6,
          "escape \\\\ decodifica para barra invertida");
    check(esc.vocab.count("linha\nquebrada") == 1 &&
              esc.vocab["linha\nquebrada"] == 7,
          "escape \\n decodifica para newline");
    check(esc.id_to_token.count(4) == 1 && esc.id_to_token.at(4) == "café",
          "id_to_token reverso do escape");
    std::cout << "\n";

    // ------------------------------------------------------------------
    // 3. Rejeição de JSON inválido / formato errado.
    // ------------------------------------------------------------------
    std::cout << "=== Teste 3: rejeicao de JSON invalido ===\n";
    std::cout << "(as mensagens de erro abaixo sao esperadas)\n";

    const std::string array_path = temp_path("natacha_prod_vocab_array.json");
    write_file(array_path, "[1, 2, 3]\n");
    BPETokenizer array_tk;
    check(!array_tk.load(array_path), "rejeita JSON que nao e objeto");

    const std::string nonint_path = temp_path("natacha_prod_vocab_nonint.json");
    write_file(nonint_path, "{\"a\": \"x\"}\n");
    BPETokenizer nonint_tk;
    check(!nonint_tk.load(nonint_path), "rejeita id que nao e inteiro");

    const std::string quebrado_path = temp_path("natacha_prod_vocab_quebrado.json");
    write_file(quebrado_path, "{\"a\": 1,\n");
    BPETokenizer quebrado_tk;
    check(!quebrado_tk.load(quebrado_path), "rejeita JSON sintaticamente invalido");

    BPETokenizer missing_tk;
    check(!missing_tk.load(temp_path("natacha_prod_vocab_inexistente.json")),
          "rejeita arquivo inexistente");
    std::cout << "\n";

    std::remove(esc_path.c_str());
    std::remove(array_path.c_str());
    std::remove(nonint_path.c_str());
    std::remove(quebrado_path.c_str());

    std::cout << "============================================================\n";
    if (falhas == 0) {
        std::cout << "RESULTADO: TODOS OS TESTES PASSARAM\n";
        return 0;
    }
    std::cout << "RESULTADO: " << falhas << " TESTE(S) FALHARAM\n";
    return 1;
}
